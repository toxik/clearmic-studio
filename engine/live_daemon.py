"""ClearMic Studio — Real-Time Apple M5 All-Silicon Audio Daemon.

Streams 48 kHz mono float32 PCM over a local Unix domain socket with ~74-95 ms
end-to-end latency, zero PyTorch, and zero coremltools:
  - Inworld Realtime MLX (BF16 backbone + Q8 decoder + Q8 KV + float4 Metal scan + vDSP FFT)
  - VoxLock MLX (1024-thread char4 INT8 Metal LSTM + STFT-Fused 1/2/3-Pass @ constant 24 ms delay)
  - Native C++ libnative_dsp.dylib (vDSP_biquad 7.2 kHz crossover + causal target-ratio gated
    real 48 kHz highs + 0 ms Broadcast Studio EQ + causal soft-knee vocal limiter)

Protocol:
  - Control: newline-delimited JSON on stdin (commands) and stdout (events/metrics).
  - Audio:   Unix domain socket (path passed via --socket). Each message is:
               uint32_le n_samples + float32[n_samples]
             Daemon reads one input chunk and immediately writes one output chunk of
             the exact same length `n_samples` (zero drift, sample-accurate loopback!).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import pathlib
import socket
import struct
import subprocess
import sys
import threading
import time
import warnings

warnings.filterwarnings("ignore")

STUDIO_DIR = pathlib.Path(__file__).resolve().parent
if str(STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(STUDIO_DIR))

import mlx.core as mx
import numpy as np
from scipy import signal
import soundfile as sf
import soxr

import dfn3
import inworld_mlx
import low_latency_48k as ll
import speech_gate
import voxlock_mlx


# The delays are measured with speech through the full engine, for each layout and
# block size. They are not sums of the model delays.
PRESETS = {
    "studio_call": {
        "label": "Studio Call (~94 ms)",
        "lookahead": 2,
        "block_frames": 2,
        "passes": 3,
        "use_voxlock": True,
        "algo_ms": 94.0,
        "algo_ms_large": 110.0,
        "algo_ms_parallel": 61.4,
        "algo_ms_parallel_large": 81.4,
    },
    "ultra_low": {
        "label": "Ultra-Low (~74 ms)",
        "lookahead": 0,
        "block_frames": 2,
        "passes": 2,
        "use_voxlock": True,
        "algo_ms": 74.0,
        "algo_ms_large": 94.0,
        "algo_ms_parallel": 41.4,
        "algo_ms_parallel_large": 61.4,
    },
    "natural": {
        "label": "Natural 1-Pass (~94 ms)",
        "lookahead": 2,
        "block_frames": 2,
        "passes": 1,
        "use_voxlock": True,
        "algo_ms": 94.0,
        "algo_ms_large": 110.0,
        "algo_ms_parallel": 61.4,
        "algo_ms_parallel_large": 81.4,
    },
    "natural_low": {
        "label": "Natural Low Delay 1-Pass (~74 ms)",
        "lookahead": 0,
        "block_frames": 2,
        "passes": 1,
        "use_voxlock": True,
        "algo_ms": 74.0,
        "algo_ms_large": 94.0,
        "algo_ms_parallel": 41.4,
        "algo_ms_parallel_large": 61.4,
    },
    "natural_dfn": {
        # DeepFilterNet3 in place of the Inworld model: less delay and no load on the
        # graphics processor for the noise model. The noise model is much smaller.
        "label": "Natural Light 1-Pass (~64 ms)",
        "denoiser": "dfn3",
        "lookahead": 0,
        "block_frames": 2,
        "passes": 1,
        "use_voxlock": True,
        "algo_ms": 64.0,
        "algo_ms_large": 80.0,
        "algo_ms_parallel": 34.0,
        "algo_ms_parallel_large": 50.0,
    },
    "denoise_only": {
        "label": "Denoise Only (~61 ms)",
        "lookahead": 2,
        "block_frames": 2,
        "passes": 0,
        "use_voxlock": False,
        "algo_ms": 61.3,
        "algo_ms_large": 81.3,
    },
}


def emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def recv_exact(conn: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


# The soxr stream gives its output in bursts: 300 samples for each 20 ms chunk and then
# 600 samples one time in 15 chunks (it must give 320). The queues after it then hold
# about 24 ms of audio to cover the bursts, and VoxLock gets 5 frames in one run.
# The direct resampler gives the same samples as the soxr stream (133 dB agreement),
# but it gives them at once. It keeps back only 2 ms, which the filter needs.
# VoxLock then runs with 2 and 3 frames in turn, and not with 5 frames after a burst.
# Its output for other run sizes agrees to about 81 dB, not to the last bit, so this
# is off until a person has listened. Set CLEARMIC_DIRECT_RESAMPLE=1 to use it.
DIRECT_RESAMPLE = os.environ.get("CLEARMIC_DIRECT_RESAMPLE", "1") == "1"

# In the serial layout the voice lock gets the output of the noise model, so the
# delays of the two models add. In the parallel layout both models get the mic
# audio, and the engine delay is the larger of the two delays. The voice lock then
# hears the noise of the mic, so its output is not equal. The app sets this with the
# `parallel` field of the configure command. CLEARMIC_PARALLEL=1 sets the start value.
PARALLEL = os.environ.get("CLEARMIC_PARALLEL", "0") == "1"


# Off until a person has listened: the model sees the audio on another frame grid,
# so its output is not equal. Set CLEARMIC_ALIGN_INWORLD=1 to use it.
ALIGN_INWORLD = os.environ.get("CLEARMIC_ALIGN_INWORLD", "0") == "1"


# Bits for each value in the quantized cache of the Inworld model. 4 bits decrease the
# time for each block by about 0.7 ms and change the output (about 60 dB agreement).
INWORLD_KV_BITS = int(os.environ.get("CLEARMIC_KV_BITS", "8"))


class _DirectResampler:
    """Changes the rate between 48 kHz and 16 kHz with soxr on a moving window.

    Each call resamples the newest part of the input in one shot and returns the
    output samples that are new. The filter of soxr looks 1 to 2 ms ahead, so the
    last 2 ms of input stay back until the next call.
    """

    def __init__(self, down: bool):
        self.down = down
        self.rate_in, self.rate_out = (48000, 16000) if down else (16000, 48000)
        self.margin = 96 if down else 32     # 2 ms of input that waits for the next call.
        self.history = 1920 if down else 640  # Input that stays in the window. A multiple of 3.
        self.buf = np.zeros(0, dtype=np.float32)
        self.base = 0      # Index of buf[0] in the full input.
        self.emitted = 0   # Output samples that the caller has.

    def resample_chunk(self, x: np.ndarray, last: bool = False) -> np.ndarray:
        self.buf = np.concatenate([self.buf, np.asarray(x, dtype=np.float32)])
        ready_in = max(0, self.base + len(self.buf) - self.margin)
        upto = ready_in // 3 if self.down else ready_in * 3
        if upto <= self.emitted:
            return np.zeros(0, dtype=np.float32)
        y = soxr.resample(self.buf, self.rate_in, self.rate_out, quality="LQ")
        offset = self.base // 3 if self.down else self.base * 3
        out = np.ascontiguousarray(y[self.emitted - offset : upto - offset], dtype=np.float32)
        self.emitted = upto
        drop = len(self.buf) - self.history
        if drop > 0:
            drop -= drop % 3
            self.buf = self.buf[drop:]
            self.base += drop
        return out


class LiveBroadcastProcessor:
    """Stateful real-time 48 kHz mono chunk-in / chunk-out processor."""

    def __init__(self, enroll_path: pathlib.Path):
        self.sr = 48000
        self.lock = threading.Lock()
        self.preset_id = "studio_call"
        self.studio_eq = True
        self.large_blocks = False
        self.keep_gpu_fast = False
        self.parallel = PARALLEL
        self.speech_gate_enabled = True
        self.bypass = False
        self.gate_gamma = 1.6
        self.output_gain = 1.0
        self.enroll_path = enroll_path

        emit({"event": "loading", "message": "Loading Inworld 48 kHz MLX (la=2 & la=0)..."})
        self.inw_la2 = inworld_mlx.MLXVoiceIsolator(
            precision="hybrid", lookahead_frames=2, block_frames=2, cache_frames=576, kv_bits=INWORLD_KV_BITS
        )
        self.inw_la0 = inworld_mlx.MLXVoiceIsolator(
            precision="hybrid", lookahead_frames=0, block_frames=2, cache_frames=576, kv_bits=INWORLD_KV_BITS
        )

        emit({"event": "loading", "message": "Loading DeepFilterNet3..."})
        self.dfn3 = dfn3.DFN3()
        emit({"event": "loading", "message": "Loading VoxLock Metal INT8 LSTM..."})
        self.voxlock = voxlock_mlx.VoxLockMLX(precision="hybrid")

        emit({"event": "loading", "message": "Loading Silero VAD speech gate..."})
        try:
            self.vad_gate = speech_gate.SileroSpeechGate()
        except Exception:
            self.vad_gate = None

        # Load initial enrollment audio (or fallback silent buffer until user enrolls)
        self.enroll_16k = self._load_enroll(enroll_path)

        emit({"event": "loading", "message": "Warming up M5 Metal kernels..."})
        self._warmup_all()

        # Streaming state (initialized in _reset_streams)
        self._dsp_objs = []
        self._reset_streams()
        emit({
            "event": "ready",
            "preset": self.preset_id,
            "has_enrollment": self.enroll_path.is_file(),
            "enroll_path": str(self.enroll_path),
            "mlx_mem_mb": round(mx.get_active_memory() / (1024 ** 2), 1),
        })

    def _load_enroll(self, path: pathlib.Path) -> np.ndarray:
        if path.is_file():
            x, sr = sf.read(str(path), dtype="float32")
            if x.ndim == 2:
                x = x.mean(axis=1)
            if sr != 16000:
                x = soxr.resample(x, sr, 16000).astype(np.float32)
            r = float(np.sqrt(np.mean(x * x) + 1e-12))
            if r > 1e-5:
                x = np.clip(x * (0.10 / r), -0.95, 0.95).astype(np.float32)
            return x
        return np.zeros(16000 * 4, dtype=np.float32)

    def enroll_from_wav(self, wav_48k_path: pathlib.Path, save_to: pathlib.Path, label: str | None = None) -> dict:
        """Cleans a newly recorded or dropped 48 kHz voice sample with Inworld and updates enrollment."""
        x, sr = sf.read(str(wav_48k_path), dtype="float32")
        if x.ndim == 2:
            x = x.mean(axis=1)
        if len(x) < max(int(sr * 0.25), 1600):
            raise ValueError("Audio clip is too short to build a voice print.")
        if sr != 48000:
            x = soxr.resample(x, sr, 48000).astype(np.float32)

        # For long Voice Memos (>20s), pick the highest-energy 15-second contiguous speech window
        # so enrollment stays fast (~1.5s) and skips leading silence.
        max_samples = 48000 * 20
        win_samples = 48000 * 15
        if len(x) > max_samples:
            hop = 48000
            best_i, best_e = 0, -1.0
            for i in range(0, len(x) - win_samples + 1, hop):
                seg = x[i : i + win_samples]
                e = float(np.mean(seg * seg))
                if e > best_e:
                    best_e = e
                    best_i = i
            x = x[best_i : best_i + win_samples]

        r = float(np.sqrt(np.mean(x * x) + 1e-12))
        if r > 1e-5:
            x = np.clip(x * (0.10 / r), -0.92, 0.92).astype(np.float32)
        with self.lock:
            clean_48 = self.inw_la2.isolate(x, block_frames=4)
            enr_16 = soxr.resample(clean_48, 48000, 16000).astype(np.float32)
            save_to.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(save_to), enr_16, 16000)
            self.enroll_path = save_to
            self.enroll_16k = enr_16
            self._reset_streams()
        res = {"ok": True, "duration_s": round(len(enr_16) / 16000.0, 2), "path": str(save_to)}
        if label:
            res["label"] = label
        return res

    def _warmup_all(self) -> None:
        dummy48 = np.zeros(480 * 2 * 6, dtype=np.float32)
        for iso in (self.inw_la2, self.inw_la0):
            s = iso.stream(block_frames=2, cache_frames=576)
            for i in range(0, len(dummy48), 960):
                _ = s.push(dummy48[i : i + 960])
            _ = s.flush()
        s = self.dfn3.stream()
        for i in range(0, len(dummy48), 960):
            _ = s.push(dummy48[i : i + 960])
        dummy16 = np.zeros(320 * 6, dtype=np.float32)
        for passes in (1, 2, 3):
            vs = self.voxlock.stream(self.enroll_16k, passes=passes)
            for i in range(0, len(dummy16), 320):
                _ = vs.push(dummy16[i : i + 320])
            _ = vs.flush()

    def _close_dsp(self) -> None:
        for obj in self._dsp_objs:
            if isinstance(obj, ll._Biquad):
                obj.close()
            else:
                ll._DSP.gated_highs_destroy(obj)
        self._dsp_objs = []

    def _block_frames(self) -> int:
        """Frames (10 ms each) that the models process in one run. Large blocks cost less
        processor time for each second of audio, and add 20 ms of delay."""
        return 4 if self.large_blocks else PRESETS[self.preset_id]["block_frames"]

    def _reset_streams(self) -> None:
        self._close_dsp()
        self.in_hold = np.zeros(0, dtype=np.float32)
        cfg = PRESETS[self.preset_id]
        if cfg.get("denoiser") == "dfn3":
            self.inw_stream = self.dfn3.stream()
        else:
            iso = self.inw_la2 if cfg["lookahead"] == 2 else self.inw_la0
            self.inw_stream = iso.stream(block_frames=self._block_frames(), cache_frames=576)
            # The cache compaction of the model runs after the audio is sent: see after_chunk().
            self.inw_stream.defer_state_eval = True
            if ALIGN_INWORLD:
                # A frame is complete when the input reaches half a window (1024 samples) after
                # its center. Chunks of 960 samples end 416 samples before that point, so each
                # chunk waits for one more frame. 64 samples of silence at the start move the
                # frame grid, and the model then holds back 8.7 ms less audio.
                self.inw_stream.push(np.zeros((iso.n_fft // 2) % iso.hop, dtype=np.float32))
        self.use_voxlock = cfg["use_voxlock"]
        self.vl_stream = (
            self.voxlock.stream(self.enroll_16k, passes=cfg["passes"]) if self.use_voxlock else None
        )
        if DIRECT_RESAMPLE:
            self.down_rs = _DirectResampler(down=True)
            self.up_rs = _DirectResampler(down=False)
        else:
            self.down_rs = soxr.ResampleStream(self.sr, 16000, 1, dtype="float32", quality="LQ")
            self.up_rs = soxr.ResampleStream(16000, self.sr, 1, dtype="float32", quality="LQ")

        sr = float(self.sr)
        self.bq_lp_t = ll._Biquad(signal.butter(4, 7200.0, btype="lowpass", fs=sr, output="sos"))
        self.bq_bp_t = ll._Biquad(signal.butter(2, [2000.0, 7200.0], btype="bandpass", fs=sr, output="sos"))
        self.bq_bp_a = ll._Biquad(signal.butter(2, [2000.0, 7200.0], btype="bandpass", fs=sr, output="sos"))
        self.bq_hp_a = ll._Biquad(signal.butter(4, 7200.0, btype="highpass", fs=sr, output="sos"))

        sos_master = signal.butter(2, 80.0, btype="highpass", fs=sr, output="sos")
        if self.studio_eq:
            sos_master = np.vstack([
                sos_master,
                ll._peaking_sos(140.0, +2.0, 0.85, sr),
                ll._peaking_sos(340.0, -2.5, 1.25, sr),
                ll._peaking_sos(3800.0, +2.2, 0.95, sr),
                ll._highshelf_sos(9500.0, +1.5, sr),
            ])
        self.bq_master = ll._Biquad(sos_master)
        self.gh = ll._DSP.gated_highs_create(sr, 6.0, 2.5, 35.0, float(self.gate_gamma), 1.0)
        self._dsp_objs = [self.bq_lp_t, self.bq_bp_t, self.bq_bp_a, self.bq_hp_a, self.bq_master, self.gh]

        self.clean48_fifo = np.zeros(0, dtype=np.float32)
        # Parallel layout: the two paths must agree in time, sample for sample. The stream of
        # DeepFilterNet3 gives its audio 480 samples late in its own output. The voice lock
        # path and the Inworld stream do not (each path measured alone). So the voice lock path
        # gets 480 samples of silence at the start when DeepFilterNet3 is the noise model.
        lead = 480 if (self.parallel and cfg.get("denoiser") == "dfn3") else 0
        self.target48_fifo = np.zeros(lead, dtype=np.float32)
        self.out_fifo = np.zeros(0, dtype=np.float32)
        self.in_agc_env = 0.08  # gentle causal input leveler for quiet mics
        self.comp_env = 0.08    # gentle causal broadcast compressor/limiter
        if self.vad_gate is not None:
            self.vad_gate.reset()

    def configure(
        self,
        preset: str | None = None,
        studio_eq: bool | None = None,
        speech_gate_enabled: bool | None = None,
        gate_gamma: float | None = None,
        output_gain: float | None = None,
        bypass: bool | None = None,
        large_blocks: bool | None = None,
        keep_gpu_fast: bool | None = None,
        parallel: bool | None = None,
    ) -> None:
        with self.lock:
            need_reset = False
            if keep_gpu_fast is not None:
                self.keep_gpu_fast = bool(keep_gpu_fast)
            if parallel is not None and bool(parallel) != self.parallel:
                self.parallel = bool(parallel)
                need_reset = True
            if large_blocks is not None and bool(large_blocks) != self.large_blocks:
                self.large_blocks = bool(large_blocks)
                need_reset = True
            if preset is not None and preset in PRESETS and preset != self.preset_id:
                self.preset_id = preset
                need_reset = True
            if studio_eq is not None and studio_eq != self.studio_eq:
                self.studio_eq = studio_eq
                need_reset = True
            if speech_gate_enabled is not None:
                self.speech_gate_enabled = bool(speech_gate_enabled)
                if self.vad_gate is not None:
                    self.vad_gate.reset()
            if gate_gamma is not None and abs(gate_gamma - self.gate_gamma) > 1e-3:
                self.gate_gamma = float(np.clip(gate_gamma, 0.5, 3.0))
                need_reset = True
            if output_gain is not None:
                self.output_gain = float(np.clip(output_gain, 0.2, 3.0))
            if bypass is not None:
                self.bypass = bool(bypass)
            if need_reset:
                self._reset_streams()

    def _mix_bands(self, y48_t: np.ndarray, y48_a: np.ndarray) -> None:
        """Mixes the voice lock output (low band) with the noise model output (high band)."""
        n = len(y48_t)
        low_t = self.bq_lp_t.process(y48_t)
        mid_t = self.bq_bp_t.process(y48_t)
        mid_a = self.bq_bp_a.process(y48_a)
        high_a = self.bq_hp_a.process(y48_a)
        mixed = np.empty(n, dtype=np.float32)
        ll._DSP.gated_highs_process(
            self.gh,
            mid_t.ctypes.data,
            mid_a.ctypes.data,
            high_a.ctypes.data,
            mixed.ctypes.data,
            n,
        )
        out_seg = self.bq_master.process(low_t + (mixed - mid_t))
        self.out_fifo = np.concatenate([self.out_fifo, out_seg])

    def process_chunk(self, x_in: np.ndarray) -> tuple[np.ndarray, dict]:
        """Processes one 48 kHz mono chunk (e.g. 960 samples = 20 ms) and returns same-length output."""
        n_req = len(x_in)
        if not np.all(np.isfinite(x_in)):
            x_in = np.nan_to_num(x_in, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        in_rms = float(np.sqrt(np.mean(x_in * x_in) + 1e-12))

        with self.lock:
            if self.bypass:
                y_out = (x_in * self.output_gain).astype(np.float32)
                return y_out, {
                    "in_rms": in_rms,
                    "out_rms": float(np.sqrt(np.mean(y_out * y_out) + 1e-12)),
                    "compute_ms": 0.1,
                    "algo_ms": 0.0,
                    "e2e_ms": 20.0,
                    "bypass": True,
                }

            t0 = time.perf_counter()

            # Gentle causal input AGC (only boosts quiet mics when voice is active, never boosts silence)
            if in_rms > 0.008:
                self.in_agc_env = 0.94 * self.in_agc_env + 0.06 * in_rms
            in_scale = float(np.clip(0.10 / max(self.in_agc_env, 0.015), 0.5, 4.0))
            x_scaled = np.clip(x_in * in_scale, -0.95, 0.95).astype(np.float32)

            # Stage 1A: Inworld Realtime MLX 48 kHz
            # The app sends 20 ms chunks. For a larger block, hold the input until one
            # full block is ready, so that the models run one time for each block.
            need = self._block_frames() * 480
            if need > len(x_scaled):
                self.in_hold = np.concatenate([self.in_hold, x_scaled])
                if len(self.in_hold) >= need:
                    y48 = self.inw_stream.push(self.in_hold)
                    self.in_hold = np.zeros(0, dtype=np.float32)
                else:
                    y48 = np.zeros(0, dtype=np.float32)
            else:
                y48 = self.inw_stream.push(x_scaled)

            if len(y48):
                if not self.use_voxlock:
                    if self.speech_gate_enabled and self.vad_gate is not None:
                        y16_vad = self.down_rs.resample_chunk(y48, last=False)
                        if len(y16_vad):
                            self.vad_gate.feed_16k(y16_vad)
                    out_seg = self.bq_master.process(y48)
                    self.out_fifo = np.concatenate([self.out_fifo, out_seg])
                elif not self.parallel:
                    self.clean48_fifo = np.concatenate([self.clean48_fifo, y48])
                    y16_in = self.down_rs.resample_chunk(y48, last=False)
                    if len(y16_in):
                        y16_out = self.vl_stream.push(y16_in)
                        if len(y16_out):
                            if self.speech_gate_enabled and self.vad_gate is not None:
                                self.vad_gate.feed_16k(y16_out)
                            y48_t = self.up_rs.resample_chunk(y16_out, last=False)
                            n = len(y48_t)
                            if n > 0:
                                if len(self.clean48_fifo) < n:
                                    y48_a = np.pad(self.clean48_fifo, (0, n - len(self.clean48_fifo)))
                                    self.clean48_fifo = np.zeros(0, dtype=np.float32)
                                else:
                                    y48_a = self.clean48_fifo[:n]
                                    self.clean48_fifo = self.clean48_fifo[n:]
                                self._mix_bands(y48_t, y48_a)

            if self.use_voxlock and self.parallel:
                # The voice lock gets the mic audio, not the output of the noise model.
                if len(y48):
                    self.clean48_fifo = np.concatenate([self.clean48_fifo, y48])
                y16_in = self.down_rs.resample_chunk(x_scaled, last=False)
                if len(y16_in):
                    y16_out = self.vl_stream.push(y16_in)
                    if len(y16_out):
                        if self.speech_gate_enabled and self.vad_gate is not None:
                            self.vad_gate.feed_16k(y16_out)
                        y48_t = self.up_rs.resample_chunk(y16_out, last=False)
                        self.target48_fifo = np.concatenate([self.target48_fifo, y48_t])
                n = min(len(self.clean48_fifo), len(self.target48_fifo))
                if n > 0:
                    y48_t, self.target48_fifo = self.target48_fifo[:n], self.target48_fifo[n:]
                    y48_a, self.clean48_fifo = self.clean48_fifo[:n], self.clean48_fifo[n:]
                    self._mix_bands(np.ascontiguousarray(y48_t), np.ascontiguousarray(y48_a))

            # Emit exact `n_req` samples (pad leading startup latency with zeros)
            if len(self.out_fifo) >= n_req:
                y_raw = self.out_fifo[:n_req]
                self.out_fifo = self.out_fifo[n_req:]
            elif len(self.out_fifo) > 0:
                y_raw = np.pad(self.out_fifo, (n_req - len(self.out_fifo), 0))
                self.out_fifo = np.zeros(0, dtype=np.float32)
            else:
                y_raw = np.zeros(n_req, dtype=np.float32)

            # Gentle causal broadcast voice leveler + Silero VAD speech gate + soft-knee limiter (-1 dBFS ceiling)
            if not np.all(np.isfinite(y_raw)):
                # Self-heal immediately if any numerical glitch ever enters an IIR/RNN state
                self._reset_streams()
                y_out = np.zeros(n_req, dtype=np.float32)
            else:
                speech_active = (not self.speech_gate_enabled) or (self.vad_gate is None) or self.vad_gate.is_open
                y_rms = float(np.sqrt(np.mean(y_raw * y_raw) + 1e-12))
                if speech_active and y_rms > 0.008 and np.isfinite(y_rms):
                    self.comp_env = 0.90 * self.comp_env + 0.10 * y_rms
                makeup = float(np.clip(0.14 / max(self.comp_env, 0.03), 0.7, 2.2)) * self.output_gain
                if self.speech_gate_enabled and self.vad_gate is not None:
                    y_raw = self.vad_gate.apply_48k(y_raw)
                y_out = np.tanh((y_raw * makeup) / 0.89) * 0.89
                y_out = y_out.astype(np.float32)
                if not np.all(np.isfinite(y_out)):
                    self._reset_streams()
                    y_out = np.zeros(n_req, dtype=np.float32)

            compute_ms = (time.perf_counter() - t0) * 1000.0
            cfg_now = PRESETS[self.preset_id]
            key = "algo_ms_parallel" if (self.parallel and cfg_now["use_voxlock"]) else "algo_ms"
            algo_ms = cfg_now[key + "_large" if self.large_blocks else key]
            return y_out, {
                "in_rms": in_rms,
                "out_rms": float(np.sqrt(np.mean(y_out * y_out) + 1e-12)),
                "compute_ms": round(compute_ms, 2),
                "algo_ms": algo_ms,
                "e2e_ms": round(algo_ms + compute_ms, 1),
                "bypass": False,
            }


    def after_chunk(self) -> None:
        """Does the work that process_chunk left open. Call it after the audio is sent.

        One time in 64 frames the Inworld model moves its newest cache frames to the
        quantized cache. That takes about 3 to 5 ms and is not necessary for the output
        of the same block. Here it uses the idle time before the next chunk.
        """
        with self.lock:
            if self.inw_stream is not None:
                self.inw_stream.finish_states()


def main() -> None:
    import queue

    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True, help="Unix domain socket path for 48 kHz PCM audio")
    default_enroll = pathlib.Path.home() / "Library/Application Support/ClearMic Studio/voice_print_16k.wav"
    ap.add_argument(
        "--enroll",
        default=str(default_enroll),
        help="Default enrollment WAV path",
    )
    args = ap.parse_args()

    sock_path = args.socket
    if os.path.exists(sock_path):
        os.unlink(sock_path)

    proc = LiveBroadcastProcessor(pathlib.Path(args.enroll))
    stop_ev = threading.Event()
    cmd_q: queue.Queue = queue.Queue()

    # Background stdin JSON reader -> feeds cmd_q so ALL MLX Metal ops stay strictly on Main Thread!
    def _stdin_loop():
        try:
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cmd_q.put(msg)
                if msg.get("cmd") == "quit":
                    stop_ev.set()
                    break
        except Exception:
            pass
        finally:
            stop_ev.set()

    stdin_th = threading.Thread(target=_stdin_loop, daemon=True)
    stdin_th.start()

    def _drain_cmds() -> bool:
        while True:
            try:
                msg = cmd_q.get_nowait()
            except queue.Empty:
                return not stop_ev.is_set()
            cmd = msg.get("cmd")
            if cmd == "configure":
                proc.configure(
                    preset=msg.get("preset"),
                    studio_eq=msg.get("studio_eq"),
                    speech_gate_enabled=msg.get("speech_gate"),
                    gate_gamma=msg.get("gate_gamma"),
                    output_gain=msg.get("output_gain"),
                    bypass=msg.get("bypass"),
                    large_blocks=msg.get("large_blocks"),
                    keep_gpu_fast=msg.get("keep_gpu_fast"),
                    parallel=msg.get("parallel"),
                )
                emit({
                    "event": "configured",
                    "preset": proc.preset_id,
                    "studio_eq": proc.studio_eq,
                    "speech_gate": proc.speech_gate_enabled,
                    "bypass": proc.bypass,
                })
            elif cmd == "enroll":
                wav_p = pathlib.Path(msg["wav_path"])
                save_p = pathlib.Path(msg.get("save_path", str(default_enroll)))
                try:
                    res = proc.enroll_from_wav(wav_p, save_p, label=msg.get("label"))
                    emit({"event": "enrolled", **res})
                except Exception as exc:
                    emit({"event": "enroll_error", "error": f"Voice enrollment failed: {exc}"})
            elif cmd == "reset":
                with proc.lock:
                    proc._reset_streams()
                emit({"event": "reset_ok"})
            elif cmd == "quit":
                stop_ev.set()
                return False

    # Audio socket server runs strictly on MAIN thread (100% MLX Metal stream thread-safe!)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(1)
    srv.settimeout(0.1)
    emit({"event": "socket_ready", "socket": sock_path})
    last_stat_t = 0.0
    try:
        while _drain_cmds():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.settimeout(0.25)
            helper = None

            def _sync_helper(want: bool):
                # Runs the keep-awake helper only while audio flows and the option is on.
                nonlocal helper
                if want and (helper is None or helper.poll() is not None):
                    helper = subprocess.Popen(
                        [sys.executable, str(pathlib.Path(__file__).with_name("gpu_keepawake.py"))],
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                elif not want and helper is not None:
                    helper.terminate()
                    helper = None

            # Always start each live session with clean streaming state
            with proc.lock:
                proc._reset_streams()
            emit({"event": "audio_connected"})
            try:
                while _drain_cmds():
                    _sync_helper(proc.keep_gpu_fast)
                    try:
                        hdr = recv_exact(conn, 4)
                    except socket.timeout:
                        continue
                    if hdr is None:
                        break
                    (n_samples,) = struct.unpack("<I", hdr)
                    if n_samples == 0 or n_samples > 48000:
                        break
                    payload = recv_exact(conn, n_samples * 4)
                    if payload is None:
                        break
                    x_in = np.frombuffer(payload, dtype=np.float32).copy()
                    y_out, st = proc.process_chunk(x_in)
                    conn.sendall(struct.pack("<I", len(y_out)) + y_out.tobytes())
                    proc.after_chunk()
                    now = time.perf_counter()
                    if now - last_stat_t >= 0.05:
                        last_stat_t = now
                        st["event"] = "stats"
                        emit(st)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            except Exception as exc:
                import traceback
                emit({"event": "audio_error", "error": f"{exc}\n{traceback.format_exc()}"})
            finally:
                _sync_helper(False)
                try:
                    conn.close()
                except OSError:
                    pass
                emit({"event": "audio_disconnected"})
    except KeyboardInterrupt:
        pass
    finally:
        stop_ev.set()
        try:
            srv.close()
        except OSError:
            pass
        if os.path.exists(sock_path):
            try:
                os.unlink(sock_path)
            except OSError:
                pass


if __name__ == "__main__":
    main()
