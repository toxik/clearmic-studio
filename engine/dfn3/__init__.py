"""DeepFilterNet3 noise model for the engine: a small 48 kHz model that runs on the processor.

See SOURCE.md for the origin of the code and the weights.
"""
from __future__ import annotations

import glob
import hashlib
import pathlib

import mlx.core as mx
import numpy as np

REPO = "mlx-community/DeepFilterNet-mlx"
REVISION = "220d5dfb7266352272d74c2a7d2025c59e07b391"
SHA256 = {
    "v3/model.safetensors": "fca0af2f25cad49d74fc9ac5f9155813416e4b350ec344bb433b4a48a9a76d38",
    "v3/config.json": "cc96fe1bf688e99ed9d31c26ad881d8e0799394862eb35e0be2513afcb3cf7ca",
}
# Delay of the stream: 2 frames of lookahead and 1 frame of overlap, 10 ms each.
DELAY_SAMPLES = 1440


def _resolve(name: str) -> pathlib.Path:
    """Finds one model file in the HuggingFace cache, or downloads the pinned revision."""
    cache = pathlib.Path.home() / ".cache/huggingface/hub/models--mlx-community--DeepFilterNet-mlx/snapshots"
    matches = sorted(glob.glob(str(cache / REVISION / name)))
    if matches:
        path = pathlib.Path(matches[-1])
    else:
        from huggingface_hub import hf_hub_download

        path = pathlib.Path(hf_hub_download(REPO, name, revision=REVISION))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256[name]:
        raise RuntimeError(f"The file {path} does not have the expected sha256. Delete it and start again.")
    return path


class DFN3:
    """Loads DeepFilterNet3 one time. `stream()` gives a new stream with clean state."""

    def __init__(self, device: mx.Device = mx.cpu):
        from .model import DeepFilterNetModel

        weights = _resolve("v3/model.safetensors")
        config = _resolve("v3/config.json")
        self.device = device
        self.model = DeepFilterNetModel._load_from_files(config, weights, weights.parent)
        mx.eval(self.model.model.parameters())

    def stream(self) -> "DFN3Stream":
        return DFN3Stream(self)


class DFN3Stream:
    """Has the same `push` and `flush` calls as the stream of the Inworld model."""

    def __init__(self, dfn: DFN3):
        self.device = dfn.device
        with mx.stream(self.device):
            # The engine fills the start of the output with silence, so no delay compensation here.
            self._streamer = dfn.model.create_streamer(compensate_delay=False)

    def push(self, samples: np.ndarray) -> np.ndarray:
        with mx.stream(self.device):
            return self._streamer.process_chunk(samples)

    def finish_states(self) -> None:
        """The Inworld stream has work to do after each chunk. This stream has none."""

    def flush(self) -> np.ndarray:
        with mx.stream(self.device):
            return self._streamer.flush()
