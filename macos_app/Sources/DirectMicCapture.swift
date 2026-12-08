import AVFoundation
import CoreAudio
import Foundation
import os

/// The format of the input of one microphone device, as the HAL delivers it to an IOProc.
struct MicInputConfig: Equatable {
    var sampleRate: Double
    /// Channels in each buffer of the IOProc input list. A non-interleaved device has one buffer per channel.
    var buffers: [Int]
    /// 0 = float32, 1 = signed int16, 2 = signed int32.
    var kind: Int
    var totalChannels: Int { buffers.reduce(0, +) }
}

struct MicCaptureError: Error {
    let message: String
}

/// State that the IOProc uses. The IOProc must not allocate, lock, or call Swift runtime code that waits.
/// All memory is allocated in `init` and freed in `deinit`. The IOProc is the only writer of `head`.
/// The converter thread is the only writer of `tail`. Both only grow, so no wrap-around logic is needed.
final class MicCaptureCore {
    let kind: Int
    let bufferCount: Int
    let ch0: Int
    let ch1: Int
    let totalChannels: Int
    let bytesPerSample: Int
    let capacity: Int
    let ring: UnsafeMutablePointer<Float>
    /// Slot 0: write index. Slot 1: read index. Slot 2: frames in the last callback. Slot 3: dropped frames.
    let state: UnsafeMutablePointer<Int>

    init(config: MicInputConfig) {
        kind = config.kind
        bufferCount = config.buffers.count
        ch0 = config.buffers[0]
        ch1 = config.buffers.count > 1 ? config.buffers[1] : 0
        totalChannels = config.totalChannels
        bytesPerSample = config.kind == 1 ? 2 : 4
        capacity = max(16384, Int(config.sampleRate / 2))
        ring = UnsafeMutablePointer<Float>.allocate(capacity: capacity)
        ring.initialize(repeating: 0, count: capacity)
        state = UnsafeMutablePointer<Int>.allocate(capacity: 4)
        state.initialize(repeating: 0, count: 4)
    }

    deinit {
        ring.deallocate()
        state.deallocate()
    }

    var lastFrames: Int { state[2] }
    var droppedFrames: Int { state[3] }

    @inline(__always)
    private func read(_ p: UnsafeMutableRawPointer, _ i: Int) -> Float {
        switch kind {
        case 0: return p.assumingMemoryBound(to: Float.self)[i]
        case 1: return Float(p.assumingMemoryBound(to: Int16.self)[i]) * (1.0 / 32768.0)
        default: return Float(p.assumingMemoryBound(to: Int32.self)[i]) * (1.0 / 2147483648.0)
        }
    }

    /// Runs on the real-time IO thread. Mixes the input to mono and copies it to the ring.
    func process(_ list: UnsafePointer<AudioBufferList>) {
        let abl = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: list))
        // A list that differs from the start format is a format change. The listener reports it.
        guard abl.count == bufferCount, let p0 = abl[0].mData else { return }
        var frames = Int(abl[0].mDataByteSize) / (bytesPerSample * ch0)
        var p1: UnsafeMutableRawPointer? = nil
        if bufferCount > 1 {
            guard let q = abl[1].mData else { return }
            p1 = q
            frames = min(frames, Int(abl[1].mDataByteSize) / (bytesPerSample * ch1))
        }
        state[2] = frames
        if frames <= 0 { return }
        let head = state[0]
        let tail = state[1]
        if frames > capacity - (head - tail) {
            state[3] += frames
            return
        }
        let mixTwo = totalChannels == 2
        for f in 0..<frames {
            var v = read(p0, f * ch0)
            if mixTwo {
                let b: Float = ch0 >= 2 ? read(p0, f * ch0 + 1) : read(p1!, f * ch1)
                v = (v + b) * 0.5
            }
            ring[(head + f) % capacity] = v
        }
        // The data must be visible before the new write index.
        OSMemoryBarrier()
        state[0] = head + frames
    }

    /// Runs on the converter thread. Copies up to `max` samples out of the ring.
    func pull(into dst: UnsafeMutablePointer<Float>, max maxCount: Int) -> Int {
        let head = state[0]
        OSMemoryBarrier()
        let tail = state[1]
        let n = min(head - tail, maxCount)
        if n <= 0 { return 0 }
        for i in 0..<n { dst[i] = ring[(tail + i) % capacity] }
        OSMemoryBarrier()
        state[1] = tail + n
        return n
    }
}

/// Captures one microphone directly with the HAL (an IOProc on the input device).
/// This does not use AVAudioEngine, so it does not use the hidden aggregate device with the
/// default output. A change of the default output then cannot stop the capture.
///
/// All HAL calls that can wait (create, start, stop, destroy) run on one serial queue.
/// The main thread never waits for them. `shutdown()` returns at once.
final class DirectMicCapture {
    enum Event {
        case deviceDied
        case formatChanged
        case startFailed(String)
    }

    /// Called on the converter thread with 48 kHz mono samples, and the frame count of the last IOProc call.
    var onSamples: ((UnsafeMutablePointer<Float>, Int, Int) -> Void)?
    /// Called on the main queue.
    var onEvent: ((Event) -> Void)?
    /// Called on the converter thread. For lines in the diagnostic log.
    var onDiag: ((String) -> Void)?

    let config: MicInputConfig
    private let deviceID: AudioDeviceID
    private let core: MicCaptureCore

    // One serial queue for all slow HAL calls. A new capture starts after the teardown of the old one.
    private static let halQueue = DispatchQueue(label: "clearmic.mic.hal")
    private let listenerQueue = DispatchQueue(label: "clearmic.mic.listener")

    private let lock = OSAllocatedUnfairLock()
    private var stopped = false
    private var procID: AudioDeviceIOProcID?
    private var started = false
    private var listeners: [(AudioObjectPropertyAddress, AudioObjectPropertyListenerBlock)] = []

    /// Reads the input format of the device. Throws if the device cannot deliver audio that the app supports.
    init(deviceID: AudioDeviceID) throws {
        self.deviceID = deviceID
        let cfg = try DirectMicCapture.readConfig(deviceID)
        self.config = cfg
        self.core = MicCaptureCore(config: cfg)
    }

    // MARK: - Format

    static func readConfig(_ dev: AudioDeviceID) throws -> MicInputConfig {
        var inScope = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreams,
                                                 mScope: kAudioObjectPropertyScopeInput,
                                                 mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(dev, &inScope, 0, nil, &size) == noErr, size >= 4 else {
            throw MicCaptureError(message: "Selected microphone has no input stream.")
        }
        var streams = [AudioStreamID](repeating: 0, count: Int(size) / MemoryLayout<AudioStreamID>.size)
        guard AudioObjectGetPropertyData(dev, &inScope, 0, nil, &size, &streams) == noErr, let first = streams.first else {
            throw MicCaptureError(message: "Could not read the input stream of the microphone.")
        }
        var fmtAddr = AudioObjectPropertyAddress(mSelector: kAudioStreamPropertyVirtualFormat,
                                                 mScope: kAudioObjectPropertyScopeGlobal,
                                                 mElement: kAudioObjectPropertyElementMain)
        var asbd = AudioStreamBasicDescription()
        var asbdSize = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        guard AudioObjectGetPropertyData(first, &fmtAddr, 0, nil, &asbdSize, &asbd) == noErr,
              asbd.mFormatID == kAudioFormatLinearPCM else {
            throw MicCaptureError(message: "Selected microphone returned an invalid audio format.")
        }
        var rate = asbd.mSampleRate
        if rate <= 0 {
            var rateAddr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyNominalSampleRate,
                                                      mScope: kAudioObjectPropertyScopeGlobal,
                                                      mElement: kAudioObjectPropertyElementMain)
            var r: Float64 = 0
            var rSize = UInt32(MemoryLayout<Float64>.size)
            _ = AudioObjectGetPropertyData(dev, &rateAddr, 0, nil, &rSize, &r)
            rate = r
        }
        guard rate >= 8000 && rate <= 384_000 else {
            throw MicCaptureError(message: "Selected microphone returned an invalid audio format.")
        }
        let isFloat = asbd.mFormatFlags & kAudioFormatFlagIsFloat != 0
        let isInt = asbd.mFormatFlags & kAudioFormatFlagIsSignedInteger != 0
        var kind = -1
        if isFloat && asbd.mBitsPerChannel == 32 { kind = 0 }
        else if isInt && asbd.mBitsPerChannel == 16 { kind = 1 }
        else if isInt && asbd.mBitsPerChannel == 32 { kind = 2 }
        guard kind >= 0 else {
            throw MicCaptureError(message: "Selected microphone uses a sample format that the app does not support.")
        }

        var cfgAddr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreamConfiguration,
                                                 mScope: kAudioObjectPropertyScopeInput,
                                                 mElement: kAudioObjectPropertyElementMain)
        var cfgSize: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(dev, &cfgAddr, 0, nil, &cfgSize) == noErr, cfgSize >= 8 else {
            throw MicCaptureError(message: "Could not read the channel layout of the microphone.")
        }
        let raw = UnsafeMutableRawPointer.allocate(byteCount: Int(cfgSize), alignment: 16)
        defer { raw.deallocate() }
        guard AudioObjectGetPropertyData(dev, &cfgAddr, 0, nil, &cfgSize, raw) == noErr else {
            throw MicCaptureError(message: "Could not read the channel layout of the microphone.")
        }
        let list = UnsafeMutableAudioBufferListPointer(raw.assumingMemoryBound(to: AudioBufferList.self))
        let buffers = list.map { Int($0.mNumberChannels) }
        guard buffers.count >= 1, buffers.count <= 64, !buffers.contains(0) else {
            throw MicCaptureError(message: "Selected microphone has no input channels.")
        }
        return MicInputConfig(sampleRate: rate, buffers: buffers, kind: kind)
    }

    // MARK: - Start and stop

    /// Starts the capture in the background. Returns at once. A failure arrives as an event.
    func start() {
        startConverterThread()
        DirectMicCapture.halQueue.async { [self] in
            guard lock.withLock({ !stopped }) else { return }
            var id: AudioDeviceIOProcID?
            let core = self.core
            // A nil queue: the HAL calls the block on its own IO thread. The block only uses `core`.
            let st = AudioDeviceCreateIOProcIDWithBlock(&id, deviceID, nil) { [unowned(unsafe) core] _, inData, _, _, _ in
                core.process(inData)
            }
            guard st == noErr, let procID = id else {
                fail("Could not open the microphone (CoreAudio error \(st)).")
                return
            }
            lock.withLock { self.procID = procID }
            addListeners()
            let startSt = AudioDeviceStart(deviceID, procID)
            if startSt != noErr {
                fail("Could not start the microphone (CoreAudio error \(startSt)).")
                return
            }
            lock.withLock { started = true }
        }
    }

    /// Stops the capture. Does not wait. Safe to call from any thread except the IOProc, more than once.
    /// After it returns, no more samples reach `onSamples` and no more events arrive.
    func shutdown() {
        let first = lock.withLock { () -> Bool in
            if stopped { return false }
            stopped = true
            return true
        }
        guard first else { return }
        DirectMicCapture.halQueue.async { [self] in teardown() }
    }

    private func fail(_ message: String) {
        emit(.startFailed(message))
    }

    /// Runs on the HAL queue only. The IOProc must be gone before the core can go away.
    private func teardown() {
        let (ls, id, wasStarted) = lock.withLock { () -> ([(AudioObjectPropertyAddress, AudioObjectPropertyListenerBlock)], AudioDeviceIOProcID?, Bool) in
            let r = (listeners, procID, started)
            listeners = []
            procID = nil
            started = false
            return r
        }
        for (addr, block) in ls {
            var a = addr
            _ = AudioObjectRemovePropertyListenerBlock(deviceID, &a, listenerQueue, block)
        }
        guard let id = id else { return }
        if wasStarted { _ = AudioDeviceStop(deviceID, id) }
        let st = AudioDeviceDestroyIOProcID(deviceID, id)
        if st != noErr {
            // The IOProc can still run. Keep the core in memory so that the block never reads freed memory.
            _ = Unmanaged.passRetained(core)
        }
    }

    // MARK: - Events

    private func emit(_ event: Event) {
        DispatchQueue.main.async { [weak self] in
            guard let self = self, self.lock.withLock({ !self.stopped }) else { return }
            self.onEvent?(event)
        }
    }

    private func addListeners() {
        let addrs: [AudioObjectPropertyAddress] = [
            AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyDeviceIsAlive,
                                       mScope: kAudioObjectPropertyScopeGlobal,
                                       mElement: kAudioObjectPropertyElementMain),
            AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyNominalSampleRate,
                                       mScope: kAudioObjectPropertyScopeGlobal,
                                       mElement: kAudioObjectPropertyElementMain),
            AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreamFormat,
                                       mScope: kAudioObjectPropertyScopeInput,
                                       mElement: kAudioObjectPropertyElementMain),
            AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreamConfiguration,
                                       mScope: kAudioObjectPropertyScopeInput,
                                       mElement: kAudioObjectPropertyElementMain),
        ]
        for addr in addrs {
            // The listener runs on its own queue, not on the main thread and not on the IO thread.
            let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
                self?.deviceChanged()
            }
            var a = addr
            if AudioObjectAddPropertyListenerBlock(deviceID, &a, listenerQueue, block) == noErr {
                lock.withLock { listeners.append((addr, block)) }
            }
        }
    }

    /// Compares the device with the state at start. The HAL can also send a property event
    /// right after a normal start, so an event alone is not a reason to stop.
    private func deviceChanged() {
        guard lock.withLock({ !stopped }) else { return }
        var aliveAddr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyDeviceIsAlive,
                                                   mScope: kAudioObjectPropertyScopeGlobal,
                                                   mElement: kAudioObjectPropertyElementMain)
        var alive: UInt32 = 1
        var size = UInt32(MemoryLayout<UInt32>.size)
        let st = AudioObjectGetPropertyData(deviceID, &aliveAddr, 0, nil, &size, &alive)
        if st != noErr || alive == 0 {
            emit(.deviceDied)
            return
        }
        if let now = try? DirectMicCapture.readConfig(deviceID) {
            if now != config { emit(.formatChanged) }
        } else {
            emit(.formatChanged)
        }
    }

    // MARK: - Converter thread

    /// Reads the raw mono audio from the ring, converts it to 48 kHz, and passes it on.
    /// This work is not real-time safe, so it does not run in the IOProc.
    private func startConverterThread() {
        let core = self.core
        let rate = config.sampleRate
        let th = Thread { [weak self] in
            let chunk = 4096
            let raw = UnsafeMutablePointer<Float>.allocate(capacity: chunk)
            defer { raw.deallocate() }
            var converter: AVAudioConverter? = nil
            var inBuf: AVAudioPCMBuffer? = nil
            var outBuf: AVAudioPCMBuffer? = nil
            if abs(rate - 48000) > 0.5 {
                if let src = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate, channels: 1, interleaved: false),
                   let dst = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 48000, channels: 1, interleaved: false) {
                    converter = AVAudioConverter(from: src, to: dst)
                    inBuf = AVAudioPCMBuffer(pcmFormat: src, frameCapacity: AVAudioFrameCount(chunk))
                    let outCap = AVAudioFrameCount(ceil(Double(chunk) * 48000.0 / rate) + 256)
                    outBuf = AVAudioPCMBuffer(pcmFormat: dst, frameCapacity: outCap)
                }
                if converter == nil || inBuf == nil || outBuf == nil {
                    self?.fail("Could not initialize 48 kHz sample-rate converter.")
                    return
                }
            }
            var lastDropped = 0
            var lastDiag = Date()
            while true {
                guard let me = self, me.lock.withLock({ !me.stopped }) else { return }
                let n = core.pull(into: raw, max: chunk)
                if n == 0 {
                    usleep(2000)
                    continue
                }
                if let conv = converter, let inB = inBuf, let outB = outBuf {
                    memcpy(inB.floatChannelData![0], raw, n * MemoryLayout<Float>.size)
                    inB.frameLength = AVAudioFrameCount(n)
                    outB.frameLength = 0
                    var err: NSError?
                    var consumed = false
                    conv.convert(to: outB, error: &err) { _, outStatus in
                        if consumed {
                            outStatus.pointee = .noDataNow
                            return nil
                        }
                        consumed = true
                        outStatus.pointee = .haveData
                        return inB
                    }
                    let m = Int(outB.frameLength)
                    if err == nil, m > 0, let ch = outB.floatChannelData?[0] {
                        me.deliver(ch, m, core.lastFrames)
                    }
                } else {
                    me.deliver(raw, n, core.lastFrames)
                }
                let dropped = core.droppedFrames
                if dropped != lastDropped, Date().timeIntervalSince(lastDiag) > 1 {
                    me.onDiag?("mic ring overflow, dropped \(dropped - lastDropped) frames")
                    lastDropped = dropped
                    lastDiag = Date()
                }
            }
        }
        th.name = "clearmic.mic.convert"
        th.qualityOfService = .userInteractive
        th.start()
    }

    /// Passes samples on, but only while the capture runs. The lock makes sure that no sample
    /// arrives after `shutdown()` returns, so an old capture cannot write into a new ring.
    private func deliver(_ p: UnsafeMutablePointer<Float>, _ n: Int, _ ioFrames: Int) {
        lock.withLockUnchecked {
            if !stopped { onSamples?(p, n, ioFrames) }
        }
    }
}
