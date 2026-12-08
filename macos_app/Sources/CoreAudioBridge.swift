import AVFoundation
import CoreAudio
import Foundation
import os

/// Lock-protected float32 ring buffer for real-time audio callback <-> socket thread handoff.
final class FloatRingBuffer {
    private var buf: [Float]
    private var readIdx: Int = 0
    private var writeIdx: Int = 0
    private var count: Int = 0
    private let capacity: Int
    private let lock = OSAllocatedUnfairLock()

    init(capacity: Int = 48000 * 2) {
        self.capacity = capacity
        self.buf = [Float](repeating: 0, count: capacity)
    }

    func reset() {
        lock.withLock {
            readIdx = 0
            writeIdx = 0
            count = 0
        }
    }

    func available() -> Int {
        lock.withLock { count }
    }

    func write(_ samples: UnsafePointer<Float>, count n: Int) {
        lock.withLock {
            // If overflowing (e.g. consumer stalled), drop oldest to keep latency low!
            if count + n > capacity {
                let drop = (count + n) - capacity
                readIdx = (readIdx + drop) % capacity
                count -= drop
            }
            let first = min(n, capacity - writeIdx)
            for i in 0..<first { buf[writeIdx + i] = samples[i] }
            let rem = n - first
            for i in 0..<rem { buf[i] = samples[first + i] }
            writeIdx = (writeIdx + n) % capacity
            count += n
        }
    }

    /// Removes the oldest `n` samples. Returns the number of samples that it removed.
    @discardableResult
    func discard(_ n: Int) -> Int {
        lock.withLock {
            let take = max(0, min(n, count))
            readIdx = (readIdx + take) % capacity
            count -= take
            return take
        }
    }

    func read(into dst: UnsafeMutablePointer<Float>, count n: Int) -> Int {
        lock.withLock {
            let take = min(n, count)
            let first = min(take, capacity - readIdx)
            for i in 0..<first { dst[i] = buf[readIdx + i] }
            let rem = take - first
            for i in 0..<rem { dst[first + i] = buf[i] }
            readIdx = (readIdx + take) % capacity
            count -= take
            return take
        }
    }
}

/// Manages real-time CoreAudio capture (selected mic) -> Unix socket -> M5 engine -> selected output (BlackHole 2ch).
/// Also supports 5s Voice Print enrollment recording and 5s Sound Check self-monitoring playback.
final class CoreAudioBridge: ObservableObject {
    @Published var isRunning: Bool = false
    /// The fast meter values live in their own object. Only the meter view observes it.
    let meters = MeterModel()
    @Published var isRecordingEnroll: Bool = false
    @Published var enrollProgress: Double = 0.0
    @Published var isSoundCheckRecording: Bool = false
    @Published var isSoundCheckPlaying: Bool = false
    @Published var soundCheckProgress: Double = 0.0
    @Published var errorMessage: String? = nil

    private var inEngine: AVAudioEngine?
    private var outEngine: AVAudioEngine?
    private let inRing = FloatRingBuffer(capacity: 48000)
    private let outRing = FloatRingBuffer(capacity: 48000)

    // Private feed. If the output device is the ClearMic driver and it has the feed property,
    // the worker sends the voice to the driver with AudioObjectSetPropertyData.
    // The app then does not play audio, so per-app audio capture tools cannot see it.
    // feedDevice is 0 in playback mode. Set it before the worker starts.
    private var feedDevice: AudioDeviceID = 0
    private let clearMicDeviceUID = "com.clearmic.virtualmic.device"
    private static let feedSelData = CoreAudioBridge.fourCC("cmfd")
    private static let feedSelLevel = CoreAudioBridge.fourCC("cmfl")
    private static let feedSelVersion = CoreAudioBridge.fourCC("cmfv")
    private static let feedProtocolVersion: Int32 = 1
    private static func fourCC(_ s: String) -> UInt32 {
        s.utf8.reduce(UInt32(0)) { ($0 << 8) | UInt32($1) }
    }
    private static func feedAddress(_ selector: UInt32) -> AudioObjectPropertyAddress {
        AudioObjectPropertyAddress(mSelector: selector,
                                   mScope: kAudioObjectPropertyScopeGlobal,
                                   mElement: kAudioObjectPropertyElementMain)
    }

    private func readCFNumber(_ dev: AudioDeviceID, _ selector: UInt32) -> Int? {
        var addr = CoreAudioBridge.feedAddress(selector)
        var ref: Unmanaged<CFNumber>? = nil
        var size = UInt32(MemoryLayout<Unmanaged<CFNumber>?>.size)
        let st = AudioObjectGetPropertyData(dev, &addr, 0, nil, &size, &ref)
        guard st == noErr, let num = ref?.takeRetainedValue() else { return nil }
        var v: Int32 = 0
        guard CFNumberGetValue(num, .sInt32Type, &v) else { return nil }
        return Int(v)
    }

    /// True if the device is the ClearMic driver and it has the private feed (protocol 1 or newer).
    private func supportsFeed(_ dev: AudioDeviceID) -> Bool {
        var uidAddr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyDeviceUID,
                                                 mScope: kAudioObjectPropertyScopeGlobal,
                                                 mElement: kAudioObjectPropertyElementMain)
        var uidRef: Unmanaged<CFString>? = nil
        var uidSize = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        guard AudioObjectGetPropertyData(dev, &uidAddr, 0, nil, &uidSize, &uidRef) == noErr,
              let uid = uidRef?.takeRetainedValue() as String?, uid == clearMicDeviceUID else { return false }
        var dataAddr = CoreAudioBridge.feedAddress(CoreAudioBridge.feedSelData)
        var levelAddr = CoreAudioBridge.feedAddress(CoreAudioBridge.feedSelLevel)
        guard AudioObjectHasProperty(dev, &dataAddr), AudioObjectHasProperty(dev, &levelAddr) else { return false }
        return (readCFNumber(dev, CoreAudioBridge.feedSelVersion) ?? 0) >= Int(CoreAudioBridge.feedProtocolVersion)
    }

    /// Number of samples that wait in the driver feed ring, or nil if the driver does not answer.
    private func feedLevel(_ dev: AudioDeviceID) -> Int? {
        readCFNumber(dev, CoreAudioBridge.feedSelLevel)
    }

    /// Sends one chunk of mono 48 kHz float32 samples to the driver. Returns false on error.
    private func feedSend(_ dev: AudioDeviceID, _ chunk: [Float]) -> Bool {
        var addr = CoreAudioBridge.feedAddress(CoreAudioBridge.feedSelData)
        let data = chunk.withUnsafeBytes { raw -> CFData in
            CFDataCreate(nil, raw.bindMemory(to: UInt8.self).baseAddress, raw.count)
        }
        var ref: CFPropertyList = data
        let st = withUnsafePointer(to: &ref) { ptr in
            AudioObjectSetPropertyData(dev, &addr, 0, nil, UInt32(MemoryLayout<CFPropertyList>.size), ptr)
        }
        return st == noErr
    }

    private var sockThread: Thread?
    // Each start gets a new run number. A socket worker stops when its number is not current,
    // so an old worker cannot continue after a fast stop and start.
    private let runLock = OSAllocatedUnfairLock()
    private var runGen: Int = 0
    private var sockFD: Int32 = -1
    private var restartPending: Bool = false
    private var lastStart: (input: AudioDeviceID, output: AudioDeviceID, socket: String)?
    private var lastInputUID: String?
    private var restartTimes: [Date] = []

    private func runActive(_ gen: Int) -> Bool {
        runLock.withLock { runGen == gen }
    }

    /// Makes the current socket worker stop, and unblocks it if it waits for the engine.
    private func endRun() {
        runLock.withLock {
            runGen += 1
            if sockFD >= 0 { Darwin.shutdown(sockFD, SHUT_RDWR) }
            sockFD = -1
        }
    }

    /// Starts the audio engines again after macOS changed the device configuration,
    /// for example when a different app changes the sample rate of the microphone.
    private func handleConfigChange(engine: AVAudioEngine, name: String, startFormat: AVAudioFormat?) {
        diagCfgChanges += 1
        let fmtNow = (name == "in") ? engine.inputNode.inputFormat(forBus: 0) : nil
        let changed = !engine.isRunning || (startFormat != nil && fmtNow != startFormat)
        diagLine("config change on \(name) engine, running=\(engine.isRunning), restart=\(changed)")
        // macOS also sends this notification right after a normal start. Ignore that one.
        guard changed, isRunning else { return }
        interrupted("config change", message: "The audio setup changed, so the live mic stopped. Start the live mic again.")
    }

    private func deviceUID(_ dev: AudioDeviceID) -> String? {
        var addr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyDeviceUID,
                                              mScope: kAudioObjectPropertyScopeGlobal,
                                              mElement: kAudioObjectPropertyElementMain)
        var ref: Unmanaged<CFString>? = nil
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        guard AudioObjectGetPropertyData(dev, &addr, 0, nil, &size, &ref) == noErr else { return nil }
        return ref?.takeRetainedValue() as String?
    }

    /// macOS stopped the microphone input, for example because the default output changed.
    /// With the private driver feed, the app plays no audio, so it is safe to start again.
    /// With the playback path, the app stops: after a change a device number can point to a
    /// different device, and the voice must never go to the speakers.
    private func interrupted(_ reason: String, message: String) {
        let now = Date()
        restartTimes = restartTimes.filter { now.timeIntervalSince($0) < 30 }
        guard feedDevice != 0, let last = lastStart, let uid = lastInputUID, restartTimes.count < 3 else {
            stop()
            errorMessage = message
            return
        }
        restartTimes.append(now)
        diagLine("restart after \(reason)")
        stop()
        restartPending = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
            // A stop or a start from the user in this time cancels the restart.
            guard let self = self, self.restartPending else { return }
            self.restartPending = false
            // Start again only with the same microphone and with the driver feed.
            guard self.deviceUID(last.input) == uid, self.supportsFeed(last.output) else {
                self.diagLine("restart canceled: the devices changed")
                self.errorMessage = message
                return
            }
            self.start(inputDeviceID: last.input, outputDeviceID: last.output, socketPath: last.socket, requireFeed: true)
        }
    }
    private let chunkSamples = 960 // 20 ms @ 48 kHz

    // Limits for the audio that waits in the rings. Without them, each engine stall adds
    // delay that stays until the user stops the live mic.
    private let inMaxSamples = 960 * 4      // More than 80 ms waits for the engine: skip to the newest 20 ms.
    // The worker keeps the lowest output level of each second between these two values.
    // That spare audio covers an engine block that comes late.
    // The user selects the upper value: 40 ms (default) or 30 ms. The lower value is 20 ms less.
    static let spareMaxKey = "spareMaxMs"
    static let spareMaxDefaultMs = 40
    /// Reads the selected upper limit of the spare audio, in samples. Safe on each thread.
    private static func spareMaxSamples() -> Int {
        let ms = UserDefaults.standard.integer(forKey: spareMaxKey)
        return (ms == 30 ? 30 : spareMaxDefaultMs) * 48
    }
    private let lowWindowChunks = 50        // 1 second.
    private let outMaxSamples = 960 * 6     // More than 120 ms waits for the output: skip to the upper spare value.
    private let quietRMS: Float = 0.002

    // Recording buffers for enrollment & sound check
    private let recLock = OSAllocatedUnfairLock()
    private var enrollBuf: [Float] = []
    private var enrollingActive: Bool = false
    private var soundCheckBuf: [Float] = []
    private var soundCheckRecActive: Bool = false
    private var scPlayer: AVAudioPlayer?

    private var meterTimer: Timer?
    private var windowVisible = true
    private var latestInRMS: Float = 0
    private var latestOutRMS: Float = 0

    // Diagnostic counters. The socket worker writes them to /tmp/clearmic_diag.log each second.
    private var diagTapFrames: Int = 0
    private var diagSrcFrames: Int = 0
    private var diagZeroFill: Int = 0
    private var diagUnderruns: Int = 0
    private var diagCfgChanges: Int = 0
    private var diagObservers: [NSObjectProtocol] = []

    func requestMicPermission(completion: @escaping (Bool) -> Void) {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            completion(true)
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .audio) { granted in
                DispatchQueue.main.async { completion(granted) }
            }
        default:
            completion(false)
        }
    }

    func start(inputDeviceID: AudioDeviceID, outputDeviceID: AudioDeviceID, socketPath: String, requireFeed: Bool = false) {
        stop()
        errorMessage = nil

        requestMicPermission { [weak self] granted in
            guard let self = self else { return }
            guard granted else {
                self.errorMessage = "Microphone permission denied. Enable ClearMic Studio in System Settings → Privacy & Security → Microphone."
                return
            }
            self.startEngines(inputDeviceID: inputDeviceID, outputDeviceID: outputDeviceID, socketPath: socketPath, requireFeed: requireFeed)
        }
    }

    private func startEngines(inputDeviceID: AudioDeviceID, outputDeviceID: AudioDeviceID, socketPath: String, requireFeed: Bool) {
        inRing.reset()
        outRing.reset()

        let inEng = AVAudioEngine()
        // Use the private feed if the driver supports it. If not, play the voice to the device.
        let useFeed = supportsFeed(outputDeviceID)
        // An automatic restart must never use the playback path.
        if requireFeed && !useFeed {
            errorMessage = "The ClearMic driver is not available, so the live mic stopped. Start the live mic again."
            return
        }
        feedDevice = useFeed ? outputDeviceID : 0
        let outEng: AVAudioEngine? = useFeed ? nil : AVAudioEngine()

        // Bind input engine to selected physical microphone
        if let inAU = inEng.inputNode.audioUnit {
            var dev = inputDeviceID
            let st = AudioUnitSetProperty(
                inAU,
                kAudioOutputUnitProperty_CurrentDevice,
                kAudioUnitScope_Global,
                0,
                &dev,
                UInt32(MemoryLayout<AudioDeviceID>.size)
            )
            if st != noErr {
                errorMessage = "Could not select input microphone (CoreAudio error \(st))."
                return
            }
        }

        // Bind output engine to selected output (e.g. BlackHole 2ch)
        if let outAU = outEng?.outputNode.audioUnit {
            var dev = outputDeviceID
            let st = AudioUnitSetProperty(
                outAU,
                kAudioOutputUnitProperty_CurrentDevice,
                kAudioUnitScope_Global,
                0,
                &dev,
                UInt32(MemoryLayout<AudioDeviceID>.size)
            )
            if st != noErr {
                errorMessage = "Could not select output device (CoreAudio error \(st))."
                return
            }
        }

        // 1. Setup Input Capture Tap -> convert ANY mic rate/channels to 48 kHz mono float32!
        let hwInFmt = inEng.inputNode.inputFormat(forBus: 0)
        guard hwInFmt.sampleRate > 0 && hwInFmt.channelCount > 0 else {
            errorMessage = "Selected microphone returned an invalid audio format."
            return
        }
        guard let targetFmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 48000, channels: 1, interleaved: false),
              let converter = AVAudioConverter(from: hwInFmt, to: targetFmt) else {
            errorMessage = "Could not initialize 48 kHz sample-rate converter."
            return
        }

        // A tap delivers about 100 ms of audio at a time. A sink node gets each I/O buffer
        // (about 10 ms), so the audio does not wait in the tap.
        let convCap: AVAudioFrameCount = 16384
        guard let convOut = AVAudioPCMBuffer(pcmFormat: targetFmt, frameCapacity: convCap) else {
            errorMessage = "Could not allocate the input conversion buffer."
            return
        }
        let sinkNode = AVAudioSinkNode { [weak self] _, frameCount, audioBufferList -> OSStatus in
            guard let self = self else { return noErr }
            guard let pcmBuf = AVAudioPCMBuffer(pcmFormat: hwInFmt, bufferListNoCopy: audioBufferList) else { return noErr }
            pcmBuf.frameLength = frameCount
            self.diagTapFrames = Int(frameCount)
            let ratio = 48000.0 / hwInFmt.sampleRate
            let outCap = AVAudioFrameCount(ceil(Double(pcmBuf.frameLength) * ratio) + 64)
            guard outCap <= convCap else { return noErr }
            let outBuf = convOut
            outBuf.frameLength = 0
            var err: NSError?
            var consumed = false
            converter.convert(to: outBuf, error: &err) { _, outStatus in
                if consumed {
                    outStatus.pointee = .noDataNow
                    return nil
                }
                consumed = true
                outStatus.pointee = .haveData
                return pcmBuf
            }
            guard err == nil, let ch = outBuf.floatChannelData?[0] else { return noErr }
            let n = Int(outBuf.frameLength)
            if n > 0 {
                // Sanitize non-finite samples (e.g. Continuity Camera iPhone mic connect glitches)
                // and compute input RMS for live meter
                var sumSq: Float = 0
                for i in 0..<n {
                    var v = ch[i]
                    if !v.isFinite {
                        v = 0
                        ch[i] = 0
                    }
                    sumSq += v * v
                }
                self.latestInRMS = sqrtf(sumSq / Float(n))

                // If recording a 5s voice print, stash raw 48k audio
                self.recLock.withLock {
                    if self.enrollingActive {
                        let ptr = UnsafeBufferPointer(start: ch, count: n)
                        self.enrollBuf.append(contentsOf: ptr)
                    }
                }
                self.inRing.write(ch, count: n)
            }
            return noErr
        }
        inEng.attach(sinkNode)
        inEng.connect(inEng.inputNode, to: sinkNode, format: hwInFmt)

        // 2. Setup Output Source Node (48 kHz mono -> output device mixer handles stereo duplication + rate!)
        // In feed mode there is no output engine and no source node.
        let srcFmt = targetFmt
        var scratch = [Float](repeating: 0, count: 4096)
        if let outEng = outEng {
            let srcNode = AVAudioSourceNode(format: srcFmt) { [weak self] _, _, frameCount, audioBufferList -> OSStatus in
                guard let self = self else { return noErr }
                let n = Int(frameCount)
                if n > scratch.count { scratch = [Float](repeating: 0, count: n) }
                let got = self.outRing.read(into: &scratch, count: n)
                self.diagSrcFrames = n
                if got < n {
                    self.diagZeroFill += n - got
                    self.diagUnderruns += 1
                    for i in got..<n { scratch[i] = 0 }
                }
                let abl = UnsafeMutableAudioBufferListPointer(audioBufferList)
                for buf in abl {
                    if let dst = buf.mData?.assumingMemoryBound(to: Float.self) {
                        memcpy(dst, scratch, n * MemoryLayout<Float>.size)
                    }
                }
                return noErr
            }

            outEng.attach(srcNode)
            outEng.connect(srcNode, to: outEng.mainMixerNode, format: srcFmt)
        }

        // Start Socket I/O thread before starting audio engines
        lastStart = (inputDeviceID, outputDeviceID, socketPath)
        lastInputUID = deviceUID(inputDeviceID)
        let gen = runLock.withLock { () -> Int in
            runGen += 1
            return runGen
        }
        let th = Thread { [weak self] in
            self?.socketWorker(socketPath: socketPath, gen: gen)
        }
        th.qualityOfService = .userInteractive
        self.sockThread = th
        th.start()

        do {
            try inEng.start()
            try outEng?.start()
            self.inEngine = inEng
            self.outEngine = outEng
            self.isRunning = true
            startMeterTimer()
            var observed: [(String, AVAudioEngine)] = [("in", inEng)]
            if let outEng = outEng { observed.append(("out", outEng)) }
            for (name, eng) in observed {
                let tok = NotificationCenter.default.addObserver(
                    forName: .AVAudioEngineConfigurationChange, object: eng, queue: .main
                ) { [weak self] _ in
                    self?.handleConfigChange(engine: eng, name: name, startFormat: name == "in" ? hwInFmt : nil)
                }
                diagObservers.append(tok)
            }
            let outDesc = outEng.map { "\($0.outputNode.outputFormat(forBus: 0))" } ?? "feed"
            diagLine("start feed=\(useFeed ? 1 : 0) hwInFmt=\(hwInFmt) outFmt=\(outDesc)")
        } catch {
            endRun()
            inEng.stop()
            outEng?.stop()
            errorMessage = "Audio engine start failed: \(error.localizedDescription)"
        }
    }

    private func diagLine(_ text: String) {
        let line = String(format: "%.3f ", Date().timeIntervalSince1970) + text + "\n"
        guard let data = line.data(using: .utf8) else { return }
        let path = "/tmp/clearmic_diag.log"
        if let h = FileHandle(forWritingAtPath: path) {
            h.seekToEndOfFile()
            h.write(data)
            h.closeFile()
        } else {
            FileManager.default.createFile(atPath: path, contents: data)
        }
    }

    func stop() {
        restartPending = false
        endRun()
        for tok in diagObservers { NotificationCenter.default.removeObserver(tok) }
        diagObservers = []
        meterTimer?.invalidate()
        meterTimer = nil

        if let inEng = inEngine {
            inEng.stop()
            inEngine = nil
        }
        if let outEng = outEngine {
            outEng.stop()
            outEngine = nil
        }
        sockThread = nil
        feedDevice = 0
        inRing.reset()
        outRing.reset()
        isRunning = false
        meters.reset()
    }

    /// Records 5 seconds of the user's raw mic voice to a WAV file and invokes callback with the path.
    func recordEnrollment(inputDeviceID: AudioDeviceID, seconds: Double = 5.0, completion: @escaping (String?) -> Void) {
        let wasRunning = isRunning
        recLock.withLock {
            enrollBuf.removeAll(keepingCapacity: true)
            enrollBuf.reserveCapacity(48000 * Int(seconds + 1))
            enrollingActive = true
        }
        isRecordingEnroll = true
        enrollProgress = 0.0

        // If engine isn't live yet, spin up a temporary capture-only AVAudioEngine for 5 seconds!
        var tempEngine: AVAudioEngine? = nil
        if !wasRunning {
            let eng = AVAudioEngine()
            if let inAU = eng.inputNode.audioUnit {
                var dev = inputDeviceID
                AudioUnitSetProperty(inAU, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, &dev, UInt32(MemoryLayout<AudioDeviceID>.size))
            }
            let hwFmt = eng.inputNode.inputFormat(forBus: 0)
            if let tgt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 48000, channels: 1, interleaved: false),
               let conv = AVAudioConverter(from: hwFmt, to: tgt) {
                eng.inputNode.installTap(onBus: 0, bufferSize: 1024, format: hwFmt) { [weak self] pcmBuf, _ in
                    guard let self = self else { return }
                    let cap = AVAudioFrameCount(ceil(Double(pcmBuf.frameLength) * (48000.0 / hwFmt.sampleRate)) + 64)
                    guard let outBuf = AVAudioPCMBuffer(pcmFormat: tgt, frameCapacity: cap) else { return }
                    var err: NSError?; var done = false
                    conv.convert(to: outBuf, error: &err) { _, st in
                        if done { st.pointee = .noDataNow; return nil }
                        done = true; st.pointee = .haveData; return pcmBuf
                    }
                    if err == nil, let ch = outBuf.floatChannelData?[0] {
                        let n = Int(outBuf.frameLength)
                        self.recLock.withLock {
                            if self.enrollingActive {
                                self.enrollBuf.append(contentsOf: UnsafeBufferPointer(start: ch, count: n))
                            }
                        }
                    }
                }
                try? eng.start()
                tempEngine = eng
            }
        }

        let startT = Date()
        Timer.scheduledTimer(withTimeInterval: 0.05, repeats: true) { [weak self] t in
            guard let self = self else { t.invalidate(); return }
            let elapsed = Date().timeIntervalSince(startT)
            self.enrollProgress = min(1.0, elapsed / seconds)
            if elapsed >= seconds {
                t.invalidate()
                if let eng = tempEngine {
                    eng.inputNode.removeTap(onBus: 0)
                    eng.stop()
                }
                var samples: [Float] = []
                self.recLock.withLock {
                    self.enrollingActive = false
                    samples = self.enrollBuf
                    self.enrollBuf.removeAll()
                }
                self.isRecordingEnroll = false
                self.enrollProgress = 0.0
                let path = "/tmp/clearmic_enroll_rec.wav"
                if self.writeWav48k(samples: samples, to: path) {
                    completion(path)
                } else {
                    completion(nil)
                }
            }
        }
    }

    /// Captures 5 seconds of LIVE processed output and plays it straight back to default speakers!
    func runSoundCheck(seconds: Double = 5.0) {
        guard isRunning, !isSoundCheckRecording else { return }
        recLock.withLock {
            soundCheckBuf.removeAll(keepingCapacity: true)
            soundCheckBuf.reserveCapacity(48000 * Int(seconds + 1))
            soundCheckRecActive = true
        }
        isSoundCheckRecording = true
        soundCheckProgress = 0.0

        let startT = Date()
        Timer.scheduledTimer(withTimeInterval: 0.05, repeats: true) { [weak self] t in
            guard let self = self else { t.invalidate(); return }
            let elapsed = Date().timeIntervalSince(startT)
            self.soundCheckProgress = min(1.0, elapsed / seconds)
            if elapsed >= seconds {
                t.invalidate()
                var samples: [Float] = []
                self.recLock.withLock {
                    self.soundCheckRecActive = false
                    samples = self.soundCheckBuf
                    self.soundCheckBuf.removeAll()
                }
                self.isSoundCheckRecording = false
                self.soundCheckProgress = 0.0
                let path = "/tmp/clearmic_soundcheck.wav"
                if self.writeWav48k(samples: samples, to: path) {
                    do {
                        let player = try AVAudioPlayer(contentsOf: URL(fileURLWithPath: path))
                        self.scPlayer = player
                        self.isSoundCheckPlaying = true
                        player.play()
                        DispatchQueue.main.asyncAfter(deadline: .now() + player.duration + 0.1) {
                            self.isSoundCheckPlaying = false
                        }
                    } catch {
                        self.errorMessage = "Sound check playback failed: \(error.localizedDescription)"
                    }
                }
            }
        }
    }

    private func writeWav48k(samples: [Float], to path: String) -> Bool {
        guard !samples.isEmpty else { return false }
        guard let fmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 48000, channels: 1, interleaved: false),
              let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(samples.count)) else {
            return false
        }
        buf.frameLength = AVAudioFrameCount(samples.count)
        if let dst = buf.floatChannelData?[0] {
            memcpy(dst, samples, samples.count * MemoryLayout<Float>.size)
        }
        do {
            let url = URL(fileURLWithPath: path)
            try? FileManager.default.removeItem(at: url)
            let file = try AVAudioFile(forWriting: url, settings: fmt.settings, commonFormat: .pcmFormatFloat32, interleaved: false)
            try file.write(from: buf)
            return true
        } catch {
            return false
        }
    }

    /// The app calls this when the window shows or hides. A hidden window needs no meter updates.
    func setWindowVisible(_ visible: Bool) {
        guard windowVisible != visible else { return }
        windowVisible = visible
        if !visible {
            meterTimer?.invalidate()
            meterTimer = nil
        } else if isRunning {
            startMeterTimer()
        }
    }

    // The meter runs at 20 Hz. The smoothing weights match the old 30 Hz time constant.
    private func startMeterTimer() {
        meterTimer?.invalidate()
        meterTimer = nil
        guard windowVisible else { return }
        meterTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 20.0, repeats: true) { [weak self] _ in
            guard let self = self else { return }
            // Map RMS to smooth perceptual 0..1 visual meter (-54 dB .. -3 dB)
            let inDB = 20.0 * log10f(max(self.latestInRMS, 1e-5))
            let outDB = 20.0 * log10f(max(self.latestOutRMS, 1e-5))
            let inNorm = max(0.0, min(1.0, (inDB + 54.0) / 51.0))
            let outNorm = max(0.0, min(1.0, (outDB + 54.0) / 51.0))
            self.meters.push(inNorm: inNorm, outNorm: outNorm)
        }
    }

    // MARK: - Unix Domain Socket Worker (Exact 960-sample = 20ms lock-step PCM exchange)
    private func socketWorker(socketPath: String, gen: Int) {
        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { return }
        let registered = runLock.withLock { () -> Bool in
            guard runGen == gen else { return false }
            sockFD = fd
            return true
        }
        defer {
            runLock.withLock { if sockFD == fd { sockFD = -1 } }
            Darwin.close(fd)
        }
        guard registered else { return }

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let maxPathLen = MemoryLayout.size(ofValue: addr.sun_path) - 1
        socketPath.withCString { cstr in
            withUnsafeMutablePointer(to: &addr.sun_path) { ptr in
                let raw = UnsafeMutableRawPointer(ptr).assumingMemoryBound(to: CChar.self)
                strncpy(raw, cstr, maxPathLen)
            }
        }

        // Wait briefly for daemon socket to be ready
        var connected = false
        for _ in 0..<25 {
            if !runActive(gen) { return }
            let res = withUnsafePointer(to: &addr) { ptr in
                ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                    Darwin.connect(fd, sa, socklen_t(MemoryLayout<sockaddr_un>.size))
                }
            }
            if res == 0 {
                connected = true
                break
            }
            usleep(100_000)
        }
        guard connected else {
            DispatchQueue.main.async { self.errorMessage = "Could not connect to M5 audio daemon socket." }
            return
        }

        var inChunk = [Float](repeating: 0, count: chunkSamples)
        var outChunk = [Float](repeating: 0, count: chunkSamples)
        var hdr = UInt32(chunkSamples).littleEndian
        let byteLen = chunkSamples * MemoryLayout<Float>.size

        var dT0 = Date().timeIntervalSince1970
        var dInMin = Int.max, dInMax = 0, dOutMin = Int.max, dOutMax = 0, dChunks = 0
        var dRtMax = 0.0, dRtSum = 0.0
        var dDropIn = 0, dDropOut = 0, dPadOut = 0
        var lowWater = Int.max, lowCount = 0
        // Less spare audio than the lower value: repeat a quiet chunk. More than the upper value: drop one.
        var outLowMaxSamples = Self.spareMaxSamples()
        var outLowMinSamples = outLowMaxSamples - chunkSamples
        var outTargetSamples = outLowMaxSamples
        diagLine("spare \(outLowMinSamples / 48)..\(outLowMaxSamples / 48) ms")
        // Feed mode: the worker cannot remove audio from the driver ring. It skips chunks instead.
        let feedDev = feedDevice
        var feedDraining = false
        var feedFails = 0

        var idlePolls = 0
        var gotInput = false
        while runActive(gen) {
            let nowT = Date().timeIntervalSince1970
            if nowT - dT0 >= 1.0 {
                diagLine("in[\(dInMin == Int.max ? 0 : dInMin)..\(dInMax)] out[\(dOutMin == Int.max ? 0 : dOutMin)..\(dOutMax)] feed=\(feedDev != 0 ? 1 : 0) chunks=\(dChunks) rtAvgMs=\(String(format: "%.1f", dChunks > 0 ? dRtSum / Double(dChunks) : 0)) rtMaxMs=\(String(format: "%.1f", dRtMax)) zeroFill=\(diagZeroFill) underruns=\(diagUnderruns) tap=\(diagTapFrames) src=\(diagSrcFrames) cfg=\(diagCfgChanges) dropIn=\(dDropIn) dropOut=\(dDropOut) padOut=\(dPadOut)")
                dT0 = nowT
                dInMin = Int.max; dInMax = 0; dOutMin = Int.max; dOutMax = 0; dChunks = 0; dRtMax = 0; dRtSum = 0
                diagZeroFill = 0; diagUnderruns = 0; dDropIn = 0; dDropOut = 0; dPadOut = 0
            }
            let inAvail = inRing.available()
            if inAvail < chunkSamples {
                // macOS can stop the microphone input without a notification, for example when
                // the headphones go away. After 1 second without input: start again, or stop.
                // This check starts after the first audio, because some microphones start slowly.
                idlePolls += 1
                if gotInput && idlePolls >= 500 {
                    diagLine("no input for 1 s")
                    DispatchQueue.main.async { [weak self] in
                        guard let self = self, self.runActive(gen) else { return }
                        self.interrupted("no input", message: "The microphone stopped sending audio, so the live mic stopped. Start the live mic again.")
                    }
                    break
                }
                usleep(2000) // 2 ms poll wait
                continue
            }
            idlePolls = 0
            gotInput = true
            dInMin = min(dInMin, inAvail); dInMax = max(dInMax, inAvail)
            if inAvail > inMaxSamples {
                dDropIn += inRing.discard(inAvail - chunkSamples)
            }
            let rt0 = Date().timeIntervalSince1970
            _ = inRing.read(into: &inChunk, count: chunkSamples)

            // Send [uint32 count][float32 payload]
            let okHdr = withUnsafeBytes(of: &hdr) { sendAll(fd, $0.baseAddress!, 4) }
            let okPay = inChunk.withUnsafeBytes { sendAll(fd, $0.baseAddress!, byteLen) }
            if !okHdr || !okPay { break }

            // Receive [uint32 count][float32 payload]
            var rxHdr: UInt32 = 0
            let okRxH = withUnsafeMutableBytes(of: &rxHdr) { recvAll(fd, $0.baseAddress!, 4) }
            if !okRxH { break }
            let rxN = Int(UInt32(littleEndian: rxHdr))
            if rxN != chunkSamples { break }
            let okRxP = outChunk.withUnsafeMutableBytes { recvAll(fd, $0.baseAddress!, byteLen) }
            if !okRxP { break }

            // Sanitize & update output RMS meter + optional sound-check capture
            var sumSq: Float = 0
            for i in 0..<chunkSamples {
                var v = outChunk[i]
                if !v.isFinite {
                    v = 0
                    outChunk[i] = 0
                }
                sumSq += v * v
            }
            latestOutRMS = sqrtf(sumSq / Float(chunkSamples))

            recLock.withLock {
                if soundCheckRecActive {
                    soundCheckBuf.append(contentsOf: outChunk)
                }
            }
            // Fill level of the queue that the output reads: the app ring, or the driver feed ring.
            var outBefore: Int
            var feedChunkFailed = false
            if feedDev != 0 {
                if let level = feedLevel(feedDev) {
                    outBefore = level
                } else {
                    outBefore = 0
                    feedChunkFailed = true
                }
            } else {
                outBefore = outRing.available()
            }
            var skipChunk = false
            if outBefore > outMaxSamples {
                if feedDev != 0 {
                    // Skip chunks until the driver ring is down to the target level.
                    feedDraining = true
                } else {
                    dDropOut += outRing.discard(outBefore - outTargetSamples)
                    outBefore = outTargetSamples
                }
            }
            if feedDraining {
                if outBefore > outTargetSamples {
                    skipChunk = true
                    dDropOut += chunkSamples
                } else {
                    feedDraining = false
                }
            }
            lowWater = min(lowWater, outBefore)
            lowCount += 1
            var copies = skipChunk ? 0 : 1
            if !skipChunk && lowCount >= lowWindowChunks && latestOutRMS < quietRMS && outBefore <= outMaxSamples {
                if lowWater > outLowMaxSamples {
                    copies = 0
                    dDropOut += chunkSamples
                } else if lowWater < outLowMinSamples {
                    copies = 2
                    dPadOut += chunkSamples
                }
                lowWater = Int.max; lowCount = 0
                // Read the setting again, so that a change applies while the live mic runs.
                let newMax = Self.spareMaxSamples()
                if newMax != outLowMaxSamples {
                    outLowMaxSamples = newMax
                    outLowMinSamples = newMax - chunkSamples
                    outTargetSamples = newMax
                    diagLine("spare \(outLowMinSamples / 48)..\(outLowMaxSamples / 48) ms")
                }
            }
            for _ in 0..<copies {
                if feedDev != 0 {
                    if !feedSend(feedDev, outChunk) { feedChunkFailed = true }
                } else {
                    outChunk.withUnsafeBufferPointer { ptr in
                        outRing.write(ptr.baseAddress!, count: chunkSamples)
                    }
                }
            }
            if feedDev != 0 { feedFails = feedChunkFailed ? feedFails + 1 : 0 }
            // The driver can go away, for example after the audio system restarted.
            // About 0.5 seconds of errors in a row: stop. Never fall back to playback on its own.
            if feedFails >= 25 {
                diagLine("feed failed, stopping")
                DispatchQueue.main.async { [weak self] in
                    guard let self = self, self.runActive(gen) else { return }
                    self.stop()
                    self.errorMessage = "The ClearMic driver stopped answering, so the live mic stopped. Start the live mic again."
                }
                break
            }
            let rt = (Date().timeIntervalSince1970 - rt0) * 1000
            dRtSum += rt; dRtMax = max(dRtMax, rt); dChunks += 1
            dOutMin = min(dOutMin, outBefore); dOutMax = max(dOutMax, outBefore)
        }
    }

    private func sendAll(_ fd: Int32, _ ptr: UnsafeRawPointer, _ len: Int) -> Bool {
        var sent = 0
        while sent < len {
            let n = Darwin.send(fd, ptr.advanced(by: sent), len - sent, 0)
            if n <= 0 { return false }
            sent += n
        }
        return true
    }

    private func recvAll(_ fd: Int32, _ ptr: UnsafeMutableRawPointer, _ len: Int) -> Bool {
        var got = 0
        while got < len {
            let n = Darwin.recv(fd, ptr.advanced(by: got), len - got, 0)
            if n <= 0 { return false }
            got += n
        }
        return true
    }
}
