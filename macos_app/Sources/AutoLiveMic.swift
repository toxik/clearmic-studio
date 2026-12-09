import Combine
import CoreAudio
import Foundation

/// Tells if some other app reads the ClearMic virtual mic.
///
/// The signal is `kAudioDevicePropertyDeviceIsRunningSomewhere` on the virtual mic device.
/// The listener and all HAL calls run on a private queue, not on the main thread.
/// The monitor finds the device by its UID. It attaches the listener again each time the
/// device list changes, because the device ID can change and a restart of coreaudiod
/// can drop the listener.
final class VirtualMicReaderMonitor: ObservableObject {
    static let deviceUID = "com.clearmic.virtualmic.device"

    /// The ID of the virtual mic device. 0 if the driver is not installed.
    @Published private(set) var deviceID: AudioDeviceID = 0
    @Published private(set) var isReaderPresent = false

    private let queue = DispatchQueue(label: "clearmic.readermonitor")
    private var started = false
    private var attached: AudioDeviceID = 0
    private var devicesBlock: AudioObjectPropertyListenerBlock?
    private var runningBlock: AudioObjectPropertyListenerBlock?

    private static var systemObject: AudioObjectID { AudioObjectID(kAudioObjectSystemObject) }
    private static var devicesAddress: AudioObjectPropertyAddress {
        AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDevices,
                                   mScope: kAudioObjectPropertyScopeGlobal,
                                   mElement: kAudioObjectPropertyElementMain)
    }
    private static var runningAddress: AudioObjectPropertyAddress {
        AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyDeviceIsRunningSomewhere,
                                   mScope: kAudioObjectPropertyScopeGlobal,
                                   mElement: kAudioObjectPropertyElementMain)
    }

    func start() {
        queue.async { [weak self] in
            guard let self = self, !self.started else { return }
            self.started = true
            var addr = Self.devicesAddress
            let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in self?.rescan() }
            self.devicesBlock = block
            AudioObjectAddPropertyListenerBlock(Self.systemObject, &addr, self.queue, block)
            self.rescan()
        }
    }

    /// Removes the listeners. Waits for the queue, so no callback runs after it returns.
    func stop() {
        queue.sync {
            guard started else { return }
            started = false
            detachRunning()
            if let block = devicesBlock {
                var addr = Self.devicesAddress
                AudioObjectRemovePropertyListenerBlock(Self.systemObject, &addr, queue, block)
            }
            devicesBlock = nil
        }
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            self.deviceID = 0
            self.isReaderPresent = false
        }
    }

    deinit { stop() }

    // MARK: - Private. All of this runs on `queue`.

    private func rescan() {
        guard started else { return }
        // Always attach again. The same device ID does not prove that the old listener still works.
        detachRunning()
        let dev = lookupDevice()
        if dev != 0 {
            var addr = Self.runningAddress
            let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in self?.publishRunning() }
            runningBlock = block
            if AudioObjectAddPropertyListenerBlock(dev, &addr, queue, block) == noErr {
                attached = dev
            } else {
                runningBlock = nil
            }
        }
        // Read after the listener is in place, so no change is lost.
        let running = dev != 0 && readRunning(dev)
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            if self.deviceID != dev { self.deviceID = dev }
            if self.isReaderPresent != running { self.isReaderPresent = running }
        }
    }

    private func publishRunning() {
        guard started, attached != 0 else { return }
        let running = readRunning(attached)
        DispatchQueue.main.async { [weak self] in
            guard let self = self, self.isReaderPresent != running else { return }
            self.isReaderPresent = running
        }
    }

    private func detachRunning() {
        if attached != 0, let block = runningBlock {
            var addr = Self.runningAddress
            // This fails if the device is already gone. That is fine.
            AudioObjectRemovePropertyListenerBlock(attached, &addr, queue, block)
        }
        attached = 0
        runningBlock = nil
    }

    private func lookupDevice() -> AudioDeviceID {
        var addr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyTranslateUIDToDevice,
                                              mScope: kAudioObjectPropertyScopeGlobal,
                                              mElement: kAudioObjectPropertyElementMain)
        var uid: CFString = Self.deviceUID as CFString
        var dev = AudioDeviceID(kAudioObjectUnknown)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        let st = withUnsafePointer(to: &uid) { p in
            AudioObjectGetPropertyData(Self.systemObject, &addr, UInt32(MemoryLayout<CFString>.size), p, &size, &dev)
        }
        return st == noErr ? dev : 0
    }

    private func readRunning(_ dev: AudioDeviceID) -> Bool {
        var addr = Self.runningAddress
        var value: UInt32 = 0
        var size = UInt32(MemoryLayout<UInt32>.size)
        guard AudioObjectGetPropertyData(dev, &addr, 0, nil, &size, &value) == noErr else { return false }
        return value != 0
    }
}

/// Connects the monitor, the rules, and the live mic. It lives on the main thread.
final class AutoLiveMicController: ObservableObject {
    /// A short line for the window. Empty if the setting is off.
    @Published private(set) var statusText: String = ""

    let monitor = VirtualMicReaderMonitor()
    private var logic = AutoLiveMicLogic()
    private var stopWork: DispatchWorkItem?
    private var lastBlockReason: String?
    private var cancellables = Set<AnyCancellable>()

    private let bridge: CoreAudioBridge
    private let daemon: DaemonClient
    private let installer: DriverInstaller
    /// The microphone that the button would use.
    var inputDeviceID: () -> AudioDeviceID = { 0 }
    /// Sends the current options to the engine, as the button does.
    var pushConfig: () -> Void = {}

    init(bridge: CoreAudioBridge, daemon: DaemonClient, installer: DriverInstaller) {
        self.bridge = bridge
        self.daemon = daemon
        self.installer = installer

        monitor.$isReaderPresent
            .removeDuplicates()
            .receive(on: DispatchQueue.main)
            .sink { [weak self] present in
                guard let self = self else { return }
                self.apply(self.logic.readerChanged(present, live: self.bridge.isRunning))
            }
            .store(in: &cancellables)

        // The next run loop turn: a restart after a microphone problem sets its flag after the stop.
        bridge.$isRunning
            .removeDuplicates()
            .receive(on: DispatchQueue.main)
            .sink { [weak self] running in
                guard let self = self else { return }
                if !running && !self.bridge.isRunning && !self.bridge.isRestarting {
                    self.apply(self.logic.liveEndedByItself())
                }
                self.refreshStatus()
            }
            .store(in: &cancellables)

        Publishers.Merge4(
            daemon.$isReady.map { _ in () }.eraseToAnyPublisher(),
            daemon.$socketPath.map { _ in () }.eraseToAnyPublisher(),
            installer.$micAuthStatus.map { _ in () }.eraseToAnyPublisher(),
            monitor.$deviceID.map { _ in () }.eraseToAnyPublisher()
        )
        .receive(on: DispatchQueue.main)
        .sink { [weak self] in self?.prerequisitesChanged() }
        .store(in: &cancellables)
    }

    deinit { stopWork?.cancel() }

    /// Starts or stops the listening. Call it with the value of the setting.
    func setEnabled(_ on: Bool) {
        if on { monitor.start() }
        apply(logic.setEnabled(on, live: bridge.isRunning))
        if !on { monitor.stop() }
        refreshStatus()
    }

    func prerequisitesChanged() {
        apply(logic.prerequisitesChanged(live: bridge.isRunning))
        refreshStatus()
    }

    /// The user starts the live mic with the button.
    func userStarted() {
        apply(logic.userStarted())
        refreshStatus()
    }

    /// The user stops the live mic with the button.
    func userStopped() {
        apply(logic.userStopped())
        refreshStatus()
    }

    // MARK: - Private

    private func apply(_ effects: [AutoLiveMicLogic.Effect]) {
        for effect in effects {
            switch effect {
            case .start:
                if tryStart() { logic.startRequested() } else { logic.startBlocked() }
            case .stopNow:
                // stop() also cancels a restart that waits.
                bridge.stop()
                daemon.resetStream()
            case .scheduleStop:
                stopWork?.cancel()
                let work = DispatchWorkItem { [weak self] in
                    guard let self = self else { return }
                    self.apply(self.logic.stopDelayEnded())
                    self.refreshStatus()
                }
                stopWork = work
                DispatchQueue.main.asyncAfter(deadline: .now() + AutoLiveMicLogic.stopDelay, execute: work)
            case .cancelStop:
                stopWork?.cancel()
                stopWork = nil
            }
        }
        refreshStatus()
    }

    /// Starts with the driver feed only. Shows no error: a missing prerequisite gives a quiet status.
    private func tryStart() -> Bool {
        let output = monitor.deviceID
        let input = inputDeviceID()
        let reason: String?
        if output == 0 {
            reason = "the virtual mic driver is not installed"
        } else if !daemon.isReady || daemon.socketPath == nil {
            reason = "the engine is not ready"
        } else if installer.micAuthStatus != .authorized {
            reason = "the microphone is not allowed"
        } else if input == 0 {
            reason = "no microphone is selected"
        } else if !bridge.supportsFeedDevice(output) {
            reason = "the driver has no private feed"
        } else {
            reason = nil
        }
        lastBlockReason = reason
        guard reason == nil, let socket = daemon.socketPath else { return false }
        pushConfig()
        bridge.start(inputDeviceID: input, outputDeviceID: output, socketPath: socket, requireFeed: true)
        return true
    }

    private func refreshStatus() {
        guard logic.enabled else {
            if !statusText.isEmpty { statusText = "" }
            return
        }
        let text: String
        if bridge.isRunning && logic.ownsLive {
            text = logic.stopPending
                ? "No app uses the virtual mic now. The live mic stops soon."
                : "Started for an app that uses the virtual mic."
        } else if logic.blocked, let reason = lastBlockReason {
            text = "An app uses the virtual mic, but \(reason)."
        } else if logic.suppressed {
            text = "You stopped the live mic. It starts again when an app opens the virtual mic."
        } else if monitor.deviceID == 0 {
            text = "The virtual mic driver is not installed."
        } else {
            text = "Waits for an app that uses the virtual mic."
        }
        if statusText != text { statusText = text }
    }
}
