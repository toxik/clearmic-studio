import AppKit
import AVFoundation
import Foundation

/// Installs and uninstalls the bundled ClearMic.driver in /Library/Audio/Plug-Ins/HAL/.
/// The app opens a package from its Resources folder with the macOS Installer app.
/// The Installer prompt accepts Touch ID or the admin password.
/// If the package is missing, or the user asks for it, the app uses the old
/// AppleScript password prompt instead.
/// The class also converts dropped Voice Memos (.m4a/.wav/.mp3/.flac) with the macOS
/// afconvert tool and opens System Settings panes.
/// Holds the last driver fingerprint between polls. Only the polling queue uses it.
private final class FingerprintBox {
    var value: String?
}

final class DriverInstaller: ObservableObject {
    @Published var isInstalling: Bool = false
    @Published var isImportingVoice: Bool = false
    @Published var installError: String? = nil
    @Published var micAuthStatus: AVAuthorizationStatus = AVCaptureDevice.authorizationStatus(for: .audio)

    /// True while the app waits for the macOS Installer to finish.
    @Published var isWaitingForInstaller: Bool = false

    private let halDir = "/Library/Audio/Plug-Ins/HAL"
    private let installPkgName = "ClearMic-Install.pkg"
    private let uninstallPkgName = "ClearMic-Uninstall.pkg"
    private let installerAppURL = URL(fileURLWithPath: "/System/Library/CoreServices/Installer.app")
    private let installerWaitTimeout: TimeInterval = 600
    private let installerPollInterval: TimeInterval = 1
    /// Number of the current wait. A new number stops an older wait.
    private var waitToken = 0
    private let installedPath = "/Library/Audio/Plug-Ins/HAL/ClearMic.driver"

    var isDriverFileInstalled: Bool {
        FileManager.default.fileExists(atPath: installedPath)
    }

    var bundledDriverPath: String? {
        if let res = Bundle.main.resourceURL {
            let p = res.appendingPathComponent("ClearMic.driver").path
            if FileManager.default.fileExists(atPath: p) { return p }
        }
        return nil
    }

    func refreshMicStatus() {
        DispatchQueue.main.async {
            self.micAuthStatus = AVCaptureDevice.authorizationStatus(for: .audio)
        }
    }

    func requestMicAccess() {
        let status = AVCaptureDevice.authorizationStatus(for: .audio)
        if status == .notDetermined {
            AVCaptureDevice.requestAccess(for: .audio) { [weak self] _ in
                self?.refreshMicStatus()
            }
        } else if status == .denied || status == .restricted {
            openMicrophoneSettings()
        }
    }

    private func bundledPackageURL(_ name: String) -> URL? {
        guard let res = Bundle.main.resourceURL else { return nil }
        let url = res.appendingPathComponent(name)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    /// Reads the version of a driver bundle: "short version (build)".
    private func driverVersion(at bundlePath: String) -> String? {
        let plist = bundlePath + "/Contents/Info.plist"
        guard let dict = NSDictionary(contentsOfFile: plist) else { return nil }
        let short = dict["CFBundleShortVersionString"] as? String ?? ""
        let build = dict["CFBundleVersion"] as? String ?? ""
        return "\(short) (\(build))"
    }

    var installedDriverVersion: String? { driverVersion(at: installedPath) }

    var bundledDriverVersion: String? {
        bundledDriverPath.flatMap { driverVersion(at: $0) }
    }

    /// Identity of the installed driver folder. It changes when the Installer replaces the driver.
    private func installedFingerprint() -> String? {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: installedPath) else { return nil }
        let node = (attrs[.systemFileNumber] as? NSNumber)?.stringValue ?? ""
        let date = (attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        return "\(node)/\(date)"
    }

    /// Installs the driver. Uses the macOS Installer unless `usePasswordPrompt` is true
    /// or the package is missing. Then it uses the AppleScript password prompt.
    func installBundledDriver(usePasswordPrompt: Bool = false, completion: @escaping (Bool) -> Void) {
        guard let src = bundledDriverPath else {
            installError = "Bundled ClearMic.driver was not found inside the app."
            completion(false)
            return
        }
        if !usePasswordPrompt, let pkg = bundledPackageURL(installPkgName) {
            let expected = bundledDriverVersion
            let before = installedFingerprint()
            // The package script removes the old driver first, so the folder can be missing for
            // a short time. A missing folder never counts as done. The driver counts as installed
            // only when its files are complete, it is new, and it did not change between two polls.
            let lastSeen = FingerprintBox()
            runInstallerPackage(pkg, completion: completion) { [weak self] in
                guard let self = self else { return false }
                let fm = FileManager.default
                guard fm.fileExists(atPath: self.installedPath),
                      fm.fileExists(atPath: self.installedPath + "/Contents/MacOS/ClearMic"),
                      self.installedDriverVersion == expected,
                      let now = self.installedFingerprint(),
                      now != before else {
                    lastSeen.value = nil
                    return false
                }
                defer { lastSeen.value = now }
                return lastSeen.value == now
            }
            return
        }
        let escapedSrc = src.replacingOccurrences(of: "'", with: "'\\''")
        let shellCmd = """
        mkdir -p '\(halDir)' && \
        rm -rf '\(installedPath)' && \
        cp -R '\(escapedSrc)' '\(installedPath)' && \
        chown -R root:wheel '\(installedPath)' && \
        chmod -R a+rX '\(installedPath)' && \
        killall -9 coreaudiod || true
        """
        runAdminScript(shellCmd, waitSeconds: 1.5, completion: completion)
    }

    /// Removes the driver. Uses the macOS Installer unless `usePasswordPrompt` is true
    /// or the package is missing. Then it uses the AppleScript password prompt.
    func uninstallDriver(usePasswordPrompt: Bool = false, completion: @escaping (Bool) -> Void) {
        if !usePasswordPrompt, let pkg = bundledPackageURL(uninstallPkgName) {
            runInstallerPackage(pkg, completion: completion) { [weak self] in
                guard let self = self else { return false }
                return !FileManager.default.fileExists(atPath: self.installedPath)
            }
            return
        }
        let shellCmd = """
        rm -rf '\(installedPath)' && \
        killall -9 coreaudiod || true
        """
        runAdminScript(shellCmd, waitSeconds: 1.2, completion: completion)
    }

    /// Stops waiting for the macOS Installer. The user can press the button again.
    func cancelWaitingForInstaller() {
        guard isWaitingForInstaller else { return }
        waitToken += 1
        isWaitingForInstaller = false
        isInstalling = false
    }

    /// Opens a package with the macOS Installer app. Then polls on a background queue
    /// until `isDone` is true. The wait ends when:
    /// - `isDone` is true (success),
    /// - the Installer app quits and `isDone` is still false (the user closed it),
    /// - the timeout passes, or the user calls `cancelWaitingForInstaller()`.
    /// The main thread is never blocked.
    private func runInstallerPackage(_ pkg: URL,
                                     completion: @escaping (Bool) -> Void,
                                     isDone: @escaping () -> Bool) {
        isInstalling = true
        isWaitingForInstaller = true
        installError = nil
        waitToken += 1
        let token = waitToken

        let config = NSWorkspace.OpenConfiguration()
        config.activates = true
        NSWorkspace.shared.open([pkg], withApplicationAt: installerAppURL, configuration: config) { [weak self] app, error in
            guard let self = self else { return }
            if let error = error {
                DispatchQueue.main.async {
                    guard token == self.waitToken else { return }
                    self.finishWait(success: false,
                                    message: "Could not open the macOS Installer: \(error.localizedDescription)",
                                    completion: completion)
                }
                return
            }
            DispatchQueue.global(qos: .userInitiated).async {
                let deadline = Date().addingTimeInterval(self.installerWaitTimeout)
                var installerQuit = false
                while Date() < deadline {
                    if token != self.waitToken { return }
                    if isDone() {
                        // The script of the package can still run. Give it time to end.
                        Thread.sleep(forTimeInterval: 2.0)
                        DispatchQueue.main.async {
                            guard token == self.waitToken else { return }
                            self.finishWait(success: true, message: nil, completion: completion)
                        }
                        return
                    }
                    if let app = app, app.isTerminated {
                        // Check one more time. The files can appear just before the Installer quits.
                        Thread.sleep(forTimeInterval: 1.5)
                        if isDone() { continue }
                        installerQuit = true
                        break
                    }
                    Thread.sleep(forTimeInterval: self.installerPollInterval)
                }
                DispatchQueue.main.async {
                    guard token == self.waitToken else { return }
                    if installerQuit {
                        // The user closed the Installer. This is not an error.
                        self.finishWait(success: false, message: nil, completion: completion)
                    } else {
                        self.finishWait(success: false,
                                        message: "The install did not finish in time. Press the button to try again.",
                                        completion: completion)
                    }
                }
            }
        }
    }

    private func finishWait(success: Bool, message: String?, completion: @escaping (Bool) -> Void) {
        isWaitingForInstaller = false
        isInstalling = false
        installError = success ? nil : message
        completion(success)
    }

    /// Converts any macOS-readable audio file (.m4a Voice Memo, .wav, .mp3, .aiff, .caf)
    /// into a clean 48 kHz mono float32 WAV for Voice Print enrollment.
    func convertDroppedAudioToWav48k(from url: URL, completion: @escaping (String?) -> Void) {
        DispatchQueue.main.async {
            self.isImportingVoice = true
            self.installError = nil
        }
        DispatchQueue.global(qos: .userInitiated).async {
            let resolved = (url as NSURL).filePathURL ?? url
            let accessed = resolved.startAccessingSecurityScopedResource()
            defer {
                if accessed { resolved.stopAccessingSecurityScopedResource() }
            }

            let outPath = NSTemporaryDirectory() + "clearmic_dropped_\(UUID().uuidString).wav"
            try? FileManager.default.removeItem(atPath: outPath)

            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/usr/bin/afconvert")
            proc.arguments = ["-f", "WAVE", "-d", "LEF32@48000", "-c", "1", resolved.path, outPath]
            let errPipe = Pipe()
            proc.standardError = errPipe
            proc.standardOutput = errPipe

            do {
                try proc.run()
                proc.waitUntilExit()
                let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
                let errMsg = String(data: errData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                let ok = (proc.terminationStatus == 0) && FileManager.default.fileExists(atPath: outPath)
                DispatchQueue.main.async {
                    self.isImportingVoice = false
                    if !ok {
                        let detail = errMsg.isEmpty ? "exit \(proc.terminationStatus)" : errMsg
                        self.installError = "Could not decode \(resolved.lastPathComponent): \(detail)"
                    }
                    completion(ok ? outPath : nil)
                }
            } catch {
                DispatchQueue.main.async {
                    self.isImportingVoice = false
                    self.installError = "Could not decode \(resolved.lastPathComponent): \(error.localizedDescription)"
                    completion(nil)
                }
            }
        }
    }

    private func runAdminScript(_ shellCmd: String, waitSeconds: Double, completion: @escaping (Bool) -> Void) {
        isInstalling = true
        installError = nil
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self = self else { return }
            let escapedForAS = shellCmd
                .replacingOccurrences(of: "\\", with: "\\\\")
                .replacingOccurrences(of: "\"", with: "\\\"")
            let scriptSrc = "do shell script \"\(escapedForAS)\" with administrator privileges"

            var errDict: NSDictionary?
            let script = NSAppleScript(source: scriptSrc)
            let result = script?.executeAndReturnError(&errDict)

            if result != nil {
                Thread.sleep(forTimeInterval: waitSeconds)
            }

            DispatchQueue.main.async {
                self.isInstalling = false
                if result != nil {
                    self.installError = nil
                    completion(true)
                } else {
                    let msg = (errDict?[NSAppleScript.errorMessage] as? String) ?? "Action cancelled."
                    if !msg.localizedCaseInsensitiveContains("cancel") && !msg.contains("-128") {
                        self.installError = msg
                    }
                    completion(false)
                }
            }
        }
    }

    func openSoundSettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.Sound-Settings.extension") {
            NSWorkspace.shared.open(url)
        }
    }

    func openMicrophoneSettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone") {
            NSWorkspace.shared.open(url)
        }
    }
}
