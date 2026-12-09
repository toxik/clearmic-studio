import AppKit
import Combine
import SwiftUI

extension Notification.Name {
    /// The menu bar item posts this notification. ContentView starts or stops the live mic.
    static let clearMicToggleLive = Notification.Name("ClearMicToggleLive")
}

/// UserDefaults key for the "Keep in menu bar" setting. The default is off.
let kMenuBarModeKey = "menuBarMode"

final class AppDelegate: NSObject, NSApplicationDelegate, NSMenuDelegate {
    var window: NSWindow!
    private var statusItem: NSStatusItem?
    private var menuBarMode = false
    private let toggleItem = NSMenuItem(title: "Start live mic", action: #selector(toggleLive), keyEquivalent: "")
    private let stateItem = NSMenuItem(title: "Starting engine...", action: nil, keyEquivalent: "")
    private var subscriptions = Set<AnyCancellable>()
    let devices = AudioDeviceManager()
    let installer = DriverInstaller()
    let daemon = DaemonClient()
    let bridge = CoreAudioBridge()
    let dropController = AudioDropController()

    func applicationDidFinishLaunching(_ notification: Notification) {
        let rootView = ContentView(
            devices: devices,
            installer: installer,
            daemon: daemon,
            bridge: bridge,
            dropController: dropController
        )
        let hosting = NSHostingView(rootView: rootView)
        // Keep only the minimum size rule. With the default options, the hosting view measures
        // the full content three times for each meter update.
        hosting.sizingOptions = [.minSize]
        let dropHost = AudioDropHostView(childView: hosting, controller: dropController)
        // The window opens as tall as the content, but never taller than the visible area of the
        // screen. The content scrolls, and the user can make the window shorter (see the ScrollView in ContentView).
        let visible = (NSScreen.main ?? NSScreen.screens.first)?.visibleFrame.height ?? 660
        // 1080 points is about the height of all the content. A measurement of a ScrollView is not
        // reliable, so the app uses this constant. The 60 points leave room for the title bar.
        let initialHeight = min(1080, max(visible - 60, 300))
        window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 760, height: initialHeight),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "ClearMic Studio"
        window.titlebarAppearsTransparent = true
        window.appearance = NSAppearance(named: .darkAqua)
        window.backgroundColor = Palette.groundNS
        window.contentView = dropHost
        window.isReleasedWhenClosed = false
        window.center()
        observeEngineState()
        observeWindowVisibility()
        applyMenuBarMode()
        NotificationCenter.default.addObserver(
            self, selector: #selector(defaultsChanged), name: UserDefaults.didChangeNotification, object: nil
        )
        showWindow()
    }

    // MARK: - Menu bar

    @objc private func defaultsChanged() {
        DispatchQueue.main.async { self.applyMenuBarMode() }
    }

    /// Menu bar mode on: a menu bar item, no Dock icon, and the app stays open without a window.
    /// Menu bar mode off: a Dock icon, and the app quits when the window closes.
    private func applyMenuBarMode() {
        let wanted = UserDefaults.standard.bool(forKey: kMenuBarModeKey)
        if wanted == menuBarMode && (statusItem != nil) == wanted { return }
        menuBarMode = wanted
        if wanted {
            if statusItem == nil { setupStatusItem() }
            NSApp.setActivationPolicy(.accessory)
        } else {
            if let item = statusItem {
                NSStatusBar.system.removeStatusItem(item)
                statusItem = nil
            }
            NSApp.setActivationPolicy(.regular)
        }
        // A change of activation policy can hide the window. Show it again if it was open.
        if window.isVisible { showWindow() }
    }

    private func setupStatusItem() {
        let statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        self.statusItem = statusItem
        let menu = NSMenu()
        menu.delegate = self
        menu.autoenablesItems = false
        stateItem.isEnabled = false
        toggleItem.target = self
        menu.addItem(stateItem)
        menu.addItem(toggleItem)
        menu.addItem(.separator())
        let open = NSMenuItem(title: "Open ClearMic Studio", action: #selector(showWindow), keyEquivalent: "")
        open.target = self
        menu.addItem(open)
        menu.addItem(.separator())
        let quit = NSMenuItem(title: "Quit ClearMic Studio", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        menu.addItem(quit)
        statusItem.menu = menu
        refreshStatus(running: bridge.isRunning, engineReady: daemon.isReady && daemon.socketPath != nil)
    }

    /// A hidden window needs no meter or stats updates. Hidden means closed, minimized, or covered.
    private func observeWindowVisibility() {
        let names: [Notification.Name] = [
            NSWindow.didChangeOcclusionStateNotification,
            NSWindow.didMiniaturizeNotification,
            NSWindow.didDeminiaturizeNotification,
            NSWindow.willCloseNotification,
            NSWindow.didBecomeKeyNotification,
        ]
        for name in names {
            NotificationCenter.default.addObserver(
                self, selector: #selector(windowVisibilityChanged), name: name, object: window
            )
        }
        windowVisibilityChanged(nil)
    }

    @objc private func windowVisibilityChanged(_ note: Notification? = nil) {
        // The window still reports visible while willClose runs.
        let closing = note?.name == NSWindow.willCloseNotification
        let visible = !closing
            && window.isVisible
            && !window.isMiniaturized
            && window.occlusionState.contains(.visible)
        bridge.setWindowVisible(visible)
        daemon.stats.setWindowVisible(visible)
    }

    private func observeEngineState() {
        bridge.$isRunning
            .combineLatest(daemon.$isReady, daemon.$socketPath)
            .receive(on: DispatchQueue.main)
            .sink { [weak self] running, ready, socket in
                self?.refreshStatus(running: running, engineReady: ready && socket != nil)
            }
            .store(in: &subscriptions)
    }

    private func refreshStatus(running: Bool, engineReady: Bool) {
        guard let statusItem = statusItem else { return }
        let symbol = running ? "waveform.circle.fill" : "waveform"
        let label = running ? "ClearMic Studio: live" : "ClearMic Studio: not live"
        let image = NSImage(systemSymbolName: symbol, accessibilityDescription: label)
        image?.isTemplate = true
        statusItem.button?.image = image
        statusItem.button?.toolTip = label
        stateItem.title = running ? "Live" : (engineReady ? "Ready. Not sending audio." : "Starting engine...")
        toggleItem.title = running ? "Stop live mic" : "Start live mic"
        toggleItem.isEnabled = running || engineReady
    }

    func menuNeedsUpdate(_ menu: NSMenu) {
        refreshStatus(running: bridge.isRunning, engineReady: daemon.isReady && daemon.socketPath != nil)
    }

    @objc private func toggleLive() {
        NotificationCenter.default.post(name: .clearMicToggleLive, object: nil)
    }

    @objc private func showWindow() {
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        showWindow()
        return true
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        // In menu bar mode, the app stays open after the window closes.
        return !menuBarMode
    }

    func applicationWillTerminate(_ notification: Notification) {
        bridge.stop()
        daemon.stop()
    }
}

@main
struct ClearMicMain {
    static func main() {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        let delegate = AppDelegate()
        app.delegate = delegate
        app.run()
    }
}
