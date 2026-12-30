import AppKit
import SwiftData
import SwiftUI

@main
struct MachBoostApp: App {
    @NSApplicationDelegateAdaptor(MachBoostAppDelegate.self)
    private var appDelegate
    @State private var appState: AppState
    @StateObject private var updates: UpdateController
    private let modelContainer: ModelContainer

    init() {
        let appState = AppState()
        _appState = State(initialValue: appState)
        _updates = StateObject(wrappedValue: UpdateController())
        do {
            let schema = Schema([
                Conversation.self,
                ChatMessage.self,
                ChatAttachment.self,
            ])
            let isUITesting = ProcessInfo.processInfo.environment["MACHBOOST_UI_TESTING"] == "1"
            let configuration = ModelConfiguration(
                schema: schema,
                isStoredInMemoryOnly: isUITesting
            )
            modelContainer = try ModelContainer(for: schema, configurations: configuration)
        } catch {
            fatalError("Could not open the local MachBoost chat store: \(error)")
        }
    }

    var body: some Scene {
        WindowGroup(id: "main") {
            RootView(updates: updates)
                .environment(appState)
                .task {
                    appDelegate.appState = appState
                    let environment = ProcessInfo.processInfo.environment
                    if environment["MACHBOOST_UI_TESTING"] == "1" {
                        await appState.startUITestMode()
#if DEBUG
                        await DebugSnapshot.captureIfRequested()
#endif
                    } else if
                        environment["MACHBOOST_TESTING"] != "1",
                        environment["XCTestConfigurationFilePath"] == nil
                    {
                        await appState.start()
                    }
                }
        }
        .modelContainer(modelContainer)
        .defaultSize(width: 1_180, height: 780)
        .commands {
            CommandGroup(after: .appInfo) {
                Button(
                    "Check for Updates…"
                ) {
                    updates.checkForUpdates()
                }
                .disabled(!updates.isAvailable)
            }
            WindowCommands()
        }

        MenuBarExtra {
            MenuBarContent()
                .environment(appState)
        } label: {
            Image("MenuBarIcon")
                .renderingMode(.template)
                .resizable()
                .scaledToFit()
                .frame(width: 18, height: 18)
                .accessibilityLabel("MachBoost")
                .help(appState.serverIsRunning ? "MachBoost: server running" : "MachBoost: server stopped")
                .modifier(BotRequestPresenter(appState: appState))
        }
        .menuBarExtraStyle(.menu)

        Settings {
            SettingsView(updates: updates)
                .environment(appState)
                .appControlStyles()
                .frame(width: 680, height: 540)
        }
    }
}

/// Brings a window forward when a notification asks for a bot. It lives in the menu
/// bar item because that outlasts the window.
private struct BotRequestPresenter: ViewModifier {
    @Environment(\.openWindow) private var openWindow
    let appState: AppState

    func body(content: Content) -> some View {
        content.onChange(of: appState.requestedBotID) { _, requested in
            guard requested != nil else { return }
            let app = NSApplication.shared
            app.activate(ignoringOtherApps: true)
            if let window = app.windows.first(where: { $0.canBecomeMain && ($0.isVisible || $0.isMiniaturized) }) {
                window.makeKeyAndOrderFront(nil)
            } else {
                openWindow(id: "main")
            }
        }
    }
}

private struct MenuBarContent: View {
    @Environment(AppState.self) private var appState
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        Button("Open MachBoost") {
            openWindow(id: "main")
            NSApplication.shared.activate(ignoringOtherApps: true)
        }

        Divider()

        Label(
            appState.serverIsRunning ? "Server running" : "Server stopped",
            systemImage: appState.serverIsRunning ? "checkmark.circle.fill" : "xmark.circle"
        )

        if appState.serverIsRunning {
            Button("Pause serving") {
                Task { await appState.pauseServer() }
            }
        } else {
            Button("Resume serving") {
                Task { await appState.resumeServer() }
            }
        }

        if appState.loadedModels.isEmpty {
            Text("No loaded models")
        } else {
            Menu("Loaded models") {
                ForEach(appState.loadedModels) { model in
                    Button {
                        Task { await appState.stop(model: model.model) }
                    } label: {
                        Label(model.model, systemImage: "eject")
                    }
                }
            }
        }

        Button("Unload all models") {
            Task { await appState.unloadAllModels() }
        }
        .disabled(appState.loadedModels.isEmpty)

        Divider()

        Button("Quit MachBoost") {
            NSApplication.shared.terminate(nil)
        }
        .keyboardShortcut("q")
    }
}

#if DEBUG
/// Writes the main window to a PNG and quits, for reviewing UI changes in
/// UI-test mode without screen-recording permission. Debug builds only.
@MainActor
enum DebugSnapshot {
    static func captureIfRequested() async {
        let environment = ProcessInfo.processInfo.environment
        if environment["MACHBOOST_UI_APPEARANCE"] == "dark" {
            NSApplication.shared.appearance = NSAppearance(named: .darkAqua)
        } else if environment["MACHBOOST_UI_APPEARANCE"] == "light" {
            NSApplication.shared.appearance = NSAppearance(named: .aqua)
        }
        // A size such as "760x560" checks the layout of a small window.
        let size = environment["MACHBOOST_UI_WINDOW_SIZE", default: ""].split(separator: "x").compactMap { Double($0) }
        if size.count == 2, let window = NSApplication.shared.windows.first(where: \.canBecomeMain) {
            window.setFrameAutosaveName("")
            window.setContentSize(NSSize(width: size[0], height: size[1]))
        }
        guard let path = environment["MACHBOOST_UI_SNAPSHOT"] else { return }
        let delay = Double(environment["MACHBOOST_UI_SNAPSHOT_DELAY"] ?? "") ?? 4
        try? await Task.sleep(for: .seconds(delay))
        guard
            let window = NSApplication.shared.windows
                .filter({ $0.isVisible && $0.contentView != nil })
                .max(by: { $0.frame.width * $0.frame.height < $1.frame.width * $1.frame.height }),
            let content = (window.attachedSheet ?? window).contentView
        else {
            return
        }
        let view = content.superview ?? content
        guard let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { return }
        view.cacheDisplay(in: view.bounds, to: bitmap)
        try? bitmap.representation(using: .png, properties: [:])?
            .write(to: URL(fileURLWithPath: path))
        NSApplication.shared.terminate(nil)
    }
}
#endif

@MainActor
final class MachBoostAppDelegate: NSObject, NSApplicationDelegate {
    weak var appState: AppState?
    private var terminating = false

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard
            !terminating,
            let appState,
            appState.daemon.state != .stopped
        else {
            return .terminateNow
        }
        terminating = true
        Task {
            await appState.shutdown()
            sender.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }

    func applicationWillTerminate(_ notification: Notification) {
        appState?.daemon.terminateImmediately()
    }
}
