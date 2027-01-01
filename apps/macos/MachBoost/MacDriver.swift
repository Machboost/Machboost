import AppKit
import ApplicationServices
import MachBoostDaemonClient

typealias BotMacAccess = MachBoostDaemonClient.BotMacAccess
typealias BotMacAction = MachBoostDaemonClient.BotMacAction
typealias BotMacApp = MachBoostDaemonClient.BotMacApp
typealias BotMacElement = MachBoostDaemonClient.BotMacElement
typealias BotMacScreen = MachBoostDaemonClient.BotMacScreen
typealias BotMacOutcome = BotActionOutcome<BotMacScreen>

/// Works Mac apps. Everything it is given has already been allowed.
protocol MacDriver: Sendable {
    func apps() async -> [BotMacScreen.ListedApp]
    func open(_ appID: String, window: String?) async throws
    /// Opens an app without looking at it, which needs no permission.
    func launch(_ appID: String) async throws
    func read(_ appID: String) async throws -> BotMacScreen
    /// Where something is, in points from the top left of the main screen. Fails unless
    /// it still is what was agreed to.
    func frame(of target: MacTarget) async throws -> CGRect
    func frame(ofMenu name: String, in appID: String) async throws -> CGRect
    func press(_ target: MacTarget) async throws
    /// Returns what the person should know, such as that the result could not be checked.
    func type(_ text: String, into target: MacTarget, replacing: Bool) async throws -> String?
    /// Chooses a menu item, or lists a menu when the path stops at one.
    func choose(_ path: [String], in appID: String, window: String?) async throws -> String?
    func press(_ shortcut: MacShortcut, in appID: String, window: String?) async throws
    func scroll(_ appID: String, target: MacTarget?, up: Bool) async throws
}

struct MacTarget: Equatable, Sendable {
    let appID: String
    let ref: Int
    let expect: BotMacAction.Expectation
}

struct MacShortcut: Equatable, Sendable {
    let key: String
    let modifiers: [String]
}

/// Why something was not done, in words for the bot.
struct MacProblem: Error, Equatable {
    let message: String

    init(_ message: String) { self.message = message }

    static let changed = MacProblem("The window has changed since you last read it. Nothing was done.")
}

/// What no bot may touch, whatever the server says.
enum MacAppRules {
    /// The same list as `BLOCKED_APPS` in `mac_apps.py`, checked by a test there.
    static let blocked = [
        "io.machboost", "com.apple.keychainaccess", "com.apple.passwords", "com.1password", "com.agilebits",
        "com.bitwarden", "com.lastpass", "com.dashlane", "com.nordpass", "com.nordsec.nordpass",
        "com.keepersecurity", "com.callpod.keepermac", "me.proton.pass", "org.keepassxc",
        "com.hicknhacksoftware.macpass", "com.markmcguill.strongbox", "com.siber.roboform", "in.sinew.enpass",
        "in.sinew.enpass-desktop", "com.outercorner.secrets", "com.authy", "com.apple.systempreferences",
        "com.apple.systemsettings", "com.apple.securityagent", "com.apple.localauthentication",
        "com.apple.coreautha", "com.apple.loginwindow", "com.apple.coreservicesuiagent",
        "com.apple.usernotificationcenter", "com.apple.accessibility", "com.apple.universalaccessauthwarn",
        "com.apple.installer", "com.apple.migrateassistant", "com.apple.bluetoothuiserver",
        "com.apple.screensharing", "com.apple.diskutility", "com.apple.directoryutility", "com.apple.wifi",
        "com.apple.terminal", "com.apple.scripteditor2", "com.apple.automator", "com.apple.shortcuts",
        "com.googlecode.iterm2", "dev.warp", "net.kovidgoyal.kitty", "com.github.wez.wezterm", "org.alacritty",
        "io.alacritty", "com.mitchellh.ghostty", "co.zeit.hyper", "org.tabby", "com.termius",
        "com.panic.prompt", "com.runningwithcrayons.alfred", "com.raycast",
    ]

    static func isBlocked(_ appID: String) -> Bool {
        let appID = appID.lowercased()
        return appID == Bundle.main.bundleIdentifier?.lowercased()
            || blocked.contains { appID == $0 || appID.hasPrefix("\($0).") || appID.hasPrefix("\($0)-") }
    }

    private static let privateNames = try? NSRegularExpression(
        pattern: #"\b(pass ?(word|code|phrase|key)s?|pin|card number|cvv|cvc|(security|verification|one.time|recovery|backup|authentication|login|2fa) ?(code|key|pin)s?|otp|private key|secret|social security|ssn|routing number|account number|iban)\b"#,
        options: .caseInsensitive
    )

    /// Whether a name says that its value is for the owner only.
    static func isPrivate(_ name: String) -> Bool {
        privateNames?.firstMatch(in: name, range: NSRange(name.startIndex..., in: name)) != nil
    }
}

/// Whether macOS lets MachBoost use other apps. Only the person can change that.
@MainActor
protocol MacPermission {
    var isGranted: Bool { get }
    /// Opens the page of System Settings where the person can turn it on.
    func openSettings()
}

struct AccessibilityPermission: MacPermission {
    private static let page = "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"

    var isGranted: Bool { AXIsProcessTrusted() }

    func openSettings() {
        guard let url = URL(string: Self.page) else { return }
        NSWorkspace.shared.open(url)
    }
}

/// The apps on this Mac that a person could choose.
enum MacAppCatalog {
    static func launch(_ id: String) async throws {
        guard let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: id) else {
            throw MacProblem("That app is not on this Mac any more.")
        }
        _ = try await NSWorkspace.shared.openApplication(at: url, configuration: .init())
    }

    private static let folders = ["/Applications", "/System/Applications", "/System/Applications/Utilities"]

    static func apps() -> [BotMacScreen.ListedApp] {
        let running = NSWorkspace.shared.runningApplications.filter { $0.activationPolicy == .regular }
        let open = Set(running.compactMap(\.bundleIdentifier))
        let home = FileManager.default.homeDirectoryForCurrentUser.appending(path: "Applications")
        let folders = folders.map { URL(filePath: $0) } + [home]
        let installed = folders.flatMap { folder in
            (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        }
        var found: [String: String] = [:]
        for url in running.compactMap(\.bundleURL) + installed where url.pathExtension == "app" {
            if let app = app(at: url) { found[app.id] = app.name }
        }
        return found
            .map { BotMacScreen.ListedApp(id: $0.key, name: $0.value, open: open.contains($0.key)) }
            .sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    /// Nil for anything that is not an app, or that no bot may use.
    static func app(at url: URL) -> BotMacApp? {
        guard let id = Bundle(url: url)?.bundleIdentifier, !MacAppRules.isBlocked(id) else { return nil }
        let name = FileManager.default.displayName(atPath: url.path)
        return BotMacApp(id: id, name: name.hasSuffix(".app") ? String(name.dropLast(4)) : name)
    }
}
