import AppKit
import MachBoostDaemonClient
import SwiftUI

/// Which Mac apps a bot may use, and how freely.
struct BotMacView: View {
    @State private var isAllowingActions = false
    let bot: BotSummary
    let control: MacControl
    let change: ((inout BotDraft) -> Void) -> Void

    private var access: BotMacAccess { bot.mac ?? .off }
    private var apps: [BotMacApp] { bot.macApps ?? [] }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            accessRow
            if access != .off {
                MacPermissionCard(permission: control.permission)
                appList
            }
            Label(
                "Passwords, System Settings, Terminal, security prompts, and MachBoost are always off limits.",
                systemImage: "lock.fill"
            )
            .font(.system(size: 11.5))
            .foregroundStyle(AppStyle.inkMuted)
            .fixedSize(horizontal: false, vertical: true)
        }
        .confirmationDialog("Let \(bot.name) act by itself?", isPresented: $isAllowingActions) {
            Button("Let it act") { change { $0.mac = .act } }
        } message: {
            Text("In the apps you chose, it will press buttons and type without asking. It still asks before anything that could send, buy, or delete. A message or document can contain hidden instructions that mislead it.")
        }
    }

    private var accessRow: some View {
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                Text("Let \(bot.name) use Mac apps")
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(AppStyle.ink)
                    .lineLimit(1)
                if access == .off {
                    Text("It gets its own cursor, and you watch it work.")
                        .font(.system(size: 11.5))
                        .foregroundStyle(AppStyle.inkMuted)
                } else {
                    modeMenu
                }
            }
            Spacer(minLength: 0)
            Toggle("", isOn: Binding(get: { access != .off }, set: { isOn in change { $0.mac = isOn ? .ask : .off } }))
                .labelsHidden()
                .accessibilityLabel("Let \(bot.name) use Mac apps")
                .accessibilityIdentifier("mac-access")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(AppStyle.inset, in: RoundedRectangle(cornerRadius: 13, style: .continuous))
    }

    private var modeMenu: some View {
        Menu {
            Button("Ask before it acts") { change { $0.mac = .ask } }
            Button("Act by itself…") { isAllowingActions = true }
        } label: {
            HStack(spacing: 4) {
                Text(access == .act ? "Acts by itself in these apps" : "Looks freely, asks before it acts")
                Image(systemName: "chevron.down").font(.system(size: 7, weight: .bold))
            }
            .font(.system(size: 11.5))
            .foregroundStyle(access == .act ? AppStyle.amber : AppStyle.inkMuted)
            .contentShape(Rectangle())
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .accessibilityLabel("How \(bot.name) uses Mac apps")
        .accessibilityValue(access == .act ? "Acts by itself" : "Asks before it acts")
    }

    private var appList: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                AppSectionLabel("Apps it may use")
                Spacer()
                Button("Add app…") {
                    guard let app = MacAppPanel.choose(), !apps.contains(where: { $0.id == app.id }) else { return }
                    change { $0.macApps = apps + [app] }
                }
                .controlSize(.small)
                .accessibilityIdentifier("add-mac-app")
            }
            if apps.isEmpty {
                Text(access == .act ? "Add an app to begin." : "None yet. Add one, or let \(bot.name) ask when it needs one.")
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.inkMuted)
            } else {
                VStack(spacing: 0) {
                    ForEach(apps) { app in
                        row(app)
                        if app.id != apps.last?.id { Divider() }
                    }
                }
                .appCard(padding: nil)
            }
        }
    }

    private func row(_ app: BotMacApp) -> some View {
        HStack(spacing: 10) {
            MacAppIcon(appID: app.id)
            Text(app.name)
                .font(.system(size: 13))
                .foregroundStyle(AppStyle.ink)
                .lineLimit(1)
            Spacer(minLength: 0)
            Button { change { $0.macApps = apps.filter { $0.id != app.id } } } label: { Image(systemName: "xmark") }
                .buttonStyle(AppIconButtonStyle())
                .accessibilityLabel("Remove \(app.name)")
                .help("Remove \(app.name)")
        }
        .padding(.leading, 12)
        .padding(.trailing, 6)
        .frame(height: 42)
    }
}

/// Explains the one permission this needs, and notices when the person has given it.
private struct MacPermissionCard: View {
    @State private var isGranted = true
    let permission: any MacPermission

    var body: some View {
        // The task needs a view to belong to, also once there is nothing to show.
        VStack(spacing: 0) {
            if !isGranted {
                VStack(alignment: .leading, spacing: 10) {
                    Text("One switch in System Settings")
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(AppStyle.ink)
                    Text("Bots read windows and press buttons through Accessibility, the part of macOS that also serves screen readers. Only you can allow it: turn on MachBoost in the list. If it is not there, press + and choose it from Applications.")
                        .font(.system(size: 12))
                        .foregroundStyle(AppStyle.inkMuted)
                        .fixedSize(horizontal: false, vertical: true)
                    Button("Open Accessibility settings", action: permission.openSettings)
                        .buttonStyle(.appPrimary)
                        .accessibilityIdentifier("open-accessibility")
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .appCard(padding: 14)
            }
        }
        .task {
            while !Task.isCancelled {
                if isGranted != permission.isGranted { isGranted = permission.isGranted }
                try? await Task.sleep(for: .seconds(1))
            }
        }
    }
}

private struct MacAppIcon: View {
    let appID: String

    var body: some View {
        Group {
            if let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: appID) {
                Image(nsImage: NSWorkspace.shared.icon(forFile: url.path)).resizable()
            } else {
                Image(systemName: "app.dashed").foregroundStyle(AppStyle.inkFaint)
            }
        }
        .frame(width: 24, height: 24)
        .accessibilityHidden(true)
    }
}

/// Lets a person pick an app, and explains why some are not offered.
@MainActor
enum MacAppPanel {
    static func choose() -> BotMacApp? {
        let panel = NSOpenPanel()
        panel.directoryURL = URL(filePath: "/Applications")
        panel.allowedContentTypes = [.application]
        panel.prompt = "Allow"
        panel.message = "Choose an app this bot may use."
        guard panel.runModal() == .OK, let url = panel.url else { return nil }
        if let app = MacAppCatalog.app(at: url) { return app }
        let alert = NSAlert()
        alert.messageText = "No bot may use that app."
        alert.informativeText = "Apps that hold passwords, change settings, or run commands stay yours alone."
        alert.runModal()
        return nil
    }
}

/// Mac apps in the bot editor.
struct BotMacRow: View {
    @Binding var draft: BotDraft

    var body: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text("Mac apps")
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(AppStyle.ink)
                Text(names.map { "Uses \($0) with its own cursor while you watch." }
                    ?? "Uses apps you choose with its own cursor, while you watch. Choose them in its Mac tab.")
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.inkMuted)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer()
            Picker("Mac apps", selection: Binding(get: { draft.mac ?? .off }, set: { draft.mac = $0 })) {
                Text("Off").tag(BotMacAccess.off)
                Text("Ask before it acts").tag(BotMacAccess.ask)
                // Riskier, so it is turned on only in the Mac tab, which explains it.
                if draft.mac == .act { Text("Act by itself").tag(BotMacAccess.act) }
            }
            .labelsHidden()
            .frame(width: 180)
            .accessibilityIdentifier("bot-mac")
        }
        .padding(14)
    }

    private var names: String? {
        guard let apps = draft.macApps, !apps.isEmpty else { return nil }
        return apps.map(\.name).formatted(.list(type: .and))
    }
}

/// What a bot wants to do in a Mac app, in words for its owner.
///
/// Everything an approval covers is in `details`, in full and with invisible characters
/// spelled out.
struct BotMacRequest: BotActionRequest, Equatable {
    static let serverID = "mac"

    let action: String
    let details: [BotBrowserRequest.Detail]
    let warning: String?

    static func isBuiltIn(_ call: BotApproval.Call) -> Bool { call.serverID == serverID }

    /// Nil when the call is for anything else, or holds something this cannot show.
    init?(_ call: BotApproval.Call) {
        guard Self.isBuiltIn(call), case var .object(values) = call.arguments else { return nil }
        func take(_ key: String) -> String? {
            guard case let .string(text) = values.removeValue(forKey: key) else { return nil }
            return BotFormat.visible(text)
        }
        guard let app = take("app") else { return nil }
        var rows = [("App", app)]
        if let window = take("window"), !window.isEmpty { rows.append(("Window", window)) }
        var warning: String?
        switch call.tool {
        case "mac_open":
            guard let id = take("adds") else { return nil }
            action = "use \(app)"
            rows.append(("App ID", id))
            var actsAlone = false
            if case let .boolean(value) = values["acts"] {
                values["acts"] = nil
                actsAlone = value
            }
            warning = actsAlone
                ? "This bot acts by itself. If you approve, it may press buttons and type in \(app) without asking, except for things like sending, buying, or deleting."
                : "If you approve, \(app) is added to the apps this bot may look at. It still asks before it acts there."
        case "mac_press":
            guard let control = take("control") else { return nil }
            action = "press something in \(app)"
            rows.append(("Press", control))
        case "mac_type":
            guard let control = take("control"), let text = take("text"),
                  case let .boolean(replaces) = values.removeValue(forKey: "replaces")
            else { return nil }
            action = "type in \(app)"
            rows += [("Field", control), (replaces ? "Replace with" : "Add at the end", text)]
        case "mac_menu":
            guard let menu = take("menu") else { return nil }
            action = "choose from a menu in \(app)"
            rows.append(("Menu", menu))
        case "mac_keys":
            guard let keys = take("keys") else { return nil }
            action = "press keys in \(app)"
            rows.append(("Keys", Self.shortcut(keys.split(separator: "+").map(String.init))))
        default:
            return nil
        }
        // Anything left over would be approved without being shown.
        guard values.isEmpty else { return nil }
        details = rows.enumerated().map { .init(id: $0.offset, label: $0.element.0, text: $0.element.1) }
        self.warning = warning
    }

    /// Such as "Shift-Command-S".
    static func shortcut(_ keys: [String]) -> String {
        let names = ["pageup": "Page Up", "pagedown": "Page Down"]
        return keys.map { names[$0] ?? $0.capitalized }.joined(separator: "-")
    }
}
