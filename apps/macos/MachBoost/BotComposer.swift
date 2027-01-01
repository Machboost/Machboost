import MachBoostDaemonClient
import SwiftUI

/// Access that lets a bot act without asking, with what can go wrong.
enum BotAccessRisk: Equatable {
    case browser, mac, web, files(BotFileAccess)

    var title: String {
        switch self {
        case .browser: "Let it use the browser by itself?"
        case .mac: "Let it use your Mac apps by itself?"
        case .web: "Let it use the web without asking?"
        case .files: "Let it work in this folder without asking?"
        }
    }

    var explanation: String {
        switch self {
        case .browser:
            "It will press buttons and send forms without asking, on any site it is signed in to. A page can contain hidden instructions that mislead it. Passwords and card details are still left to you."
        case .mac:
            "In the apps you chose, it will press buttons and type without asking. It still asks before anything that could send, buy, or delete. A message or document can contain hidden instructions that mislead it."
        case .web:
            "It searches and opens pages without asking. A page can contain hidden instructions that get a bot to put private text in a web address, which sends it to a stranger. Keep asking if it can also see files or tools that are private."
        case let .files(access):
            "Text it reads can contain hidden instructions, and it will \(access == .run ? "change files and run commands" : "change files") in this folder without asking you. Use this for folders you have a copy of."
        }
    }
}

/// Gives a bot what it needs without leaving the conversation.
struct BotAccessMenu<More: View>: View {
    @Environment(AppState.self) private var appState
    let fileRoot: String?
    let web: BotWebAccess
    var tools = 0
    var teammates = 0
    var isRisky = false
    let setFileRoot: (String?) -> Void
    let setWeb: (BotWebAccess) -> Void
    /// Nil on servers whose bots cannot use a browser.
    var browser: BotBrowserAccess?
    var setBrowser: (BotBrowserAccess) -> Void = { _ in }
    /// Nil on servers whose bots cannot use Mac apps.
    var mac: BotMacAccess?
    var setMac: (BotMacAccess) -> Void = { _ in }
    /// Nil on servers whose bots cannot make pictures.
    var images: Bool?
    var setImages: (Bool) -> Void = { _ in }
    var openModels: () -> Void = {}
    /// Nil on servers whose bots can only read.
    var files: BotFileAccess?
    var filesAsk = true
    var setFiles: (BotFileAccess, Bool) -> Void = { _, _ in }
    var connectors: [BotConnector] = []
    var grants: [BotToolGrant] = []
    var setGrants: ([BotToolGrant]) -> Void = { _ in }
    @ViewBuilder let more: More
    /// A riskier choice that waits until its risk has been read.
    @State private var asking: BotAccessRisk?
    @State private var isOpen = false

    var body: some View {
        Button { isOpen.toggle() } label: {
            ComposerPill(text: "Tools", symbol: "switch.2")
        }
        .buttonStyle(.plain)
        .fixedSize()
        .popover(isPresented: $isOpen, arrowEdge: .top) { panel }
        .accessibilityLabel("What this bot can use")
        .accessibilityValue(summary)
        .accessibilityIdentifier("bot-access")
        .help(summary)
#if DEBUG
        .onAppear { isOpen = ProcessInfo.processInfo.environment["MACHBOOST_UI_TEST_TOOLS"] == "1" }
#endif
        .confirmationDialog(
            asking?.title ?? "", isPresented: Binding(get: { asking != nil }, set: { if !$0 { asking = nil } }),
            presenting: asking
        ) { risk in
            Button("Allow") { allow(risk) }
        } message: { risk in
            Text(risk.explanation)
        }
    }

    private var needsMacPermission: Bool {
        mac.map { $0 != .off } == true && !appState.bots.mac.permission.isGranted
    }

    private var summary: String {
        BotFormat.access(
            fileRoot: fileRoot, web: web, tools: tools, teammates: teammates, browser: browser ?? .off,
            mac: mac ?? .off, images: images == true, files: files ?? .read, filesAsk: filesAsk
        )
    }

    /// The risk is read over the window, so the panel makes room for it.
    private func ask(_ risk: BotAccessRisk) {
        isOpen = false
        asking = risk
    }

    private var panel: some View {
        ToolsPanel(title: "What this bot can use") {
            folderRow
            webRow
            if let browser {
                ToolRow(
                    title: "Browser", detail: "Opens sites beside you, clicks, and fills in forms.",
                    symbol: "macwindow", isOn: browser != .off
                ) {
                    ToolChoice(
                        label: "Browser", selection: browser,
                        options: [(.off, "Off"), (.ask, "Asks before it acts"), (.act, "Acts by itself")]
                    ) { $0 == .act && browser != .act ? ask(.browser) : setBrowser($0) }
                }
            }
            if let mac {
                ToolRow(
                    title: "Mac apps",
                    detail: needsMacPermission
                        ? "Can open apps. To read and use them, MachBoost needs Accessibility in System Settings."
                        : "Reads windows, presses buttons, and types in apps you choose.",
                    symbol: "cursorarrow.rays", isOn: mac != .off
                ) {
                    if needsMacPermission {
                        Button("Allow…") {
                            isOpen = false
                            appState.bots.mac.permission.openSettings()
                        }
                        .controlSize(.small)
                    }
                    ToolChoice(
                        label: "Mac apps", selection: mac,
                        options: [(.off, "Off"), (.ask, "Asks before it acts"), (.act, "Acts by itself")]
                    ) { $0 == .act && mac != .act ? ask(.mac) : setMac($0) }
                }
            }
            if let images {
                ToolRow(
                    title: "Pictures",
                    detail: appState.canMakeImages ? "Makes pictures on this Mac." : "Needs an image model.",
                    symbol: "photo", isOn: images
                ) {
                    // Without a model it could only be turned off again.
                    if appState.canMakeImages || images {
                        ToolSwitch(title: "Pictures", isOn: Binding(get: { images }, set: setImages))
                    } else {
                        Button("Get one…", action: leave(openModels)).controlSize(.small)
                    }
                }
            }
            ForEach(connectors) { connector in
                let access = connector.access(in: grants)
                ToolRow(
                    title: connector.name, detail: BotFormat.count(connector.tools.count, "tool") + " from a connector.",
                    symbol: "puzzlepiece.extension", isOn: access != .off
                ) {
                    ToolChoice(
                        label: connector.name, selection: access,
                        options: (connector.choices + (access == .custom ? [.custom] : [])).map { ($0, $0.shortTitle) }
                    ) { setGrants(connector.setting($0, in: grants)) }
                }
            }
            ToolRow(
                title: "Pages and dashboards", detail: "Shows results as charts, tables, or small tools.",
                symbol: "chart.bar", isOn: true
            ) { Text("Always on").font(.system(size: 12)).foregroundStyle(AppStyle.inkFaint) }
            if teammates > 0 {
                ToolRow(
                    title: "Other bots", detail: "Can ask \(BotFormat.count(teammates, "teammate")) for help.",
                    symbol: "person.2", isOn: true
                ) { EmptyView() }
            }
        } footer: {
            VStack(alignment: .leading, spacing: 10) {
                if isRisky {
                    Label(
                        "It can go online and read private things. A bad page could try to trick it into leaking them. About this bot says how.",
                        systemImage: "exclamationmark.shield"
                    )
                    .foregroundStyle(AppStyle.amber)
                    .fixedSize(horizontal: false, vertical: true)
                }
                HStack { more }
                    .buttonStyle(AppButtonStyle(kind: .secondary))
                    .controlSize(.small)
            }
        }
    }

    @ViewBuilder
    private var folderRow: some View {
        ToolRow(
            title: "Folder",
            detail: fileRoot.map { ($0 as NSString).abbreviatingWithTildeInPath } ?? "Reads files in a folder you choose, and edits them if you allow it.",
            symbol: "folder", isOn: fileRoot != nil
        ) {
            if fileRoot == nil {
                Button("Choose…", action: leave(choose)).controlSize(.small)
            } else {
                BotFolderMenu(
                    files: files, asks: filesAsk, setFiles: setFiles,
                    change: leave(choose), remove: { setFileRoot(nil) }, stopAsking: { ask(.files(files ?? .read)) }
                )
            }
        }
    }

    private var webRow: some View {
        ToolRow(
            title: "Web", detail: "Searches with DuckDuckGo and reads public pages.",
            symbol: "globe", isOn: web != .off
        ) {
            ToolChoice(
                label: "Web", selection: web,
                options: [(.off, "Off"), (.ask, "Asks each time"), (.known, "Asks about unknown pages"), (.allow, "Never asks")]
            ) { $0 == .allow && web != .allow ? ask(.web) : setWeb($0) }
        }
    }

    /// Something that opens a window or another page, which the panel would lie over.
    private func leave(_ action: @escaping () -> Void) -> () -> Void {
        { isOpen = false; action() }
    }

    private func allow(_ risk: BotAccessRisk) {
        switch risk {
        case .browser: setBrowser(.act)
        case .mac: setMac(.act)
        case .web: setWeb(.allow)
        case let .files(access): setFiles(access, false)
        }
    }

    private func choose() {
        if let folder = BotFolderPanel.choose() { setFileRoot(folder) }
    }
}

/// Picks the model a bot runs on, with enough about each to choose well.
struct BotModelButton: View {
    @Environment(AppState.self) private var appState
    @State private var isOpen = false
    @State private var search = ""
    let selection: String
    let select: (String) -> Void
    /// Nil on servers that decide this themselves.
    var thinking: BotThinking?
    var setThinking: (BotThinking) -> Void = { _ in }
    var openModels: (() -> Void)?

    var body: some View {
        Button { isOpen.toggle() } label: {
            ComposerPill(text: selectedName, detail: thinking.flatMap { $0 == .off ? nil : $0.rawValue.capitalized } ?? "", showsArrow: true)
        }
        .buttonStyle(.plain)
        .frame(maxWidth: 260)
        .fixedSize()
        .accessibilityLabel("Model")
        .accessibilityValue(selectedName)
        .accessibilityIdentifier("bot-model")
        .popover(isPresented: $isOpen, arrowEdge: .top) { list }
        .onChange(of: isOpen) { if isOpen { search = "" } }
    }

    private var current: CatalogModel? { appState.botModels.first { $0.name == selection } }
    private var selectedName: String {
        current?.displayName ?? OnlineModel(selection)?.model ?? (selection.isEmpty ? "No model" : selection)
    }
    private var localModels: [CatalogModel] { appState.botModels.filter { $0.matches(search) } }
    private var onlineModels: [OnlineModel] { appState.onlineModels.filter { $0.matches(search) } }

    private var list: some View {
        VStack(alignment: .leading, spacing: 2) {
            ModelSearchField(text: $search, placeholder: "Search models", accessibilityIdentifier: "bot-model-search")
                .frame(height: 30)
                .padding(.bottom, 6)
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 2) {
                    heading("On this Mac")
                    ForEach(localModels) { model in row(model) }
                    if localModels.isEmpty {
                        note(search.isEmpty ? "No downloaded model yet." : "Nothing on this Mac matches.")
                    }
                    heading("Online")
                    ForEach(onlineModels) { model in row(model) }
                    if onlineModels.isEmpty {
                        note(appState.onlineModels.isEmpty
                            ? "Add a provider under Server, and its models appear here."
                            : "No online model matches.")
                    } else {
                        note("Everything the bot reads goes to the provider, which may charge for it.")
                    }
                }
            }
            .frame(height: 340)
            if let thinking, current?.supportsReasoning == true || OnlineModel(selection) != nil {
                Divider().padding(.vertical, 4)
                VStack(alignment: .leading, spacing: 6) {
                    Label("Thinking", systemImage: "lightbulb")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(AppStyle.ink)
                    AppSegmentedPicker(
                        "Thinking",
                        selection: Binding(get: { thinking }, set: setThinking),
                        options: BotThinking.allCases.map { .init(value: $0, title: $0.rawValue.capitalized) }
                    )
                    .controlSize(.small)
                    Text("Off answers fastest. More thinking is slower and usually more careful.")
                        .font(.system(size: 11))
                        .foregroundStyle(AppStyle.inkMuted)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 4)
            }
            if let openModels {
                Divider().padding(.vertical, 4)
                Button("Get more models") {
                    isOpen = false
                    openModels()
                }
                .buttonStyle(.appGhost)
                .controlSize(.small)
            }
        }
        .padding(8)
        .frame(width: 340)
        .background(AppStyle.surface)
    }

    private func heading(_ title: String) -> some View {
        Text(title)
            .font(.system(size: 11, weight: .medium))
            .foregroundStyle(AppStyle.inkMuted)
            .padding(.horizontal, 10)
            .padding(.top, 8)
            .padding(.bottom, 4)
            .accessibilityAddTraits(.isHeader)
    }

    private func note(_ text: String) -> some View {
        Text(text)
            .font(.system(size: 11.5))
            .foregroundStyle(AppStyle.inkMuted)
            .fixedSize(horizontal: false, vertical: true)
            .padding(.horizontal, 10)
            .padding(.vertical, 4)
    }

    private func row(_ model: CatalogModel) -> some View {
        row(model.name, title: model.displayName, detail: detail(model))
    }

    private func row(_ model: OnlineModel) -> some View {
        row(model.id, title: model.model, detail: model.hasSecret ? model.providerName : "\(model.providerName) needs an API key")
            .disabled(!model.hasSecret)
    }

    private func row(_ name: String, title: String, detail: String) -> some View {
        Button {
            select(name)
            isOpen = false
        } label: {
            HStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(AppStyle.ink)
                        .lineLimit(1)
                    Text(detail)
                        .font(.system(size: 11))
                        .foregroundStyle(AppStyle.inkMuted)
                        .lineLimit(1)
                }
                Spacer(minLength: 0)
                if name == selection {
                    Image(systemName: "checkmark")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundStyle(AppStyle.accent)
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .contentShape(Rectangle())
        }
        .buttonStyle(AppRowButtonStyle(selected: name == selection))
        .accessibilityAddTraits(name == selection ? .isSelected : [])
    }

    private func detail(_ model: CatalogModel) -> String {
        var parts: [String] = []
        if let size = model.diskSizeGB { parts.append(size.formatted(.number.precision(.fractionLength(0 ... 1))) + " GB") }
        parts.append(model.toolWarning == nil ? "Good with tools" : "Best for talking")
        if model.supportsVision { parts.append("Sees images") }
        return parts.joined(separator: " · ")
    }
}

/// Places a notice right above the message box.
struct BotComposerNotice: ViewModifier {
    func body(content: Content) -> some View {
        content
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
            .background(AppStyle.inset, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            .modifier(BotColumn())
    }
}

/// The folder of a bot, and what it may do in it, at the end of a row.
struct BotFolderMenu: View {
    /// Nil for a server that cannot change files yet.
    let files: BotFileAccess?
    let asks: Bool
    let setFiles: (BotFileAccess, Bool) -> Void
    let change: () -> Void
    let remove: () -> Void
    let stopAsking: () -> Void

    var body: some View {
        Menu {
            Button("Change folder…", action: change)
            Button("Remove folder", action: remove)
            if let files {
                Divider()
                BotFileAccessPicker(access: files, asks: asks, set: setFiles, stopAsking: stopAsking)
                    .toggleStyle(.automatic)
            }
        } label: {
            ComposerPill(text: BotFormat.folderAccess(files ?? .read, asks: asks), showsArrow: true)
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .accessibilityLabel("Folder access")
    }
}
