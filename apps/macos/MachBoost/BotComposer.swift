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
        // Without room for words, the symbols still show what is on.
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 6) { items(showsText: true) }
            HStack(spacing: 2) { items(showsText: false) }
            AppFlowLayout(spacing: 2, rowSpacing: 4) { items(showsText: false) }
        }
        .layoutPriority(1)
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

    @ViewBuilder
    private func items(showsText: Bool) -> some View {
        opener { ComposerPill(symbol: "switch.2") }
            .popover(isPresented: $isOpen, arrowEdge: .top) { panel }
            .accessibilityLabel("What this bot can use")
            .accessibilityValue(summary)
            .accessibilityIdentifier("bot-access")
            .help("Choose what this bot can use")
        ForEach(chips, id: \.text) { chip in
            opener { ComposerPill(text: showsText ? chip.text : "", symbol: chip.symbol) }
                .accessibilityHidden(true)
                .help(chip.help)
        }
        if isRisky {
            opener { ComposerPill(symbol: "exclamationmark.shield", isWarning: true) }
                .accessibilityHidden(true)
                .help("This access has a risk when combined. See About for what could happen.")
        }
    }

    private var summary: String {
        BotFormat.access(
            fileRoot: fileRoot, web: web, tools: tools, teammates: teammates, browser: browser ?? .off,
            mac: mac ?? .off, images: images == true, files: files ?? .read, filesAsk: filesAsk
        )
    }

    private var chips: [(text: String, symbol: String, help: String)] {
        var chips: [(String, String, String)] = []
        if let fileRoot {
            let symbol = switch files ?? .read {
            case .read: "folder"
            case .edit: "square.and.pencil"
            case .run: "terminal"
            }
            let help = BotFormat.files(files ?? .read, asks: filesAsk) + " " + fileRoot
            chips.append((URL(fileURLWithPath: fileRoot).lastPathComponent, symbol, help))
        }
        if let browser, browser != .off {
            chips.append(("Browser", "macwindow", browser == .act ? "Uses its browser by itself" : "Uses its browser, and asks before it acts"))
        }
        if let mac, mac != .off {
            chips.append(("Mac", "cursorarrow.rays", mac == .act ? "Uses its Mac apps by itself" : "Uses Mac apps, and asks before it acts"))
        }
        if web != .off { chips.append(("Web", "globe", BotFormat.web(web))) }
        if images == true { chips.append(("Pictures", "photo", "Can make pictures")) }
        if tools > 0 { chips.append(("\(tools)", "puzzlepiece.extension", BotFormat.count(tools, "connected tool"))) }
        if teammates > 0 { chips.append(("\(teammates) ", "person.2", BotFormat.count(teammates, "teammate"))) }
        return chips
    }

    private func opener(@ViewBuilder label: () -> some View) -> some View {
        Button { isOpen.toggle() } label: { label() }
            .buttonStyle(.plain)
            .fixedSize()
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
                    title: "Mac apps", detail: "Reads windows, presses buttons, and types in apps you choose.",
                    symbol: "cursorarrow.rays", isOn: mac != .off
                ) {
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
            HStack { more }
                .buttonStyle(AppButtonStyle(kind: .secondary))
                .controlSize(.small)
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
    let selection: String
    let select: (String) -> Void
    /// Nil on servers that decide this themselves.
    var thinking: BotThinking?
    var setThinking: (BotThinking) -> Void = { _ in }
    var openModels: (() -> Void)?

    var body: some View {
        Button { isOpen.toggle() } label: {
            ComposerPill(text: current?.displayName ?? (selection.isEmpty ? "No model" : selection), detail: thinking.flatMap { $0 == .off ? nil : $0.rawValue.capitalized } ?? "", showsArrow: true)
        }
        .buttonStyle(.plain)
        .frame(maxWidth: 260)
        .fixedSize()
        .accessibilityLabel("Model")
        .accessibilityValue(current?.displayName ?? selection)
        .accessibilityIdentifier("bot-model")
        .popover(isPresented: $isOpen, arrowEdge: .top) { list }
    }

    private var current: CatalogModel? { appState.botModels.first { $0.name == selection } }

    private var list: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("On this Mac")
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(AppStyle.inkMuted)
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
            if appState.botModels.isEmpty {
                Text("Bots need a downloaded model.")
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.inkMuted)
                    .padding(10)
            }
            ScrollView {
                VStack(spacing: 2) {
                    ForEach(appState.botModels) { model in row(model) }
                }
            }
            .frame(maxHeight: 320)
            .fixedSize(horizontal: false, vertical: true)
            if let thinking, current?.supportsReasoning == true {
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
                    Text("More thinking is slower and usually more careful.")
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
        .frame(width: 290)
        .background(AppStyle.surface)
    }

    private func row(_ model: CatalogModel) -> some View {
        Button {
            select(model.name)
            isOpen = false
        } label: {
            HStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(model.displayName)
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(AppStyle.ink)
                        .lineLimit(1)
                    Text(detail(model))
                        .font(.system(size: 11))
                        .foregroundStyle(AppStyle.inkMuted)
                        .lineLimit(1)
                }
                Spacer(minLength: 0)
                if model.name == selection {
                    Image(systemName: "checkmark")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundStyle(AppStyle.accent)
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .contentShape(Rectangle())
        }
        .buttonStyle(AppRowButtonStyle(selected: model.name == selection))
        .accessibilityAddTraits(model.name == selection ? .isSelected : [])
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
