import MachBoostDaemonClient
import SwiftUI

/// The message box for bots. What a bot can use sits on the left, how it thinks on the right.
struct BotComposer<Leading: View, Trailing: View>: View {
    private static var corner: CGFloat { 22 }

    let placeholder: String
    @Binding var text: String
    var isFocused: FocusState<Bool>.Binding
    let canSend: Bool
    let submit: () -> Void
    @ViewBuilder let leading: Leading
    @ViewBuilder let trailing: Trailing

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            VoiceStatus()
            TextField(placeholder, text: $text, axis: .vertical)
                .focused(isFocused)
                .textFieldStyle(.plain)
                .font(.system(size: 14.5))
                .lineLimit(1 ... 10)
                .padding(.horizontal, 18)
                .padding(.top, 16)
                .padding(.bottom, 12)
                .onSubmit(submit)
                .accessibilityIdentifier("bot-composer")
            HStack(spacing: 6) {
                // Wraps in a small window, so that talking and sending stay in reach.
                AppFlowLayout(spacing: 6, rowSpacing: 6) { leading }
                    .frame(maxWidth: .infinity, alignment: .leading)
                trailing
                VoiceButton(text: $text, submit: submit)
                BotRoundButton(title: "Send message", symbol: "arrow.up", filled: true, action: submit)
                    .opacity(canSend ? 1 : 0.35)
                    .disabled(!canSend)
                    .keyboardShortcut(.return, modifiers: .command)
            }
            .padding(.horizontal, 10)
            .padding(.bottom, 10)
        }
        .background(AppStyle.surface, in: RoundedRectangle(cornerRadius: Self.corner, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: Self.corner, style: .continuous)
                .strokeBorder(isFocused.wrappedValue ? AppStyle.brand.opacity(0.4) : AppStyle.line, lineWidth: 1)
        }
        .shadow(color: .black.opacity(0.07), radius: 20, x: 0, y: 8)
        .modifier(BotColumn())
        .padding(.top, 8)
        .padding(.bottom, 16)
    }
}

struct BotRoundButton: View {
    let title: String
    let symbol: String
    let filled: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.system(size: filled ? 13 : 11, weight: .bold))
                .foregroundStyle(filled ? AppStyle.onBrand : AppStyle.ink)
                .frame(width: 32, height: 32)
                .background(filled ? AppStyle.brand : AppStyle.inset, in: Circle())
                .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(title)
        .help(title)
    }
}

/// A small control in the message box.
struct BotComposerPill: View {
    @State private var isHovered = false
    var text = ""
    let symbol: String
    var isWarning = false
    var showsArrow = false

    var body: some View {
        HStack(spacing: 5) {
            Image(systemName: symbol)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(isWarning ? AppStyle.amber : AppStyle.inkMuted)
            if !text.isEmpty { Text(text).lineLimit(1) }
            if showsArrow {
                Image(systemName: "chevron.down")
                    .font(.system(size: 7, weight: .bold))
                    .foregroundStyle(AppStyle.inkFaint)
            }
        }
        .font(.system(size: 12, weight: .medium))
        .foregroundStyle(AppStyle.ink)
        .padding(.horizontal, text.isEmpty ? 0 : 11)
        .frame(minWidth: 32, minHeight: 32)
        .background(isHovered ? AppStyle.hover : AppStyle.inset, in: Capsule())
        .contentShape(Capsule())
        .onHover { isHovered = $0 }
    }
}

/// Access that lets a bot act without asking, with what can go wrong.
enum BotAccessRisk: Equatable {
    case browser, mac, web, files(BotFileAccess)

    var title: String {
        switch self {
        case .browser: "Let it use the browser by itself?"
        case .mac: "Let it use your Mac apps by itself?"
        case .web: "Let it read any page without asking?"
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
            "A page can contain hidden instructions that get a bot to put private text in a web address, which sends it to a stranger. Keep asking if it can also see files or tools that are private."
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

    var body: some View {
        // Without room for words, the symbols still show what is on.
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 6) { items(showsText: true) }
            HStack(spacing: 2) { items(showsText: false) }
            AppFlowLayout(spacing: 2, rowSpacing: 4) { items(showsText: false) }
        }
        .layoutPriority(1)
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
        menu { BotComposerPill(symbol: "plus") }
            .accessibilityLabel("What this bot can use")
            .accessibilityValue(summary)
            .accessibilityIdentifier("bot-access")
            .help("Choose what this bot can use")
        ForEach(chips, id: \.text) { chip in
            menu { BotComposerPill(text: showsText ? chip.text : "", symbol: chip.symbol, isWarning: isRisky) }
                .accessibilityHidden(true)
                .help(isRisky ? "\(chip.help). This access has a risk." : chip.help)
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

    private func menu(@ViewBuilder label: () -> some View) -> some View {
        // The app's own switches only work in a window. In a menu they turn every choice grey.
        Menu { Group { choices }.toggleStyle(.automatic) } label: { label() }
            .menuStyle(.button)
            .buttonStyle(.plain)
            .menuIndicator(.hidden)
            .fixedSize()
    }

    @ViewBuilder
    private var choices: some View {
        Section(files == nil ? "Folder it can read" : "Folder") {
            if let fileRoot {
                Text(verbatim: fileRoot)
                Button("Change folder…", action: choose)
                Button("Remove folder") { setFileRoot(nil) }
            } else {
                Button("Choose folder…", action: choose)
            }
        }
        if fileRoot != nil, let files {
            Section("In this folder") {
                BotFileAccessPicker(access: files, asks: filesAsk, set: setFiles) {
                    asking = .files(files)
                }
            }
        }
        if let browser {
            Section("Browser") {
                Picker("Browser", selection: Binding(
                    get: { browser },
                    set: { if $0 == .act, browser != .act { asking = .browser } else { setBrowser($0) } }
                )) {
                    Text("Off").tag(BotBrowserAccess.off)
                    Text("Reads freely, asks before it acts").tag(BotBrowserAccess.ask)
                    Text("Acts by itself").tag(BotBrowserAccess.act)
                }
                .pickerStyle(.inline)
                .labelsHidden()
            }
        }
        if let mac {
            Section("Mac apps") {
                Picker("Mac apps", selection: Binding(
                    get: { mac },
                    set: { if $0 == .act, mac != .act { asking = .mac } else { setMac($0) } }
                )) {
                    Text("Off").tag(BotMacAccess.off)
                    Text("Looks freely, asks before it acts").tag(BotMacAccess.ask)
                    Text("Acts by itself").tag(BotMacAccess.act)
                }
                .pickerStyle(.inline)
                .labelsHidden()
            }
        }
        Section("Web pages") {
            Picker("Web pages", selection: Binding(
                get: { web },
                set: { if $0 == .allow, web != .allow { asking = .web } else { setWeb($0) } }
            )) {
                Text("Off").tag(BotWebAccess.off)
                Text("Ask each time").tag(BotWebAccess.ask)
                Text("Allow").tag(BotWebAccess.allow)
            }
            .pickerStyle(.inline)
            .labelsHidden()
        }
        if !connectors.isEmpty {
            Section("Connectors, asking before changes") {
                ForEach(connectors) { connector in
                    Toggle(connector.name, isOn: Binding(
                        get: { connector.access(in: grants) != .off },
                        set: { setGrants(connector.setting($0 ? connector.choices[1] : .off, in: grants)) }
                    ))
                }
            }
        }
        if let images {
            Section("Pictures") {
                // Without a model it could only be turned off again.
                if appState.canMakeImages || images {
                    Toggle("Can make pictures", isOn: Binding(get: { images }, set: setImages))
                }
                if !appState.canMakeImages { Button("Get an image model…", action: openModels) }
            }
        }
        more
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
            BotComposerPill(text: current?.displayName ?? (selection.isEmpty ? "No model" : selection), symbol: "cpu", showsArrow: true)
        }
        .buttonStyle(.plain)
        .frame(maxWidth: 200)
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
