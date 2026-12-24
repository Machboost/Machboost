import AppKit
import MachBoostDaemonClient
import SwiftData
import SwiftUI
import UniformTypeIdentifiers

struct RootView: View {
    @Environment(AppState.self) private var appState
    @Environment(\.modelContext) private var modelContext
    @Query(sort: \Conversation.updatedAt, order: .reverse)
    private var conversations: [Conversation]

    @ObservedObject var updates: UpdateController
    @State private var selection: SidebarDestination?
    @State private var search = ""
    @State private var renaming: Conversation?
    @State private var renameValue = ""
    @State private var mode = SidebarMode.chats
    /// Where each list was left, so that switching between them loses nothing.
    @State private var lastDestination: [SidebarMode: SidebarDestination] = [:]
    @AppStorage("machboost.sidebar.workspaceCollapsed") private var isWorkspaceCollapsed = true
    @State private var editingBot: BotEditing?
    @State private var deletingBot: BotSummary?

    private static let shortSidebarHeight: CGFloat = 620

    var body: some View {
        NavigationSplitView {
            sidebar
                .appControlStyles()
                .navigationSplitViewColumnWidth(min: 220, ideal: 260, max: 320)
        } detail: {
            detail
                .frame(minWidth: 0, maxWidth: .infinity, maxHeight: .infinity)
                .background(AppStyle.canvas.ignoresSafeArea())
                .appControlStyles()
                .toolbarBackground(.hidden, for: .windowToolbar)
                .modifier(HiddenWindowTitle())
        }
        .tint(AppStyle.accent)
        .frame(minWidth: 760, minHeight: 560)
        .onAppear {
            DispatchQueue.main.async {
                constrainWindowToVisibleScreen()
            }
        }
        .task {
            if conversations.isEmpty {
                newConversation()
            } else if selection == nil, let first = conversations.first {
                selection = .conversation(first.id)
            }
#if DEBUG
            seedUITestChats()
            if let destination = uiTestDestination {
                selection = destination
            }
#endif
        }
        .onChange(of: appState.requestedBotID, initial: true) { openRequestedBot() }
        .onChange(of: selection, initial: true) {
            guard let mode = SidebarMode(selection) else { return }
            lastDestination[mode] = selection
            if self.mode != mode {
                self.mode = mode
                search = ""
            }
        }
        .modifier(BotSheets(
            editing: $editingBot,
            deleting: $deletingBot,
            created: { selection = .bot($0) },
            deleted: { if selection == .bot($0) { selection = .bots } }
        ))
#if DEBUG
        .onChange(of: appState.bots.overview?.bots.first?.id, initial: true) { openUITestSheet() }
#endif
        .sheet(isPresented: onboardingBinding) {
            ModelOnboardingView()
        }
        .alert("Rename conversation", isPresented: renameBinding) {
            TextField("Name", text: $renameValue)
            Button("Rename") { finishRename() }
            Button("Cancel", role: .cancel) { renaming = nil }
        }
        .alert("MachBoost", isPresented: errorBinding) {
            Button("OK") { appState.presentedError = nil }
        } message: {
            Text(appState.presentedError ?? "Unknown error")
        }
    }

    private func constrainWindowToVisibleScreen() {
        guard
            let window = NSApplication.shared.keyWindow
                ?? NSApplication.shared.windows.first(where: { $0.isVisible }),
            !window.styleMask.contains(.fullScreen),
            let screen = window.screen ?? NSScreen.main
        else {
            return
        }
        let visible = screen.visibleFrame
        var frame = window.frame
        frame.size.width = min(frame.width, visible.width)
        frame.size.height = min(frame.height, visible.height)
        frame.origin.x = min(max(frame.minX, visible.minX), visible.maxX - frame.width)
        frame.origin.y = min(max(frame.minY, visible.minY), visible.maxY - frame.height)
        guard frame != window.frame else { return }
        window.setFrame(frame, display: true)
    }

    private var sidebar: some View {
        GeometryReader { geometry in
            sidebarContent(isShort: geometry.size.height < Self.shortSidebarHeight)
        }
        .background(AppStyle.sidebar.ignoresSafeArea())
    }

    private func sidebarContent(isShort: Bool) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 8) {
                Image(nsImage: NSImage(named: NSImage.applicationIconName) ?? NSImage())
                    .resizable()
                    .scaledToFit()
                    .frame(width: 24, height: 24)
                    .accessibilityHidden(true)
                Text("MachBoost")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(AppStyle.ink)
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 6)
            .padding(.bottom, 14)

            modePicker
            searchField

            ScrollView {
                VStack(alignment: .leading, spacing: 2) {
                    if search.isEmpty {
                        if mode == .bots, appState.bots.supportsMainBot { mainBotRow }
                        startButton
                    }
                    switch mode {
                    case .chats: chatList
                    case .bots: botList
                    }
                }
                .padding(.bottom, 8)
            }
            .scrollIndicators(.never)

            Group {
                if isShort || isWorkspaceCollapsed { compactWorkspace(canExpand: !isShort) } else { workspace }
            }
            .padding(.top, 4)
            .padding(.bottom, 8)

            Button {
                selection = .connections
            } label: {
                HStack(spacing: 10) {
                    Circle()
                        .fill(appState.serverIsRunning ? AppStyle.green : AppStyle.amber)
                        .frame(width: 8, height: 8)
                        .shadow(color: (appState.serverIsRunning ? AppStyle.green : AppStyle.amber).opacity(0.5), radius: 3)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(appState.inferenceStatusLabel)
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(AppStyle.ink)
                            .lineLimit(1)
                        Text(loadedModelsSummary)
                            .font(.system(size: 11))
                            .foregroundStyle(AppStyle.inkMuted)
                    }
                    Spacer(minLength: 4)
                    Image(systemName: "chevron.right")
                        .font(.system(size: 9, weight: .semibold))
                        .foregroundStyle(AppStyle.inkFaint)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 9)
                .background(AppStyle.inset, in: RoundedRectangle(cornerRadius: 13, style: .continuous))
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("Open connections")
        }
        .padding(.horizontal, 12)
        .padding(.bottom, 12)
        .padding(.top, 2)
    }

    private var modePicker: some View {
        AppSegmentedPicker(
            "Chats or bots",
            selection: Binding(get: { mode }, set: { show($0) }),
            options: [
                .init(value: .chats, title: "Chats", symbol: "bubble.left"),
                .init(value: .bots, title: "Bots", symbol: "sparkles", badge: botBadge),
            ]
        )
        .padding(.bottom, 10)
    }

    private var searchField: some View {
        HStack(spacing: 7) {
            Image(systemName: "magnifyingglass")
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(AppStyle.inkFaint)
            TextField(mode == .chats ? "Search chats" : "Search bots", text: $search)
                .textFieldStyle(.plain)
                .font(.system(size: 12.5))
            if !search.isEmpty {
                Button { search = "" } label: {
                    Image(systemName: "xmark.circle.fill").foregroundStyle(AppStyle.inkFaint)
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Clear search")
            }
        }
        .padding(.horizontal, 8)
        .frame(height: 28)
        .padding(.bottom, 4)
    }

    /// Leads the list, where the thing it makes will appear.
    private var startButton: some View {
        Button {
            if mode == .chats { newConversation() } else { newBot() }
        } label: {
            HStack(spacing: 10) {
                Image(systemName: "plus")
                    .font(.system(size: 12, weight: .bold))
                    .foregroundStyle(AppStyle.onBrand)
                    .frame(width: mode == .bots ? 34 : 24, height: mode == .bots ? 34 : 24)
                    .background(AppStyle.brand, in: Circle())
                Text(mode == .chats ? "New chat" : "New bot")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(AppStyle.ink)
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 8)
            .padding(.vertical, mode == .bots ? 7 : 6)
            .contentShape(Rectangle())
        }
        .buttonStyle(AppRowButtonStyle(selected: selection == .newBot && mode == .bots))
        .keyboardShortcut("n", modifiers: .command)
        .disabled(mode == .bots && appState.bots.overview == nil)
        .accessibilityLabel(mode == .chats ? "New chat" : "New bot")
        .accessibilityIdentifier(mode == .chats ? "new-chat" : "start-bot")
    }

    private static let workspacePages: [(title: String, symbol: String, destination: SidebarDestination)] = [
        ("Apps", "square.grid.2x2", .apps),
        ("Connections", "point.3.connected.trianglepath.dotted", .connections),
        ("Extensions", "puzzlepiece.extension", .extensions),
        ("Models", "shippingbox", .models),
        ("Server", "server.rack", .server),
        ("Settings", "gearshape", .settings),
    ]

    private var workspace: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                sidebarSectionTitle("Workspace")
                Spacer()
                workspaceToggle(symbol: "chevron.down", title: "Shrink Workspace to icons")
                    .padding(.top, 10)
            }
            ForEach(Self.workspacePages, id: \.title) { page in
                navigationRow(
                    page.title,
                    symbol: page.symbol,
                    destination: page.destination
                )
            }
        }
    }

    private func workspaceToggle(symbol: String, title: String) -> some View {
        Button {
            withAnimation(.snappy(duration: 0.2)) { isWorkspaceCollapsed.toggle() }
        } label: {
            Image(systemName: symbol)
                .font(.system(size: 9, weight: .semibold))
                .foregroundStyle(AppStyle.inkMuted)
                .frame(width: 22, height: 22)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(title)
        .accessibilityIdentifier("toggle-workspace")
        .help(title)
    }

    /// One row of icons, which leaves more room for chats and bots.
    private func compactWorkspace(canExpand: Bool) -> some View {
        HStack(spacing: 0) {
            ForEach(Self.workspacePages, id: \.title) { page in
                Button { selection = page.destination } label: {
                    Image(systemName: page.symbol)
                }
                .buttonStyle(AppIconButtonStyle(selected: selection == page.destination))
                .accessibilityLabel(page.title)
                .help(page.title)
                .frame(maxWidth: .infinity)
            }
            if canExpand { workspaceToggle(symbol: "chevron.up", title: "Show Workspace names") }
        }
        .padding(.top, 6)
    }

    @ViewBuilder
    private var chatList: some View {
        if filteredConversations.isEmpty {
            sidebarNote(search.isEmpty ? "No chats yet" : "No matching chats")
        }
        ForEach(ChatGroup.groups(filteredConversations)) { group in
            sidebarSectionTitle(group.title)
            ForEach(group.conversations) { conversation in
                SidebarRow(
                    title: conversation.title,
                    symbol: "bubble.left",
                    trailing: RelativeAge.text(conversation.updatedAt),
                    selected: selection == .conversation(conversation.id),
                    showsTile: false,
                    titleIdentifier: "sidebar-chat-\(conversation.title)"
                ) {
                    selection = .conversation(conversation.id)
                }
                .contextMenu {
                    Button("Rename") { beginRename(conversation) }
                    Button("Export") { export(conversation) }
                    Divider()
                    Button("Delete", role: .destructive) {
                        delete(conversation)
                    }
                }
            }
        }
    }

    @ViewBuilder
    private var botList: some View {
        let bots = appState.bots
        if bots.isUnavailable {
            sidebarNote("Quit and reopen MachBoost to update its local server.")
        } else if bots.overview == nil {
            sidebarNote(appState.serverIsRunning ? "Loading your bots…" : "Start the local server to use bots.")
        } else {
            HStack {
                sidebarSectionTitle("Your bots")
                Spacer()
                Button("Manage") { selection = .bots }
                    .buttonStyle(.plain)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(selection == .bots ? AppStyle.ink : AppStyle.inkMuted)
                    .padding(.top, 10)
                    .padding(.trailing, 8)
                    .accessibilityIdentifier("manage-bots")
                    .help("See every bot, pause them all, or start from an example")
            }
            ForEach(filteredBots) { bot in
                BotSidebarRow(
                    bot: bot,
                    latestReply: bots.latestReply(botID: bot.id),
                    isUnread: bots.isUnread(botID: bot.id),
                    isPaused: bots.overview?.paused == true,
                    isSelected: selection == .bot(bot.id)
                ) {
                    selection = .bot(bot.id)
                }
                .contextMenu {
                    Button("Edit…") { editingBot = BotEditing(draft: bot.draft) }
                    Divider()
                    Button("Delete…", role: .destructive) { deletingBot = bot }
                }
            }
            if filteredBots.isEmpty { sidebarNote(search.isEmpty ? "No bots yet" : "No matching bots") }
        }
    }

    private func sidebarNote(_ text: String) -> some View {
        Text(text)
            .font(.system(size: 12))
            .foregroundStyle(AppStyle.inkMuted)
            .fixedSize(horizontal: false, vertical: true)
            .padding(.horizontal, 8)
            .padding(.vertical, 10)
    }

    private var sidebarBots: [BotSummary] { appState.bots.byActivity }

    private var filteredBots: [BotSummary] {
        let query = search.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return sidebarBots }
        return sidebarBots.filter { $0.name.localizedCaseInsensitiveContains(query) }
    }

    /// Why the Bots tab is marked while chats are on screen.
    private var botBadge: String? {
        guard mode == .chats else { return nil }
        let bots = appState.bots
        if !bots.approvals.isEmpty { return "Needs your approval" }
        return (bots.overview?.bots ?? []).contains { bots.isUnread(botID: $0.id) } ? "New reply" : nil
    }

    private var loadedModelsSummary: String {
        let count = appState.activeLoadedModels.count
        return count == 1 ? "1 model loaded" : "\(count) models loaded"
    }

    private func sidebarSectionTitle(_ title: String) -> some View {
        Text(title)
            .font(.system(size: 11, weight: .semibold))
            .foregroundStyle(AppStyle.inkFaint)
            .padding(.horizontal, 8)
            .padding(.top, 14)
            .padding(.bottom, 4)
    }

    private func navigationRow(
        _ title: String,
        symbol: String,
        trailing: String? = nil,
        destination: SidebarDestination
    ) -> some View {
        SidebarRow(
            title: title,
            symbol: symbol,
            trailing: trailing,
            selected: selection == destination
        ) {
            selection = destination
        }
    }

    @ViewBuilder
    private var detail: some View {
        switch selection {
        case let .conversation(id):
            if let conversation = conversations.first(where: { $0.id == id }) {
                ChatView(conversation: conversation)
            } else {
                emptyDetail
            }
        case .apps:
            AppsView()
        case .bots:
            BotsView(
                open: { selection = .bot($0) },
                create: newBot,
                edit: { editingBot = $0 },
                delete: { deletingBot = $0 }
            )
        case let .bot(id):
            if let bot = appState.bots.bot(id: id) {
                BotConversationView(
                    bot: bot,
                    showAll: { selection = .bots },
                    edit: { editingBot = BotEditing(draft: bot.draft) },
                    delete: { deletingBot = bot },
                    openModels: { selection = .models },
                    openBot: { selection = .bot($0) }
                )
                .id(id)
            } else {
                missingBot
            }
        case .newBot:
            BotStartView(opened: { selection = .bot($0) }, openModels: { selection = .models })
        case .connections:
            ConnectionsView()
        case .extensions:
            ExtensionsView()
        case .models:
            ModelsView()
        case .server:
            ServerView()
        case .settings:
            SettingsView(updates: updates)
        case nil:
            emptyDetail
        }
    }

    private func openRequestedBot() {
        guard let id = appState.requestedBotID else { return }
        appState.requestedBotID = nil
        selection = .bot(id)
    }

    private var emptyDetail: some View {
        ContentUnavailableView(
            "Select a chat",
            systemImage: "bubble.left.and.bubble.right"
        )
    }

    @ViewBuilder
    private var missingBot: some View {
        if appState.bots.overview == nil, appState.serverIsRunning {
            ProgressView().controlSize(.small)
        } else {
            ContentUnavailableView {
                Label(
                    appState.serverIsRunning ? "This bot was deleted" : "The local server is not running",
                    systemImage: "sparkles"
                )
            } actions: {
                Button("See all bots") { selection = .bots }
            }
        }
    }

    private var filteredConversations: [Conversation] {
        let query = search.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return conversations }
        return conversations.filter { conversation in
            conversation.title.localizedCaseInsensitiveContains(query)
                || conversation.messages.contains {
                    $0.content.localizedCaseInsensitiveContains(query)
                }
        }
    }

    private var onboardingBinding: Binding<Bool> {
        Binding(
            get: { appState.showOnboarding },
            set: { appState.showOnboarding = $0 }
        )
    }

    private var errorBinding: Binding<Bool> {
        Binding(
            get: { appState.presentedError != nil },
            set: { if !$0 { appState.presentedError = nil } }
        )
    }

    private var renameBinding: Binding<Bool> {
        Binding(
            get: { renaming != nil },
            set: { if !$0 { renaming = nil } }
        )
    }

    /// Open what was last used in a list, or a sensible start if nothing was.
    private func show(_ mode: SidebarMode) {
        self.mode = mode
        search = ""
        if let last = lastDestination[mode], exists(last) {
            selection = last
            return
        }
        switch mode {
        case .chats:
            if let first = conversations.first { selection = .conversation(first.id) } else { newConversation() }
        case .bots:
            if appState.bots.supportsMainBot {
                openMainBot()
            } else if let bot = sidebarBots.first {
                selection = .bot(bot.id)
            } else {
                newBot()
            }
        }
    }

    private func exists(_ destination: SidebarDestination) -> Bool {
        switch destination {
        case let .conversation(id): conversations.contains { $0.id == id }
        case let .bot(id): appState.bots.bot(id: id) != nil
        // A bot that has been made since replaces the start page.
        case .newBot: sidebarBots.isEmpty
        default: true
        }
    }

    /// Leads the bots: the one to ask when it is not clear which bot to ask.
    @ViewBuilder
    private var mainBotRow: some View {
        if let bot = appState.bots.mainBot {
            BotSidebarRow(
                bot: bot,
                latestReply: appState.bots.latestReply(botID: bot.id),
                isUnread: appState.bots.isUnread(botID: bot.id),
                isPaused: appState.bots.overview?.paused == true,
                isSelected: selection == .bot(bot.id)
            ) {
                selection = .bot(bot.id)
            }
            .contextMenu { Button("Edit…") { editingBot = BotEditing(draft: bot.draft) } }
        } else {
            Button(action: openMainBot) {
                HStack(spacing: 10) {
                    BotFace(name: "MachBoost", size: 34, isMain: true)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("MachBoost")
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(AppStyle.ink)
                        Text("Ask me anything")
                            .font(.system(size: 11))
                            .foregroundStyle(AppStyle.inkMuted)
                    }
                    Spacer(minLength: 0)
                }
                .padding(8)
                .contentShape(Rectangle())
            }
            .buttonStyle(AppRowButtonStyle())
            .accessibilityLabel("MachBoost, your main bot")
            .accessibilityIdentifier("main-bot")
        }
    }

    /// Opens the main bot, making it the first time. Without a model there is nothing to
    /// run it on, so the start page explains how to get one.
    private func openMainBot() {
        if let bot = appState.bots.mainBot {
            selection = .bot(bot.id)
            return
        }
        guard let model = appState.defaultBotModel, let crew = appState.api as? any MachBoostBotCrewAPI else {
            newBot()
            return
        }
        Task {
            var id: String?
            let isMade = await appState.performBotAction { api in
                id = try await crew.mainBot(model: model)
                // It browses like any new bot: freely to read, and only after asking to act.
                guard appState.botModels.first(where: { $0.name == model })?.toolWarning == nil,
                      var draft = try await api.bots().bots.first(where: { $0.id == id })?.draft,
                      draft.browser == .off
                else { return }
                draft.browser = .ask
                try await api.saveBot(draft)
            }
            if isMade, let id, mode == .bots { selection = .bot(id) }
        }
    }

    private func newBot() {
        // Older servers have no conversations, so their bots still start from the form.
        if appState.bots.isUnavailable || appState.bots.overview == nil {
            selection = .bots
        } else if appState.bots.hasConversations {
            selection = .newBot
        } else {
            editingBot = BotEditing(draft: BotDraft())
        }
    }

    private func newConversation() {
        // An empty chat is already a new chat; another would only clutter the list.
        if let unused = conversations.first(where: { $0.messages.isEmpty && $0.attachments.isEmpty }) {
            selection = .conversation(unused.id)
            return
        }
        let defaultModel = uiTestModel
            ?? appState.activeCatalog.first(where: { $0.cached && $0.recommended })?.name
            ?? appState.activeCatalog.first(where: { $0.cached && !$0.makesImages })?.name
            ?? "llama3.2:3b"
        let conversation = Conversation(model: defaultModel)
        modelContext.insert(conversation)
#if DEBUG
        seedUITestAttachments(into: conversation)
#endif
        try? modelContext.save()
        selection = .conversation(conversation.id)
    }

    private var uiTestModel: String? {
#if DEBUG
        guard ProcessInfo.processInfo.environment["MACHBOOST_UI_TESTING"] == "1" else {
            return nil
        }
        return ProcessInfo.processInfo.environment["MACHBOOST_UI_TEST_MODEL"]
#else
        return nil
#endif
    }

#if DEBUG
    private var uiTestDestination: SidebarDestination? {
        guard ProcessInfo.processInfo.environment["MACHBOOST_UI_TESTING"] == "1" else {
            return nil
        }
        switch ProcessInfo.processInfo.environment["MACHBOOST_UI_TEST_DESTINATION"] {
        case "apps": return .apps
        case "bots": return .bots
        case "new-bot": return .newBot
        case "bot": return .bot(UITestBotFixture.botID)
        case "connections": return .connections
        case "extensions": return .extensions
        case "models": return .models
        case "server": return .server
        case "settings": return .settings
        default: return nil
        }
    }

    private func openUITestSheet() {
        if UITestBotFixture.screen.hasPrefix("main-bot"), appState.bots.mainBot == nil {
            Task {
                // After the window has settled on its first chat.
                try? await Task.sleep(for: .seconds(1))
                show(.bots)
                guard UITestBotFixture.screen == "main-bot-work" else { return }
                try? await Task.sleep(for: .seconds(1))
                try? await appState.bots.send("Make me a research bot", to: "bot_main", using: appState.api)
            }
            return
        }
        switch UITestBotFixture.screen {
        case "editor", "editor-middle", "editor-end":
            editingBot = appState.bots.bot(id: UITestBotFixture.botID).map { BotEditing(draft: $0.draft) }
        case "example": editingBot = BotEditing(draft: BotExample.all()[0].draft, needsFolder: true)
        default: break
        }
    }

    private static let uiTestReply = """
    The redirect fails because the session cookie is set **after** the response is sent. Two things to change:

    1. Set the cookie before calling `redirect()`.
    2. Keep `next` in the query, so people land where they started.

    ```python
    response = redirect(next_url or "/")
    response.set_cookie("session", token, httponly=True, samesite="Lax")
    return response
    ```

    That also fixes the loop you saw in Safari.
    """

    /// A long history, to check how the sidebar holds up.
    private func seedUITestChats() {
        let environment = ProcessInfo.processInfo.environment
        guard environment["MACHBOOST_UI_TESTING"] == "1",
              let count = Int(environment["MACHBOOST_UI_TEST_CHATS"] ?? "") else { return }
        let topics = ["Fix the login redirect", "Dinner ideas", "Why does my regex miss new lines in long files?", "Trip"]
        for index in 0 ..< count {
            let chat = Conversation(model: uiTestModel ?? "qwen2.5:3b")
            chat.title = "\(topics[index % topics.count]) \(index + 1)"
            chat.updatedAt = .now.addingTimeInterval(-Double(index * index) * 5_400)
            modelContext.insert(chat)
            chat.messages.append(ChatMessage(role: .user, content: chat.title, conversation: chat))
            if index == 0 {
                chat.messages.append(ChatMessage(role: .assistant, content: Self.uiTestReply, conversation: chat))
                chat.messages.append(ChatMessage(role: .user, content: "Can you write the test too?", conversation: chat))
                UITestImageFixture.addPicture(to: chat)
                if environment["MACHBOOST_UI_TEST_DESTINATION"] == "chat" { selection = .conversation(chat.id) }
            }
        }
    }

    private func seedUITestAttachments(into conversation: Conversation) {
        guard ProcessInfo.processInfo.environment["MACHBOOST_UI_TESTING"] == "1" else {
            return
        }
        let requested = Set(
            ProcessInfo.processInfo.environment["MACHBOOST_UI_TEST_ATTACHMENTS", default: ""]
                .split(separator: ",")
                .map(String.init)
        )
        let fixtures: [(String, AttachmentKind, String)] = [
            ("text", .text, "fixture-context.txt"),
            ("image", .image, "fixture-image.png"),
            ("document", .document, "fixture-report.pdf"),
            ("broken", .document, "fixture-locked.docx"),
        ]
        let folder = URL(fileURLWithPath: "/tmp/machboost-ui-fixture")
        for (key, kind, name) in fixtures where requested.contains(key) {
            let file = folder.appendingPathComponent(name)
            // The app reads text files itself, and leaves the others to the server.
            if kind == .text {
                try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
                try? Data("Fixture text.".utf8).write(to: file)
            }
            let attachment = ChatAttachment(
                kind: kind,
                displayName: name,
                importedPath: file.path,
                sourcePath: file.path,
                byteCount: 128,
                conversation: conversation
            )
            modelContext.insert(attachment)
            conversation.attachments.append(attachment)
        }
    }
#endif

    private func beginRename(_ conversation: Conversation) {
        renaming = conversation
        renameValue = conversation.title
    }

    private func finishRename() {
        guard let renaming else { return }
        let value = renameValue.trimmingCharacters(in: .whitespacesAndNewlines)
        if !value.isEmpty {
            renaming.title = value
            renaming.updatedAt = .now
            try? modelContext.save()
        }
        self.renaming = nil
    }

    private func delete(_ conversation: Conversation) {
        for attachment in conversation.attachments {
            AttachmentStore.remove(attachment)
        }
        try? ChatPictures.store(for: conversation.id).deleteAll()
        modelContext.delete(conversation)
        try? modelContext.save()
        if selection == .conversation(conversation.id) {
            selection = conversations.first(where: { $0.id != conversation.id }).map {
                .conversation($0.id)
            }
        }
    }

    private func export(_ conversation: Conversation) {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "md") ?? .plainText]
        panel.nameFieldStringValue = ConversationExporter.fileName(for: conversation)
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try ConversationExporter.markdown(conversation).write(
                to: url,
                atomically: true,
                encoding: .utf8
            )
        } catch {
            appState.presentedError = error.localizedDescription
        }
    }
}

/// Sidebar navigation row. A tap target rather than a Button so the title
/// stays a plain text element for accessibility and UI tests.
private struct SidebarRow: View {
    let title: String
    let symbol: String
    var trailing: String? = nil
    let selected: Bool
    var showsTile = true
    /// Names the row's title for tests, where the title alone could be found elsewhere too.
    var titleIdentifier: String? = nil
    let action: () -> Void
    @State private var isHovered = false

    var body: some View {
        HStack(spacing: 10) {
            if showsTile {
                Image(systemName: symbol)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(selected ? AppStyle.onGraphite : AppStyle.inkMuted)
                    .frame(width: 24, height: 24)
                    .background(
                        selected ? AppStyle.graphite : AppStyle.inset,
                        in: RoundedRectangle(cornerRadius: 7, style: .continuous)
                    )
                    .accessibilityHidden(true)
            } else {
                Image(systemName: symbol)
                    .font(.system(size: 11))
                    .foregroundStyle(selected ? AppStyle.ink : AppStyle.inkFaint)
                    .frame(width: 18)
                    .accessibilityHidden(true)
            }
            Text(title)
                .font(.system(size: 13, weight: selected ? .medium : .regular))
                .foregroundStyle(selected ? AppStyle.ink : AppStyle.ink.opacity(0.82))
                .lineLimit(1)
                .accessibilityIdentifier(titleIdentifier ?? title)
            Spacer(minLength: 4)
            if let trailing {
                Text(trailing)
                    .font(.system(size: 10.5).monospacedDigit())
                    .foregroundStyle(AppStyle.inkFaint)
                    .accessibilityHidden(true)
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, showsTile ? 5 : 7)
        .background(
            selected ? AppStyle.hover : isHovered ? AppStyle.hover.opacity(0.5) : Color.clear,
            in: RoundedRectangle(cornerRadius: 10, style: .continuous)
        )
        .contentShape(Rectangle())
        .onHover { isHovered = $0 }
        .onTapGesture(perform: action)
        .animation(.easeOut(duration: 0.12), value: isHovered)
        .accessibilityElement(children: .contain)
        .accessibilityAddTraits(selected ? [.isButton, .isSelected] : .isButton)
        .accessibilityAction(named: Text("Open"), action)
    }
}

/// The sidebar already names the app, so the toolbar title only adds noise.
private struct HiddenWindowTitle: ViewModifier {
    func body(content: Content) -> some View {
        if #available(macOS 15.0, *) {
            content.toolbar(removing: .title)
        } else {
            content
        }
    }
}
