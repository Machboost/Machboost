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
    @State private var deleting: Conversation?
    @State private var mode = SidebarMode.bots
    /// The app opens on the main bot, which has to wait for the server.
    @State private var isOpeningMainBot = true
    /// Where each list was left, so that switching between them loses nothing.
    @State private var lastDestination: [SidebarMode: SidebarDestination] = [:]
    @AppStorage("machboost.sidebar.workspaceCollapsed") private var isWorkspaceCollapsed = true
    @State private var editingBot: BotEditing?
    @State private var deletingBot: BotSummary?
    @State private var history = NavigationHistory<SidebarDestination>()
    @State private var showsPalette = false
    @State private var foldedGroups: Set<String> = []
    @AppStorage("machboost.sidebar.grouping") private var grouping = ChatGrouping.date

    private var sessions: ChatSessions { appState.chatSessions }

    var body: some View {
        window
            .overlay {
                if showsPalette {
                    CommandPalette(items: paletteItems) { showsPalette = false }
                        .transition(.opacity)
                }
            }
            .animation(.easeOut(duration: 0.12), value: showsPalette)
            .focusedSceneValue(\.windowActions, windowActions)
    }

    private var windowActions: WindowActions {
        WindowActions(
            startsBot: mode == .bots,
            start: { mode == .chats ? newConversation() : newBot() },
            search: { showsPalette.toggle() },
            back: history.canGoBack ? { goBack() } : nil,
            forward: history.canGoForward ? { goForward() } : nil,
            show: { show($0) }
        )
    }

    private var window: some View {
        NavigationSplitView {
            sidebar
                .appControlStyles()
                .navigationSplitViewColumnWidth(min: 220, ideal: 256, max: 340)
        } detail: {
            detail
                .frame(minWidth: 0, maxWidth: .infinity, maxHeight: .infinity)
                .background(AppStyle.canvas.ignoresSafeArea())
                .appControlStyles()
                .toolbar { navigationTools }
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
#if DEBUG
            // Most click-through tests are about chats, and start there.
            if Self.testsStartWithChats {
                isOpeningMainBot = false
                if selection == nil { show(.chats) }
            }
#endif
            openAtStart()
#if DEBUG
            seedUITestChats()
            if let destination = uiTestDestination {
                selection = destination
            }
            showsPalette = ProcessInfo.processInfo.environment["MACHBOOST_UI_TEST_PALETTE"] == "1"
#endif
        }
        .onChange(of: appState.bots.overview == nil) { openAtStart() }
        .onChange(of: appState.bots.isUnavailable) { openAtStart() }
        .onChange(of: appState.defaultBotModel) { openAtStart() }
        .onChange(of: appState.showOnboarding) { openAtStart() }
        .onChange(of: appState.requestedBotID, initial: true) { openRequestedBot() }
        .onChange(of: selection, initial: true) {
            if let selection { history.visit(selection) }
            if case let .conversation(id) = selection { sessions.show(id) } else { sessions.show(nil) }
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
        .confirmationDialog(
            "Delete “\(deleting?.title ?? "")”?",
            isPresented: Binding(get: { deleting != nil }, set: { if !$0 { deleting = nil } }),
            presenting: deleting
        ) { conversation in
            Button("Delete", role: .destructive) { delete(conversation) }
        } message: { _ in
            Text("Its messages, files, and pictures are removed from this Mac. This cannot be undone.")
        }
        .onChange(of: sessions.working) {
            // One that was still writing goes as soon as it has stopped.
            for id in sessions.stopping.subtracting(sessions.working) {
                if let conversation = conversations.first(where: { $0.id == id }) { delete(conversation) }
            }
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

    // MARK: Top bar

    @ToolbarContentBuilder
    private var navigationTools: some ToolbarContent {
        PlainToolbarItem(placement: .navigation) {
            HStack(spacing: 2) {
                Button(action: goBack) { Image(systemName: "chevron.left") }
                    .disabled(!history.canGoBack)
                    .accessibilityLabel("Back")
                    .help("Back")
                Button(action: goForward) { Image(systemName: "chevron.right") }
                    .disabled(!history.canGoForward)
                    .accessibilityLabel("Forward")
                    .help("Forward")
            }
            .buttonStyle(AppIconButtonStyle())
        }
        if let conversation = openConversation {
            PlainToolbarItem(placement: .navigation) { titleMenu(conversation) }
        }
    }

    private func titleMenu(_ conversation: Conversation) -> some View {
        Menu { conversationActions(conversation) } label: {
            HStack(spacing: 6) {
                Text(conversation.title)
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(AppStyle.ink)
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .frame(maxWidth: 320, alignment: .leading)
                    .fixedSize()
                Image(systemName: "chevron.down")
                    .font(.system(size: 8, weight: .semibold))
                    .foregroundStyle(AppStyle.inkFaint)
            }
            .contentShape(Rectangle())
            .accessibilityElement(children: .combine)
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .accessibilityLabel("Chat: \(conversation.title)")
        .accessibilityIdentifier("chat-title")
        .help("Rename, export, or delete this chat")
    }

    @ViewBuilder
    private func conversationActions(_ conversation: Conversation) -> some View {
        Button("Rename…") { beginRename(conversation) }
        Button("Export…") { export(conversation) }
        Divider()
        Button("Delete…", role: .destructive) { deleting = conversation }
    }

    private var openConversation: Conversation? {
        guard case let .conversation(id) = selection else { return nil }
        return conversations.first { $0.id == id }
    }

    private func goBack() { if let place = history.back(where: exists) { selection = place } }
    private func goForward() { if let place = history.forward(where: exists) { selection = place } }

    // MARK: Command palette

    private var paletteItems: [PaletteItem] {
        var items = [
            PaletteItem(id: "new-chat", section: .actions, title: "New chat", symbol: "square.and.pencil", shortcut: mode == .chats ? "⌘N" : "") { newConversation() },
            PaletteItem(id: "new-bot", section: .actions, title: "New bot", symbol: "plus.circle", shortcut: mode == .bots ? "⌘N" : "") { newBot() },
            PaletteItem(id: "all-bots", section: .actions, title: "All bots", symbol: "square.grid.2x2") { selection = .bots },
        ]
        if let conversation = openConversation {
            items += [
                PaletteItem(id: "rename", section: .actions, title: "Rename this chat", symbol: "pencil") { beginRename(conversation) },
                PaletteItem(id: "export", section: .actions, title: "Export this chat", symbol: "square.and.arrow.up") { export(conversation) },
            ]
        }
        items += conversations.map { chat in
            PaletteItem(
                id: "chat-\(chat.id)", section: .chats, title: chat.title,
                detail: RelativeAge.text(chat.updatedAt), symbol: "bubble.left"
            ) { selection = .conversation(chat.id) }
        }
        items += appState.bots.byActivity.map { bot in
            PaletteItem(id: "bot-\(bot.id)", section: .bots, title: bot.name, symbol: "face.smiling") { selection = .bot(bot.id) }
        }
        items += Self.workspacePages.map { page in
            PaletteItem(id: "page-\(page.title)", section: .pages, title: page.title, symbol: page.symbol) { selection = page.destination }
        }
        return items
    }

    // MARK: Sidebar

    private var sidebar: some View {
        VStack(alignment: .leading, spacing: 0) {
            modePicker
            startButton
            searchField

            ScrollView {
                VStack(alignment: .leading, spacing: 1) {
                    switch mode {
                    case .chats: chatList
                    case .bots:
                        if search.isEmpty, appState.bots.supportsMainBot { mainBotRow.padding(.top, 10) }
                        botList
                    }
                }
                .padding(.bottom, 16)
            }
            .scrollIndicators(.never)
            .mask {
                // The list fades out under the footer instead of being cut.
                VStack(spacing: 0) {
                    Color.black
                    LinearGradient(colors: [.black, .clear], startPoint: .top, endPoint: .bottom).frame(height: 18)
                }
            }

            if !isWorkspaceCollapsed {
                VStack(spacing: 1) {
                    ForEach(Self.workspacePages, id: \.title) { page in
                        navigationRow(page.title, symbol: page.symbol, destination: page.destination)
                    }
                }
                .padding(.vertical, 6)
                .transition(.move(edge: .bottom).combined(with: .opacity))
            }
            footer
        }
        .padding(.horizontal, 10)
        .padding(.bottom, 10)
        .clipped()
        .background(AppStyle.sidebar.ignoresSafeArea())
    }

    /// How the engine is doing, and the way to everything that is not a conversation.
    private var footer: some View {
        Button {
            withAnimation(.snappy(duration: 0.22)) { isWorkspaceCollapsed.toggle() }
        } label: {
            HStack(spacing: 9) {
                Circle()
                    .fill(appState.serverIsRunning ? AppStyle.green : AppStyle.amber)
                    .frame(width: 7, height: 7)
                    .frame(width: 18)
                Text(appState.inferenceStatusLabel)
                    .foregroundStyle(AppStyle.ink)
                Text(loadedModelsSummary)
                    .foregroundStyle(AppStyle.inkFaint)
                Spacer(minLength: 4)
                Image(systemName: "chevron.up.chevron.down")
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(AppStyle.inkFaint)
            }
            .font(.system(size: 12.5))
            .lineLimit(1)
            .padding(.horizontal, 8)
            .frame(height: 36)
            .contentShape(Rectangle())
        }
        .buttonStyle(AppRowButtonStyle())
        .overlay(alignment: .top) { Rectangle().fill(AppStyle.line).frame(height: 1).padding(.horizontal, 8).offset(y: -3) }
        .accessibilityLabel(isWorkspaceCollapsed ? "Show models, connections, and settings" : "Hide models, connections, and settings")
        .accessibilityValue("\(appState.inferenceStatusLabel), \(loadedModelsSummary)")
        .accessibilityIdentifier("toggle-workspace")
        .help("Models, connections, extensions, apps, server, and settings")
    }

    /// The two halves of the app, as names to pick from. The one that is open stands out.
    private var modePicker: some View {
        HStack(spacing: 16) {
            modeTab("Bots", .bots, badge: botBadge)
            modeTab("Chats", .chats)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 8)
        .padding(.top, 2)
        .padding(.bottom, 10)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Bots or chats")
    }

    private func modeTab(_ title: String, _ value: SidebarMode, badge: String? = nil) -> some View {
        Button { show(value) } label: {
            HStack(alignment: .top, spacing: 3) {
                Text(title)
                if badge != nil { Circle().fill(AppStyle.brand).frame(width: 6, height: 6).padding(.top, 3) }
            }
        }
        .buttonStyle(ModeTabStyle(isSelected: mode == value))
        .accessibilityLabel(title)
        .accessibilityValue(badge ?? "")
        .accessibilityAddTraits(mode == value ? .isSelected : [])
    }

    private var searchField: some View {
        HStack(spacing: 10) {
            Image(systemName: "magnifyingglass")
                .font(.system(size: 12.5))
                .foregroundStyle(AppStyle.inkMuted)
                .frame(width: 18)
            TextField(mode == .chats ? "Search chats" : "Search bots", text: $search)
                .textFieldStyle(.plain)
                .font(.system(size: 13))
            if search.isEmpty {
                Button("⌘K") { showsPalette = true }
                    .buttonStyle(.plain)
                    .font(.system(size: 11))
                    .foregroundStyle(AppStyle.inkFaint)
                    .accessibilityLabel("Search everything")
                    .help("Search every chat, bot, page and action")
            } else {
                Button { search = "" } label: {
                    Image(systemName: "xmark.circle.fill").foregroundStyle(AppStyle.inkFaint)
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Clear search")
            }
        }
        .padding(.horizontal, 8)
        .frame(height: 32)
    }

    private var startButton: some View {
        Button {
            if mode == .chats { newConversation() } else { newBot() }
        } label: {
            HStack(spacing: 10) {
                Image(systemName: mode == .chats ? "square.and.pencil" : "plus")
                    .font(.system(size: 12.5))
                    .foregroundStyle(AppStyle.inkMuted)
                    .frame(width: 18)
                Text(mode == .chats ? "New chat" : "New bot")
                    .font(.system(size: 13))
                    .foregroundStyle(AppStyle.ink)
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 8)
            .frame(height: 32)
            .contentShape(Rectangle())
        }
        .buttonStyle(AppRowButtonStyle(selected: selection == .newBot && mode == .bots))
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

    @ViewBuilder
    private var chatList: some View {
        if filteredConversations.isEmpty {
            sidebarNote(search.isEmpty ? "No chats yet" : "No matching chats")
        }
        ForEach(Array(chatGroups.enumerated()), id: \.element.id) { index, group in
            groupHeader(group, showsGrouping: index == 0)
            if !foldedGroups.contains(group.id) || !search.isEmpty {
                ForEach(group.conversations) { conversation in chatRow(conversation) }
            }
        }
    }

    private var chatGroups: [ChatGroup] {
        switch grouping {
        case .date: ChatGroup.groups(filteredConversations)
        case .folder:
            ChatGroup.folders(
                filteredConversations,
                names: Dictionary(appState.workspaces.map { ($0.id, $0.name) }, uniquingKeysWith: { first, _ in first })
            )
        }
    }

    private func groupHeader(_ group: ChatGroup, showsGrouping: Bool) -> some View {
        HStack(spacing: 4) {
            Button {
                withAnimation(.snappy(duration: 0.18)) { foldedGroups.formSymmetricDifference([group.id]) }
            } label: {
                HStack(spacing: 5) {
                    Text(group.title)
                        .font(.system(size: 12))
                        .foregroundStyle(AppStyle.inkMuted)
                        .lineLimit(1)
                    Image(systemName: "chevron.down")
                        .font(.system(size: 7, weight: .bold))
                        .foregroundStyle(AppStyle.inkFaint)
                        .rotationEffect(.degrees(foldedGroups.contains(group.id) ? -90 : 0))
                        .accessibilityHidden(true)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityElement(children: .contain)
            Spacer(minLength: 0)
            if showsGrouping {
                Menu {
                    Picker("Group chats by", selection: $grouping) {
                        Text("Date").tag(ChatGrouping.date)
                        Text("Folder").tag(ChatGrouping.folder)
                    }
                    .pickerStyle(.inline)
                } label: {
                    Image(systemName: "line.3.horizontal.decrease")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(AppStyle.inkFaint)
                        .frame(width: 22, height: 22)
                        .contentShape(Rectangle())
                }
                .menuStyle(.button)
                .buttonStyle(.plain)
                .menuIndicator(.hidden)
                .fixedSize()
                .accessibilityLabel("Group chats")
                .help("Group chats by date or folder")
            }
        }
        .padding(.leading, 8)
        .padding(.trailing, 4)
        .padding(.top, 14)
        .frame(minHeight: 36)
    }

    private func chatRow(_ conversation: Conversation) -> some View {
        ChatSidebarRow(
            title: conversation.title,
            age: RelativeAge.text(conversation.updatedAt),
            isWorking: sessions.working.contains(conversation.id),
            isUnseen: sessions.unseen.contains(conversation.id),
            isSelected: selection == .conversation(conversation.id)
        ) {
            selection = .conversation(conversation.id)
        } actions: {
            conversationActions(conversation)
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
        return count == 0 ? "no model loaded" : count == 1 ? "1 model" : "\(count) models"
    }

    private func sidebarSectionTitle(_ title: String) -> some View {
        Text(title)
            .font(.system(size: 12))
            .foregroundStyle(AppStyle.inkMuted)
            .padding(.horizontal, 8)
            .padding(.top, 14)
            .padding(.bottom, 4)
    }

    private func navigationRow(
        _ title: String,
        symbol: String,
        destination: SidebarDestination
    ) -> some View {
        SidebarRow(title: title, symbol: symbol, selected: selection == destination) {
            selection = destination
        }
    }

    /// The page that was chosen, with every chat that is still writing kept alive behind it.
    private var detail: some View {
        ZStack {
            page
            ForEach(liveConversations) { conversation in
                let isOpen = selection == .conversation(conversation.id)
                ChatView(conversation: conversation, isOpen: isOpen, sessions: sessions, newChat: newConversation)
                    .opacity(isOpen ? 1 : 0)
                    .allowsHitTesting(isOpen)
                    .accessibilityHidden(!isOpen)
            }
        }
    }

    private var liveConversations: [Conversation] {
        conversations.filter { selection == .conversation($0.id) || sessions.working.contains($0.id) }
    }

    @ViewBuilder
    private var page: some View {
        switch selection {
        case .conversation where openConversation == nil:
            emptyDetail
        case .conversation:
            // The open chat is drawn below, together with those still at work.
            Color.clear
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

    @ViewBuilder
    private var emptyDetail: some View {
        if isOpeningMainBot {
            VStack(spacing: 14) {
                BotFace(name: MainBot.name, size: 84, mood: .asleep, isMain: true)
                Text(openingNote)
                    .font(.system(size: 13))
                    .foregroundStyle(AppStyle.inkMuted)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 360)
                if !appState.showOnboarding, appState.serverIsRunning, appState.bots.overview != nil {
                    Button("Get a model") { selection = .models }
                }
            }
        } else {
            ContentUnavailableView(
                "Select a chat",
                systemImage: "bubble.left.and.bubble.right"
            )
        }
    }

    private var openingNote: String {
        if appState.serverIsRunning {
            return appState.bots.overview == nil ? "Waking up \(MainBot.name)…" : "\(MainBot.name) needs a model to think with."
        }
        switch appState.daemon.state {
        case .failed: return "The local server did not start. Open Server at the bottom left to see why."
        case .stopped, .stopping: return "The local server is off. Start it from Server at the bottom left."
        default: return "Waking up \(MainBot.name)…"
        }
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

    /// Shows the main bot as soon as it can be, unless something else was opened meanwhile.
    private func openAtStart() {
        guard isOpeningMainBot else { return }
        guard selection == nil else {
            isOpeningMainBot = false
            return
        }
        let bots = appState.bots
        if bots.isUnavailable {
            isOpeningMainBot = false
            show(.chats)
        } else if bots.overview != nil, bots.mainBot != nil || appState.defaultBotModel != nil || !bots.supportsMainBot {
            isOpeningMainBot = false
            show(.bots)
        }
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
                    BotFace(name: MainBot.name, size: 34, isMain: true)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(MainBot.name)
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
            .accessibilityLabel("\(MainBot.name), your main bot")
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
            let isMade = await appState.performBotAction { _ in id = try await crew.mainBot(model: model) }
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
    private static var testsStartWithChats: Bool {
        let environment = ProcessInfo.processInfo.environment
        return environment["MACHBOOST_UI_TESTING"] == "1" && environment["MACHBOOST_UI_TEST_START"] != "main-bot"
    }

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

    | Browser | Before | After |
    | --- | --- | --- |
    | Safari | Loops back to `/login` | Lands on the page |
    | Chrome | Works on the second try | Lands on the page |

    That also fixes the loop you saw in Safari.
    """

    /// An answer that took several tools, with thinking before it.
    private static func uiTestWork(in chat: Conversation) -> ChatMessage {
        func step(_ id: String, _ tool: String, _ arguments: String, _ state: CodingToolState = .succeeded) -> CodingToolActivity {
            let json = #"{"id":"\#(id)","type":"function","function":{"name":"\#(tool)","arguments":\#(arguments)}}"#
            let call = try! JSONDecoder().decode(APIToolCall.self, from: Data(json.utf8))
            return CodingToolActivity(call: call, state: state)
        }
        let timeline = [
            AssistantTimelineEntry(kind: .reasoning, text: "The test should cover the cookie and the redirect target."),
            AssistantTimelineEntry(kind: .tools, activities: [
                step("1", "read_file", #"{"path":"auth/session.py"}"#), step("2", "read_file", #"{"path":"tests/test_login.py"}"#),
            ]),
            AssistantTimelineEntry(kind: .tools, activities: [
                step("3", "search_code", #"{"query":"set_cookie"}"#), step("4", "run_command", #"{"command":"pytest -q"}"#, .failed),
            ]),
            AssistantTimelineEntry(kind: .content, text: "I added `test_login_sets_cookie_before_redirect`. It fails on the old code and passes now."),
        ]
        let message = ChatMessage(role: .assistant, content: timeline[3].text, createdAt: .now.addingTimeInterval(1), conversation: chat)
        message.timelineJSON = (try? JSONEncoder().encode(timeline)).flatMap { String(data: $0, encoding: .utf8) }
        message.tokensPerSecond = 128.4
        message.timeToFirstTokenSeconds = 0.05
        return message
    }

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
                if environment["MACHBOOST_UI_TEST_TIMELINE"] == "1" {
                    chat.workspaceID = appState.workspaces.first?.id
                    chat.messages.append(Self.uiTestWork(in: chat))
                }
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
        guard sessions.isReadyToDelete(conversation.id) else { return }
        for attachment in conversation.attachments {
            AttachmentStore.remove(attachment)
        }
        try? ChatPictures.store(for: conversation.id).deleteAll()
        sessions.forget(conversation.id)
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
    let selected: Bool
    let action: () -> Void
    @State private var isHovered = false

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: symbol)
                .font(.system(size: 12.5))
                .foregroundStyle(AppStyle.inkMuted)
                .frame(width: 18)
                .accessibilityHidden(true)
            Text(title)
                .font(.system(size: 13))
                .foregroundStyle(AppStyle.ink)
                .lineLimit(1)
                .accessibilityIdentifier(title)
            Spacer(minLength: 4)
        }
        .padding(.horizontal, 8)
        .frame(height: 30)
        .modifier(SidebarRowSurface(isSelected: selected, isHovered: isHovered))
        .onHover { isHovered = $0 }
        .onTapGesture(perform: action)
        .accessibilityElement(children: .contain)
        .accessibilityAddTraits(selected ? [.isButton, .isSelected] : .isButton)
        .accessibilityAction(named: Text("Open"), action)
    }
}

/// One chat in the sidebar: its name, whether it is working or has news, and what can be
/// done with it once someone points at it.
private struct ChatSidebarRow<Actions: View>: View {
    let title: String
    let age: String
    let isWorking: Bool
    let isUnseen: Bool
    let isSelected: Bool
    let open: () -> Void
    @ViewBuilder let actions: Actions
    @State private var isHovered = false

    var body: some View {
        HStack(spacing: 6) {
            Text(title)
                .font(.system(size: 13, weight: isUnseen ? .semibold : .regular))
                .foregroundStyle(AppStyle.ink.opacity(isSelected || isUnseen ? 1 : 0.86))
                .lineLimit(1)
                .accessibilityIdentifier("sidebar-chat-\(title)")
            Spacer(minLength: 4)
            ZStack(alignment: .trailing) {
                status.opacity(isHovered ? 0 : 1)
                Menu { actions } label: {
                    Image(systemName: "ellipsis")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(AppStyle.inkMuted)
                        .frame(width: 22, height: 22)
                        .contentShape(Rectangle())
                }
                .menuStyle(.button)
                .buttonStyle(.plain)
                .menuIndicator(.hidden)
                .fixedSize()
                .modifier(ShownOnHover(isHovered: isHovered))
                .accessibilityLabel("Actions for \(title)")
            }
        }
        .padding(.leading, 8)
        .padding(.trailing, 5)
        .frame(height: 32)
        .modifier(SidebarRowSurface(isSelected: isSelected, isHovered: isHovered))
        .onHover { isHovered = $0 }
        .onTapGesture(perform: open)
        .contextMenu { actions }
        .help(title)
        .accessibilityElement(children: .contain)
        .accessibilityValue(isWorking ? "Working" : isUnseen ? "New reply" : "")
        .accessibilityAddTraits(isSelected ? [.isButton, .isSelected] : .isButton)
        .accessibilityAction(named: Text("Open"), open)
    }

    @ViewBuilder
    private var status: some View {
        if isWorking {
            ProgressView().controlSize(.mini).frame(width: 18).accessibilityLabel("Working")
        } else if isUnseen {
            Circle().fill(AppStyle.brand).frame(width: 7, height: 7).padding(.trailing, 5)
        } else {
            Text(age)
                .font(.system(size: 11).monospacedDigit())
                .foregroundStyle(AppStyle.inkFaint)
                .padding(.trailing, 4)
                .accessibilityHidden(true)
        }
    }
}

private struct ModeTabStyle: ButtonStyle {
    let isSelected: Bool

    func makeBody(configuration: Configuration) -> some View { Tab(configuration: configuration, isSelected: isSelected) }

    private struct Tab: View {
        let configuration: ButtonStyle.Configuration
        let isSelected: Bool
        @State private var isHovered = false

        var body: some View {
            configuration.label
                .font(.system(size: 17, weight: .semibold))
                .kerning(-0.2)
                .foregroundStyle(isSelected ? AppStyle.ink : isHovered ? AppStyle.inkMuted : AppStyle.inkFaint)
                .frame(height: 30)
                .contentShape(Rectangle())
                .opacity(configuration.isPressed ? 0.7 : 1)
                .onHover { isHovered = $0 }
                .animation(.easeOut(duration: 0.12), value: isHovered)
                .animation(.easeOut(duration: 0.16), value: isSelected)
        }
    }
}

private struct SidebarRowSurface: ViewModifier {
    let isSelected: Bool
    let isHovered: Bool

    func body(content: Content) -> some View {
        content
            .background(
                isSelected ? AppStyle.hover : isHovered ? AppStyle.hover.opacity(0.55) : Color.clear,
                in: RoundedRectangle(cornerRadius: 8, style: .continuous)
            )
            .contentShape(Rectangle())
            .animation(.easeOut(duration: 0.1), value: isHovered)
    }
}

/// Pushes what follows to the right edge of the top bar.
struct ToolbarGap: ToolbarContent {
    var body: some ToolbarContent {
        PlainToolbarItem(placement: .automatic) { Spacer() }
    }
}

/// A control in the top bar without the raised plate that newer systems put behind it.
struct PlainToolbarItem<Content: View>: ToolbarContent {
    let placement: ToolbarItemPlacement
    @ViewBuilder let content: Content

    var body: some ToolbarContent {
#if compiler(>=6.2)
        if #available(macOS 26.0, *) {
            ToolbarItem(placement: placement) { content }.sharedBackgroundVisibility(.hidden)
        } else {
            ToolbarItem(placement: placement) { content }
        }
#else
        ToolbarItem(placement: placement) { content }
#endif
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
