import AppKit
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
    @State private var showsAllChats = false
    @State private var editingBot: BotEditing?
    @State private var deletingBot: BotSummary?

    /// How many chats to list before the Bots section, so that it stays in reach.
    private static let recentChatLimit = 5
    private static let shortSidebarHeight: CGFloat = 620

    var body: some View {
        NavigationSplitView {
            sidebar
                .appControlStyles()
                .navigationSplitViewColumnWidth(min: 220, ideal: 260, max: 320)
        } detail: {
            detail
                .frame(minWidth: 0, maxWidth: .infinity, maxHeight: .infinity)
                .background(AppStyle.canvas)
                .appControlStyles()
                .toolbarBackground(AppStyle.canvas, for: .windowToolbar)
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
            if let destination = uiTestDestination {
                selection = destination
            }
#endif
        }
        .onChange(of: appState.requestedBotID, initial: true) { openRequestedBot() }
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
        .background(AppStyle.canvas)
    }

    private func sidebarContent(isShort: Bool) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 10) {
                Image(nsImage: NSImage(named: NSImage.applicationIconName) ?? NSImage())
                    .resizable()
                    .scaledToFit()
                    .frame(width: 30, height: 30)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 1) {
                    Text("MachBoost")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(AppStyle.ink)
                    Text("Local AI workspace")
                        .font(.system(size: 11))
                        .foregroundStyle(AppStyle.inkMuted)
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 6)
            .padding(.top, 4)
            .padding(.bottom, 14)

            HStack(spacing: 8) {
                Button(action: newConversation) {
                    Label("New chat", systemImage: "plus")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.appPrimary)
                .keyboardShortcut("n", modifiers: .command)
                .help("New chat")
                if showsBotConversations {
                    BotChooser(
                        bots: appState.bots.overview?.bots ?? [],
                        open: { selection = .bot($0) },
                        create: { editingBot = BotEditing(draft: BotDraft()) }
                    )
                }
            }
            .controlSize(.large)

            HStack(spacing: 7) {
                Image(systemName: "magnifyingglass")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(AppStyle.inkFaint)
                TextField("Search chats", text: $search)
                    .textFieldStyle(.plain)
                    .font(.system(size: 12))
                if !search.isEmpty {
                    Button {
                        search = ""
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .foregroundStyle(AppStyle.inkFaint)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Clear search")
                }
            }
            .padding(.horizontal, 10)
            .frame(height: 30)
            .background(AppStyle.inset, in: RoundedRectangle(cornerRadius: AppStyle.controlRadius, style: .continuous))
            .padding(.top, 10)
            .padding(.bottom, 6)

            ScrollView {
                VStack(alignment: .leading, spacing: 2) {
                    sidebarSectionTitle("Chats")
                    if filteredConversations.isEmpty {
                        Text(search.isEmpty ? "No chats yet" : "No matching chats")
                            .font(.system(size: 12))
                            .foregroundStyle(AppStyle.inkFaint)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 6)
                    }
                    ForEach(listedConversations) { conversation in
                        SidebarRow(
                            title: conversation.title,
                            symbol: "bubble.left",
                            trailing: RelativeAge.text(conversation.updatedAt),
                            selected: selection == .conversation(conversation.id),
                            showsTile: false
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
                    if listedConversations.count < filteredConversations.count {
                        Button("Show all \(filteredConversations.count) chats") { showsAllChats = true }
                            .buttonStyle(.plain)
                            .font(.system(size: 12))
                            .foregroundStyle(AppStyle.inkMuted)
                            .padding(.leading, 36)
                            .padding(.vertical, 6)
                    }
                    if showsBotConversations { botConversations }
                }
                .padding(.bottom, 8)
            }
            .scrollIndicators(.never)

            Group {
                if isShort { compactWorkspace } else { workspace }
            }
            .padding(.top, 4)
            .padding(.bottom, 10)
            .overlay(alignment: .top) {
                Rectangle().fill(AppStyle.line).frame(height: 1)
            }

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
                .padding(.horizontal, 12)
                .padding(.vertical, 11)
                .background(AppStyle.inset, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("Open connections")
        }
        .padding(12)
        .background(AppStyle.sidebar, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .strokeBorder(AppStyle.line, lineWidth: 1)
        }
        .padding(.horizontal, 8)
        .padding(.bottom, 8)
    }

    private static let workspacePages: [(title: String, symbol: String, destination: SidebarDestination)] = [
        ("Apps", "square.grid.2x2", .apps),
        ("Bots", "sparkles", .bots),
        ("Connections", "point.3.connected.trianglepath.dotted", .connections),
        ("Extensions", "puzzlepiece.extension", .extensions),
        ("Models", "shippingbox", .models),
        ("Server", "server.rack", .server),
        ("Settings", "gearshape", .settings),
    ]

    private var workspace: some View {
        VStack(alignment: .leading, spacing: 2) {
            sidebarSectionTitle("Workspace")
            ForEach(Self.workspacePages, id: \.title) { page in
                navigationRow(
                    page.title,
                    symbol: page.symbol,
                    trailing: page.destination == .bots && !appState.bots.approvals.isEmpty
                        ? "\(appState.bots.approvals.count) waiting" : nil,
                    destination: page.destination
                )
            }
        }
    }

    /// One row of icons, which leaves a short window room for chats and bots.
    private var compactWorkspace: some View {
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
        }
        .padding(.top, 6)
    }

    private var showsBotConversations: Bool {
        appState.bots.overview != nil && appState.bots.hasConversations && !appState.bots.isUnavailable
    }

    @ViewBuilder
    private var botConversations: some View {
        let bots = appState.bots
        let query = search.trimmingCharacters(in: .whitespacesAndNewlines)
        let listed = (bots.overview?.bots ?? []).filter {
            query.isEmpty || $0.name.localizedCaseInsensitiveContains(query)
        }
        if query.isEmpty || !listed.isEmpty {
            sidebarSectionTitle("Bots")
        }
        ForEach(listed) { bot in
            BotSidebarRow(
                bot: bot,
                latestReply: bots.latestReply(botID: bot.id),
                isUnread: bots.isUnread(botID: bot.id),
                isPaused: bots.overview?.paused == true,
                isSelected: selection == .bot(bot.id)
            ) {
                selection = .bot(bot.id)
            }
        }
        if listed.isEmpty, query.isEmpty {
            Button("Make your first bot") { selection = .bots }
                .buttonStyle(.plain)
                .font(.system(size: 12))
                .foregroundStyle(AppStyle.inkMuted)
                .padding(.horizontal, 8)
                .padding(.vertical, 6)
        }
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
                edit: { editingBot = $0 },
                delete: { deletingBot = $0 }
            )
        case let .bot(id):
            if let bot = appState.bots.bot(id: id) {
                BotConversationView(
                    bot: bot,
                    showAll: { selection = .bots },
                    edit: { editingBot = BotEditing(draft: bot.draft) },
                    delete: { deletingBot = bot }
                )
                .id(id)
            } else {
                missingBot
            }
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

    private var listedConversations: [Conversation] {
        guard showsBotConversations, !showsAllChats, search.isEmpty else { return filteredConversations }
        return Array(filteredConversations.prefix(Self.recentChatLimit))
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

    private func newConversation() {
        let defaultModel = uiTestModel
            ?? appState.activeCatalog.first(where: { $0.cached && $0.recommended })?.name
            ?? appState.activeCatalog.first(where: \.cached)?.name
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
        switch UITestBotFixture.screen {
        case "editor", "editor-middle", "editor-end":
            editingBot = appState.bots.bot(id: UITestBotFixture.botID).map { BotEditing(draft: $0.draft) }
        case "example": editingBot = BotEditing(draft: BotExample.all()[0].draft, needsFolder: true)
        default: break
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
        ]
        for (key, kind, name) in fixtures where requested.contains(key) {
            let attachment = ChatAttachment(
                kind: kind,
                displayName: name,
                importedPath: "/tmp/machboost-ui-fixture/\(name)",
                sourcePath: "/tmp/machboost-ui-fixture/\(name)",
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
            selected ? AppStyle.inset : isHovered ? AppStyle.hover.opacity(0.6) : Color.clear,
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
