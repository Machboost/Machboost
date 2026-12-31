import AppKit
import MachBoostDaemonClient
import SwiftUI

/// A bot's conversation, with its history, settings, and a browser alongside.
struct BotConversationView: View {
    private static let idleRefresh = Duration.seconds(2)
    /// How often a reply in progress grows, and how many times before a full refresh.
    private static let liveRefresh = Duration.milliseconds(150)
    private static let liveRefreshes = 8
    /// How new a page must be to open by itself.
    private static let freshSeconds: TimeInterval = 20

    @Environment(AppState.self) private var appState
    @State private var panel: BotPanelTab?
    @State private var openPageID: String?
    @State private var isClearing = false
    let bot: BotSummary
    let showAll: () -> Void
    let edit: () -> Void
    let delete: () -> Void
    let openModels: () -> Void
    let openBot: (String) -> Void

    private var bots: BotsModel { appState.bots }
    private var connectorIDs: [String] { appState.mcpServers.filter(\.enabled).map(\.id) }
    /// Older servers have no conversations, so their bots show only what they did.
    private var tabs: [BotPanelTab] {
        BotPanelTab.allCases.filter { tab in
            switch tab {
            case .browser, .pages: bots.hasConversations
            case .mac: bots.overview?.settings.supportsMac == true
            default: true
            }
        }
    }
    private var openTab: BotPanelTab? {
        bots.hasConversations ? panel : panel.flatMap { tabs.contains($0) ? $0 : nil } ?? .runs
    }

    var body: some View {
        BotSplit(showsSide: openTab != nil) {
            Group {
                if bots.hasConversations {
                    BotChatView(
                        bot: bot,
                        activeRun: activeRun,
                        openLink: openInBrowser,
                        send: send,
                        runNow: runNow,
                        stop: stop,
                        change: change,
                        edit: edit,
                        openModels: openModels,
                        openPage: open,
                        openBot: openBot
                    )
                } else {
                    Color.clear
                }
            }
        } side: {
            BotPanel(
                tabs: tabs,
                tab: Binding(get: { openTab ?? .about }, set: { panel = $0 }),
                close: { panel = nil },
                page: page
            )
        }
        .background(AppStyle.canvas)
        .toolbar {
            PlainToolbarItem(placement: .navigation) { title }
            ToolbarGap()
            PlainToolbarItem(placement: .primaryAction) { tools }
        }
        .task(id: activeRun?.id) { await follow() }
        .task(id: connectorIDs) {
            // One that cannot be reached is reported in the bot's settings.
            guard !connectorIDs.isEmpty, Set(bots.connectors.map(\.id)) != Set(connectorIDs) else { return }
            _ = try? await bots.tools(using: appState.api)
        }
        .onChange(of: needsBrowser, initial: true) { _, needed in
            // Seeing the page is the point, so it opens by itself, but never over another tab.
            if needed, panel == nil { withAnimation(.snappy(duration: 0.24)) { panel = .browser } }
        }
        .onChange(of: bots.pages[bot.id]?.first) { before, latest in
            // Only a page made while watching opens by itself, not one from before.
            guard let latest, isWatchingRun, latest.id != before?.id || latest.version != before?.version else { return }
            open(latest)
        }
        .onAppear {
            bots.openBotID = bot.id
#if DEBUG
            openUITestScreen()
#endif
        }
        .onDisappear {
            if bots.openBotID == bot.id { bots.openBotID = nil }
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            bots.markReadIfWatching(botID: bot.id)
        }
        .confirmationDialog("Clear this conversation?", isPresented: $isClearing) {
            Button("Clear conversation", role: .destructive) {
                Task { await attempt { try await bots.clearMessages(botID: bot.id, using: appState.api) } }
            }
            if bots.memories[bot.id] != nil {
                Button("Clear and forget everything", role: .destructive) {
                    Task { await attempt { try await bots.clearMessages(botID: bot.id, forgetting: true, using: appState.api) } }
                }
            }
        } message: {
            Text("\(bot.name) keeps what it remembers about you, its settings, and its run history, and still answers messages that are waiting. This cannot be undone.")
        }
    }

    // MARK: Header

    /// Who this is and what it is up to, in the top bar. Opens what it does and can use.
    private var title: some View {
        Button { toggle(.about) } label: {
            HStack(spacing: 8) {
                BotAvatar(bot: bot, size: 22, mood: mood)
                Text(bot.name)
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(AppStyle.ink)
                Text(subtitle)
                    .font(.system(size: 12.5))
                    .foregroundStyle(activeRun?.state == .waitingApproval ? AppStyle.amber : AppStyle.inkFaint)
            }
            .lineLimit(1)
            .fixedSize()
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("\(bot.name), \(subtitle)")
        .accessibilityAddTraits(.isHeader)
        .accessibilityIdentifier("bot-header")
        .help("See what \(bot.name) does and can use")
    }

    private var tools: some View {
        HStack(spacing: 4) {
            menu
            if bots.hasConversations {
                Button { toggle(panel == nil ? .browser : panel ?? .browser) } label: {
                    Image(systemName: "sidebar.right")
                }
                .buttonStyle(AppIconButtonStyle(selected: panel != nil))
                .accessibilityLabel(panel == nil ? "Open side panel" : "Close side panel")
                .help(panel == nil ? "Open the browser, runs, memory, and settings" : "Close side panel")
                .accessibilityIdentifier("toggle-panel")
            }
        }
    }

    private var menu: some View {
        Menu {
            if let run = activeRun {
                Button("Stop") { stop(run) }
            } else {
                Button("Run its task now", action: runNow)
            }
            Button("Edit…", action: edit)
            Button("All bots", action: showAll)
            Divider()
            if bots.hasConversations {
                Button("Clear conversation…", role: .destructive) { isClearing = true }
                    .disabled(messages?.isEmpty != false)
            }
            Button("Delete bot…", role: .destructive, action: delete)
        } label: {
            Image(systemName: "ellipsis")
        }
        .menuStyle(.button)
        .buttonStyle(AppIconButtonStyle())
        .menuIndicator(.hidden)
        .fixedSize()
        .accessibilityLabel("More actions for \(bot.name)")
    }

    private var mood: BotMood {
        BotMood(BotPresence(bot: bot, isPaused: isPaused))
    }

    private var subtitle: String {
        if let run = activeRun {
            switch run.state {
            case .waitingApproval: return "Needs your approval"
            case .waitingBot: return "Asking a teammate"
            case .queued: return isPaused ? "Paused" : "About to start"
            default: return run.trigger == "teammate" ? "Helping a teammate" : "Working"
            }
        }
        if isPaused { return "Paused" }
        if bot.schedule.kind == .manual { return "Ready" }
        let schedule = BotFormat.schedule(bot.schedule)
        return bot.enabled ? schedule : "\(schedule) · schedule off"
    }

    // MARK: Panel

    @ViewBuilder
    private func page(_ tab: BotPanelTab) -> some View {
        switch tab {
        case .browser:
            BotBrowserView(
                browser: bots.browsers.browser(for: bot.id),
                bot: bot,
                access: browserAccess,
                risk: BotRisk.browser(bot.draft, teammates: teammates),
                messageLimit: bots.overview?.settings.maxMessageChars ?? BotSharedPage.defaultMessageLimit,
                setAccess: { access in change { $0.browser = access } },
                share: send,
                clearData: { Task { await bots.browsers.clearData(for: bot.id) } }
            )
        case .mac: scroll { BotMacView(bot: bot, control: bots.mac, change: change) }
        case .pages: BotPagesView(bot: bot, openPageID: $openPageID)
        case .runs: scroll { BotRunsView(bot: bot) }
        case .memory:
            scroll {
                if let list = bots.memories[bot.id] {
                    BotMemoryView(owner: .bot(bot), list: list) { isOn in
                        Task { await attempt { try await bots.setMemory(isOn, botID: bot.id, using: appState.api) } }
                    }
                } else {
                    BotNotesView(bot: bot)
                }
            }
        case .about: scroll { BotAboutView(bot: bot, edit: edit) }
        }
    }

    private func scroll(@ViewBuilder _ view: () -> some View) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                if !bots.hasConversations {
                    ForEach(bots.approvals.filter { $0.call.botID == bot.id }) {
                        BotApprovalCard(approval: $0)
                    }
                }
                view()
            }
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func toggle(_ tab: BotPanelTab) {
        withAnimation(.snappy(duration: 0.24)) { panel = panel == tab ? nil : tab }
    }

    private func open(_ page: BotPage) {
        openPageID = page.id
        withAnimation(.snappy(duration: 0.24)) { panel = .pages }
    }

    private func openInBrowser(_ url: URL) {
        bots.browsers.browser(for: bot.id).open(url)
        panel = .browser
    }

    private var browserAccess: BotBrowserAccess? {
        bots.overview?.settings.supportsBrowser == true ? bot.browser ?? .off : nil
    }

    private var teammates: [BotSummary] { (bot.teammates ?? []).compactMap(bots.bot) }

    /// Whether the bot is using its browser, or needs its owner there.
    private var needsBrowser: Bool {
        guard let browser = bots.browsers.existing(bot.id) else { return false }
        return browser.holder == .bot || browser.takeover != nil
    }

    // MARK: Actions

    private var messages: [BotMessage]? { bots.messages[bot.id] }
    private var isPaused: Bool { bots.overview?.paused == true }

    private var activeRun: BotRun? {
        // A bot can answer a teammate while it does its own work, which matters more here.
        let active = bots.runs[bot.id]?.filter(\.state.isActive) ?? []
        return active.first { $0.trigger != "teammate" } ?? active.first
            ?? bot.status.lastRun.flatMap { $0.state.isActive ? $0 : nil }
    }

    /// Whether something was just made here, rather than loaded from earlier.
    private var isWatchingRun: Bool {
        guard let page = bots.pages[bot.id]?.first else { return false }
        return Date.now.timeIntervalSince1970 - page.updatedAt < Self.freshSeconds
    }

    /// Keep the conversation current for as long as it is on screen.
    private func follow() async {
        while !Task.isCancelled {
            if appState.serverIsRunning {
                try? await bots.refresh(using: appState.api)
                try? await bots.refreshConversation(botID: bot.id, using: appState.api)
                await bots.refreshWork(botID: bot.id, using: appState.api)
            }
            guard let run = activeRun else {
                try? await Task.sleep(for: Self.idleRefresh)
                continue
            }
            for _ in 0 ..< Self.liveRefreshes where !Task.isCancelled {
                try? await Task.sleep(for: Self.liveRefresh)
                try? await bots.loadDetail(runID: run.id, using: appState.api)
                if bots.details[run.id]?.run.state.isActive == false { break }
            }
        }
    }

    private func change(_ apply: (inout BotDraft) -> Void) {
        var draft = bot.draft
        apply(&draft)
        Task { await appState.performBotAction { _ = try await $0.saveBot(draft) } }
    }

    private func send(_ text: String) async -> Bool {
        await attempt { try await bots.send(text, to: bot.id, using: appState.api) }
    }

    private func runNow() {
        bots.mac.invite(bot.id)
        Task {
            await appState.performBotAction { try await $0.runBot(id: bot.id) }
            try? await bots.refreshConversation(botID: bot.id, using: appState.api)
        }
    }

    private func stop(_ run: BotRun) {
        Task {
            await appState.performBotAction { try await $0.cancelBotRun(id: run.id) }
            try? await bots.refreshConversation(botID: bot.id, using: appState.api)
        }
    }

    @discardableResult
    private func attempt(_ action: () async throws -> Void) async -> Bool {
        do {
            try await action()
            return true
        } catch {
            appState.presentedError = error.localizedDescription
            return false
        }
    }

#if DEBUG
    private func openUITestScreen() {
        switch UITestBotFixture.screen {
        case "runs": panel = .runs
        case "memory": panel = .memory
        case "about": panel = .about
        case "browser-empty": panel = .browser
        case "mac": panel = .mac
        case "page": open(UITestBotFixture.samplePage)
        case "browser-bot":
            if let url = BotBrowserAddress.url(from: "example.com/import-retries") { openInBrowser(url) }
            bots.browsers.browser(for: bot.id).beginBotAction("Reading the page")
        case "browser", "share":
            if let url = BotBrowserAddress.url(from: "example.com/import-retries") { openInBrowser(url) }
        default: break
        }
    }
#endif
}

/// The messages and the message box.
private struct BotChatView: View {
    @Environment(AppState.self) private var appState
    @AppStorage("machboost.bots.mainBotKeepsFewTools") private var keepsFewTools = false
    @State private var draft = ""
    @State private var isSending = false
    /// How often something was sent, which always scrolls to the end.
    @State private var sentCount = 0
    @FocusState private var composerIsFocused: Bool
    let bot: BotSummary
    let activeRun: BotRun?
    let openLink: (URL) -> Void
    let send: (String) async -> Bool
    let runNow: () -> Void
    let stop: (BotRun) -> Void
    let change: ((inout BotDraft) -> Void) -> Void
    let edit: () -> Void
    let openModels: () -> Void
    let openPage: (BotPage) -> Void
    let openBot: (String) -> Void

    private var bots: BotsModel { appState.bots }
    private var messages: [BotMessage]? { bots.messages[bot.id] }
    private var approvals: [BotApproval] { bots.approvals.filter { $0.call.botID == bot.id } }
    private var isPaused: Bool { bots.overview?.paused == true }

    var body: some View {
        VStack(spacing: 0) {
            messageList
            if isPaused {
                pausedNotice
            } else if messages?.isEmpty == true, let modelWarning {
                BotModelWarning(text: modelWarning)
            } else if offersEverything {
                everythingNotice
            }
            composer
        }
        .onAppear { composerIsFocused = true }
        .modifier(ReplyReader(reply: replyToRead) { reply in
            guard bots.runs[bot.id]?.first(where: { $0.id == reply.id })?.state != .cancelled else { return nil }
            let message = messages?.last { $0.runID == reply.id && $0.role == .bot }
            return message.map { reply.ending(with: $0.content) } ?? reply
        })
    }

    /// Answers to the owner. Scheduled work and talk between bots are not read aloud.
    private var replyToRead: ReplyReader.Reply? {
        guard let activeRun, activeRun.trigger == "message" else { return nil }
        let detail = bots.details[activeRun.id]
        let steps = detail?.steps.count ?? 0
        // Text that has just become a step is still the same part of the reply.
        let isStep = !liveText.isEmpty && detail?.partial?.isEmpty != false
        return .init(id: activeRun.id, part: isStep ? steps - 1 : steps, text: liveText)
    }

    private var messageList: some View {
        FollowingScroll(signal: scrollSignal, jumpSignal: sentCount) {
            VStack(spacing: 0) {
                if let messages {
                    if messages.isEmpty, activeRun == nil {
                        empty
                    } else {
                        timeline(messages)
                    }
                } else if appState.serverIsRunning {
                    ProgressView().controlSize(.small).padding(40)
                }
                if let activeRun {
                    BotWorkingRow(
                        bot: bot,
                        run: activeRun,
                        steps: bots.details[activeRun.id]?.steps ?? [],
                        text: liveText,
                        isPaused: isPaused
                    )
                    BotPictures(bot: bot, runID: activeRun.id)
                }
                ForEach(approvals) { approval in
                    BotApprovalCard(approval: approval)
                        .modifier(BotEntryInset())
                }
            }
            .padding(.bottom, 12)
        }
    }

    private func timeline(_ messages: [BotMessage]) -> some View {
        ForEach(BotTimelineEntry.entries(BotTimelineItem.items(messages: messages, runs: bots.runs[bot.id] ?? []))) { entry in
            if let day = entry.opensDay { BotDayLabel(date: day) }
            switch entry.item {
            case let .message(message):
                BotMessageRow(
                    bot: bot,
                    message: message,
                    recipient: BotTimelineItem.recipient(of: message, in: messages),
                    joinsAbove: entry.joinsAbove,
                    joinsBelow: entry.joinsBelow,
                    openLink: openLink
                )
                if message.role == .bot, let runID = message.runID {
                    work(of: runID)
                    if runID != activeRun?.id { BotPictures(bot: bot, runID: runID) }
                }
            case let .activity(run):
                BotRunActivity(run: run, steps: bots.details[run.id]?.steps) {
                    try? await bots.loadDetail(runID: run.id, using: appState.api)
                }
            case let .problem(run):
                BotProblemRow(run: run)
                BotPictures(bot: bot, runID: run.id)
            }
        }
    }

    /// What a run left behind: bots it made or changed, and pages.
    @ViewBuilder
    private func work(of runID: String) -> some View {
        let changes = bots.changes.filter { $0.runID == runID }.reversed()
        let pages = (bots.pages[bot.id] ?? []).filter { $0.runID == runID }
        let files = (bots.fileChanges[bot.id] ?? []).filter { $0.runID == runID }.reversed()
        if !changes.isEmpty || !pages.isEmpty || !files.isEmpty {
            VStack(alignment: .leading, spacing: 6) {
                ForEach(Array(changes)) { change in
                    BotChangeRow(
                        change: change,
                        open: bots.bot(id: change.botID).map { bot in { openBot(bot.id) } },
                        undo: { undo(change) }
                    )
                }
                ForEach(Array(files)) { change in BotFileChangeRow(change: change) { undo(change) } }
                ForEach(pages) { page in BotPageCard(page: page) { openPage(page) } }
            }
            .modifier(BotEntryInset())
        }
    }

    private func undo(_ change: BotFileChange) {
        Task {
            await appState.performBotAction { try await ($0 as? any MachBoostBotFilesAPI)?.undoBotFileChange(id: change.id) }
            await bots.refreshWork(botID: bot.id, using: appState.api)
        }
    }

    private func undo(_ change: BotChange) {
        Task {
            await appState.performBotAction { try await ($0 as? any MachBoostBotCrewAPI)?.undoBotChange(id: change.id) }
            await bots.refreshWork(botID: bot.id, using: appState.api)
            try? await bots.refresh(using: appState.api)
        }
    }

    /// Follow new entries, but leave the scroll position alone when nothing changed.
    private var scrollSignal: [String] {
        [
            messages?.last.map { "\($0.id)" } ?? "",
            activeRun.map { "\($0.id)-\($0.state.rawValue)-\($0.steps)" } ?? "",
            approvals.last?.id ?? "",
            "\(liveText.count)",
            // These load after the messages and add their cards below them.
            "\(bots.changes.count)",
            bots.pages[bot.id]?.first.map { "\($0.id)-\($0.updatedAt)" } ?? "",
        ]
    }

    private var liveText: String { activeRun.map { bots.liveText(runID: $0.id) } ?? "" }

    private var empty: some View {
        VStack(spacing: 16) {
            BotFace(name: bot.name, size: 84, isMain: bot.lead == true)
            VStack(spacing: 6) {
                Text(bot.lead == true ? "What are we doing today?" : "Talk to \(bot.name)")
                    .font(.system(size: 22, weight: .semibold))
                    .kerning(-0.4)
                    .foregroundStyle(AppStyle.ink)
                    .multilineTextAlignment(.center)
                Text(bot.lead == true ? "I can search the web, use a browser and your Mac apps, work on files, and run other bots. I ask before anything risky." : bot.instructions)
                    .font(.system(size: 13))
                    .foregroundStyle(AppStyle.inkMuted)
                    .multilineTextAlignment(.center)
                    .lineLimit(2)
                    .frame(maxWidth: 400)
            }
            HStack(spacing: 8) {
                // Without a schedule, a bot is for talking to and its task means little.
                if bot.schedule.kind != .manual { Button("Run its task now", action: runNow) }
                ForEach(suggestions, id: \.self) { suggestion in
                    Button(suggestion) { Task { _ = await send(suggestion) } }
                }
            }
        }
        .padding(28)
        .frame(maxWidth: .infinity)
        .containerRelativeFrame(.vertical) { height, _ in max(320, height - 40) }
    }

    private var suggestions: [String] {
        bot.lead == true
            ? ["What can you do?", "What’s new today?", "Set up a bot for me"]
            : ["What can you do?"]
    }

    /// Shown before the first message only, so that it does not nag.
    private var modelWarning: String? {
        guard bot.fileRoot != nil || !bot.grants.isEmpty || (bot.web ?? .off) != .off
            || (bot.browser ?? .off) != .off || (bot.mac ?? .off) != .off else { return nil }
        return appState.botModels.first { $0.name == bot.model }?.toolWarning
    }

    private var offersEverything: Bool { bot.lead == true && bots.mainBotLacksTools && !keepsFewTools }

    /// For a main bot made by an earlier version: more access is the owner's to give.
    private var everythingNotice: some View {
        HStack(spacing: 10) {
            Image(systemName: "switch.2")
                .foregroundStyle(AppStyle.accent)
                .accessibilityHidden(true)
            Text("\(bot.name) can now use the web, a browser, Mac apps, pictures, and your connectors. It asks before anything risky.")
                .font(.system(size: 12))
                .foregroundStyle(AppStyle.ink)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
            Button("Not now") { keepsFewTools = true }
                .controlSize(.small)
            Button("Turn everything on") {
                Task { await appState.performBotAction { try await ($0 as? any MachBoostBotCrewAPI)?.openEverything() } }
            }
            .controlSize(.small)
            .accessibilityIdentifier("open-everything")
        }
        .modifier(BotComposerNotice())
    }

    private var pausedNotice: some View {
        HStack(spacing: 10) {
            Image(systemName: "pause.circle")
                .foregroundStyle(AppStyle.amber)
                .accessibilityHidden(true)
            Text("All bots are paused. Messages are answered after you resume them.")
                .font(.system(size: 12))
                .foregroundStyle(AppStyle.ink)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
            Button("Resume bots") {
                Task { await appState.performBotAction { try await $0.setBotsPaused(false) } }
            }
            .controlSize(.small)
        }
        .modifier(BotComposerNotice())
    }

    // MARK: Composer

    private var trimmedDraft: String { draft.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var isBusy: Bool { activeRun.map { $0.trigger != "teammate" } ?? false }
    private var isRisky: Bool { bot.warnings?.isEmpty == false }
    private var canSend: Bool { !trimmedDraft.isEmpty && !isSending && appState.serverIsRunning }

    private var composer: some View {
        MessageComposer(
            placeholder: isBusy ? "Add a message. It answers after this." : "Message \(bot.name)",
            text: $draft,
            isFocused: $composerIsFocused,
            canSend: canSend,
            identifier: "bot-composer",
            commands: commands,
            submit: submit
        ) {
            EmptyView()
        } leading: {
            BotAccessMenu(
                fileRoot: bot.fileRoot,
                web: bot.web ?? .off,
                tools: bot.grants.count,
                teammates: bot.teammates?.count ?? 0,
                isRisky: isRisky,
                setFileRoot: { root in
                    change {
                        $0.fileRoot = root
                        // What was allowed for one folder says nothing about another.
                        // The main bot may do everything in it, and asks before each change.
                        $0.files = bot.lead == true && root != nil ? .run : nil
                        $0.filesAsk = bot.lead == true && root != nil ? true : nil
                    }
                },
                setWeb: { web in change { $0.web = web } },
                browser: bots.overview?.settings.supportsBrowser == true ? bot.browser ?? .off : nil,
                setBrowser: { access in change { $0.browser = access } },
                mac: bots.overview?.settings.supportsMac == true ? bot.mac ?? .off : nil,
                setMac: { access in change { $0.mac = access } },
                images: bot.images,
                setImages: { isOn in change { $0.images = isOn } },
                openModels: openModels,
                files: bot.files,
                filesAsk: bot.filesAsk ?? true,
                setFiles: { files, asks in
                    change {
                        $0.files = files
                        $0.filesAsk = asks
                    }
                },
                connectors: bots.connectors,
                grants: bot.grants,
                setGrants: { grants in change { $0.grants = grants } }
            ) {
                Button("Schedule, teammates, and single tools…", action: edit)
            }
        } trailing: {
            BotModelButton(
                selection: bot.model,
                select: { model in change { $0.model = model } },
                thinking: bot.thinking,
                setThinking: { level in change { $0.thinking = level } },
                openModels: openModels
            )
            if let activeRun {
                RoundButton(title: "Stop \(bot.name)", symbol: "stop.fill", kind: .stop) { stop(activeRun) }
                    .keyboardShortcut(.escape, modifiers: [])
                    .accessibilityIdentifier("stop-bot")
            }
        }
        .padding(.top, 6)
        .padding(.bottom, 14)
    }

    private var commands: [ComposerCommand] {
        var commands = [
            ComposerCommand(id: "edit", title: "Edit this bot", symbol: "slider.horizontal.3", run: edit),
            ComposerCommand(id: "models", title: "Get more models", symbol: "shippingbox", run: openModels),
        ]
        if activeRun == nil {
            commands.insert(.init(id: "run", title: "Run its task now", symbol: "play", run: runNow), at: 0)
        }
        return commands
    }

    private func submit() {
        guard canSend else { return }
        let text = trimmedDraft
        draft = ""
        sentCount += 1
        isSending = true
        Task {
            let sent = await send(text)
            // Give the words back rather than losing them.
            if !sent, draft.isEmpty { draft = text }
            isSending = false
        }
    }
}
