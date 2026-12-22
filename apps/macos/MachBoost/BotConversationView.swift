import AppKit
import MachBoostDaemonClient
import SwiftUI

/// A bot's conversation, with its history, settings, and a browser alongside.
struct BotConversationView: View {
    private enum Section: String, CaseIterable {
        case chat = "Chat"
        case runs = "Runs"
        case notes = "Notes"
        case about = "About"
    }

    /// Below this width the browser takes over instead of squeezing the conversation.
    private static let sideBySideWidth: CGFloat = 820
    private static let singleRowHeaderWidth: CGFloat = 700

    @Environment(AppState.self) private var appState
    @State private var section = Section.chat
    @State private var browser: BotBrowser?
    @State private var showsBrowser = false
    @State private var isClearing = false
    let bot: BotSummary
    let showAll: () -> Void
    let edit: () -> Void
    let delete: () -> Void

    private var bots: BotsModel { appState.bots }
    private var sections: [Section] {
        bots.hasConversations ? Section.allCases : Section.allCases.filter { $0 != .chat }
    }
    private var shownSection: Section {
        sections.contains(section) ? section : .runs
    }

    var body: some View {
        GeometryReader { geometry in
            VStack(spacing: 0) {
                header(isWide: geometry.size.width >= Self.singleRowHeaderWidth)
                Divider()
                HStack(spacing: 0) {
                    let sideBySide = geometry.size.width >= Self.sideBySideWidth
                    if !showsBrowser || sideBySide {
                        content.frame(minWidth: 0, maxWidth: .infinity, maxHeight: .infinity)
                    }
                    if showsBrowser, let browser {
                        if sideBySide { Divider() }
                        BotBrowserView(
                            browser: browser,
                            botName: bot.name,
                            messageLimit: bots.overview?.settings.maxMessageChars
                                ?? BotSharedPage.defaultMessageLimit,
                            share: share,
                            close: { showsBrowser = false }
                        )
                        .frame(maxWidth: sideBySide ? geometry.size.width * 0.46 : .infinity)
                    }
                }
            }
        }
        .background(AppStyle.canvas)
        .task { await follow() }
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
        } message: {
            Text("\(bot.name) keeps its notes, settings, and run history, and still answers messages that are waiting. This cannot be undone.")
        }
    }

    // MARK: Header

    private func header(isWide: Bool) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                Button(action: showAll) {
                    Image(systemName: "chevron.left")
                }
                .buttonStyle(AppIconButtonStyle())
                .accessibilityLabel("All bots")
                .help("All bots")
                BotAvatar(bot: bot, size: 34)
                VStack(alignment: .leading, spacing: 2) {
                    Text(bot.name)
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(AppStyle.ink)
                        .lineLimit(1)
                        .accessibilityAddTraits(.isHeader)
                    Text(subtitle)
                        .font(.system(size: 11.5))
                        .foregroundStyle(AppStyle.inkMuted)
                        .lineLimit(1)
                }
                Spacer(minLength: 8)
                if isWide { sectionPicker }
                if bots.hasConversations {
                    Button(action: toggleBrowser) {
                        Image(systemName: "globe")
                    }
                    .buttonStyle(AppIconButtonStyle(selected: showsBrowser))
                    .accessibilityLabel(showsBrowser ? "Close browser" : "Open browser")
                    .help(showsBrowser ? "Close browser" : "Open a browser beside this conversation")
                    .accessibilityIdentifier("toggle-browser")
                }
                menu
            }
            if !isWide { sectionPicker }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 11)
    }

    private var sectionPicker: some View {
        AppSegmentedPicker(
            "Bot view",
            selection: Binding(get: { shownSection }, set: { section = $0 }),
            options: sections.map { .init(value: $0, title: $0.rawValue) }
        )
        .frame(maxWidth: 300)
    }

    private var menu: some View {
        Menu {
            if let run = activeRun {
                Button("Stop") { stop(run) }
            } else {
                Button("Run its task now", action: runNow)
            }
            Button("Edit…", action: edit)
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

    private var subtitle: String {
        if let run = activeRun {
            switch run.state {
            case .waitingApproval: return "Needs your approval"
            case .waitingBot: return "Asking a teammate"
            case .queued: return isPaused ? "Paused" : "Waiting to start"
            default: return run.trigger == "teammate" ? "Helping a teammate" : "Working"
            }
        }
        if bot.schedule.kind == .manual { return "Runs when you ask" }
        let schedule = BotFormat.schedule(bot.schedule)
        return bot.enabled ? schedule : "\(schedule) · schedule off"
    }

    // MARK: Content

    @ViewBuilder
    private var content: some View {
        switch shownSection {
        case .chat:
            BotChatView(
                bot: bot,
                activeRun: activeRun,
                openLink: { url in showBrowser().open(url) },
                send: send,
                runNow: runNow,
                stop: stop,
                showAccess: { section = .about }
            )
        case .runs: page { BotRunsView(bot: bot) }
        case .notes: page { BotNotesView(bot: bot) }
        case .about: page { BotAboutView(bot: bot, edit: edit) }
        }
    }

    private func page(@ViewBuilder _ view: () -> some View) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                ForEach(bots.approvals.filter { $0.call.botID == bot.id }) {
                    BotApprovalCard(approval: $0)
                }
                view()
            }
            .padding(24)
            .frame(maxWidth: 900, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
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

    /// Keep the conversation current for as long as it is on screen.
    private func follow() async {
        while !Task.isCancelled {
            if appState.serverIsRunning {
                try? await bots.refresh(using: appState.api)
                try? await bots.refreshConversation(botID: bot.id, using: appState.api)
            }
            try? await Task.sleep(for: activeRun == nil ? .seconds(2) : .seconds(1))
        }
    }

    private func send(_ text: String) async -> Bool {
        await attempt { try await bots.send(text, to: bot.id, using: appState.api) }
    }

    private func share(_ message: String) async -> Bool {
        let sent = await send(message)
        if sent { section = .chat }
        return sent
    }

    private func runNow() {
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

    private func toggleBrowser() {
        if showsBrowser { showsBrowser = false } else { _ = showBrowser() }
    }

    /// Created on first use, so conversations without browsing never start WebKit.
    private func showBrowser() -> BotBrowser {
        let current = browser ?? BotBrowser()
        browser = current
        showsBrowser = true
        return current
    }

#if DEBUG
    private func openUITestScreen() {
        switch UITestBotFixture.screen {
        case "runs": section = .runs
        case "notes": section = .notes
        case "about": section = .about
        case "browser-empty": _ = showBrowser()
        case "browser", "share": showBrowser().open(address: "example.com/import-retries")
        default: break
        }
    }
#endif
}

/// The messages and composer, in the same visual language as a regular chat.
private struct BotChatView: View {
    private static let bottomAnchor = "bot-chat-bottom"

    @Environment(AppState.self) private var appState
    @State private var draft = ""
    @State private var isSending = false
    @FocusState private var composerIsFocused: Bool
    let bot: BotSummary
    let activeRun: BotRun?
    let openLink: (URL) -> Void
    let send: (String) async -> Bool
    let runNow: () -> Void
    let stop: (BotRun) -> Void
    let showAccess: () -> Void

    private var bots: BotsModel { appState.bots }
    private var messages: [BotMessage]? { bots.messages[bot.id] }
    private var approvals: [BotApproval] { bots.approvals.filter { $0.call.botID == bot.id } }
    private var isPaused: Bool { bots.overview?.paused == true }

    var body: some View {
        VStack(spacing: 0) {
            messageList
            if isPaused { pausedNotice }
            composer
        }
        .onAppear { composerIsFocused = true }
    }

    private var messageList: some View {
        ScrollViewReader { proxy in
            ScrollView {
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
                            isPaused: isPaused
                        )
                    }
                    ForEach(approvals) { approval in
                        BotApprovalCard(approval: approval)
                            .modifier(BotEntryInset())
                    }
                    Color.clear.frame(height: 1).id(Self.bottomAnchor)
                }
                .padding(.vertical, 10)
            }
            .defaultScrollAnchor(messages?.isEmpty == false ? .bottom : .top)
            .task(id: scrollSignal) {
                // New rows need a moment to take their final height.
                try? await Task.sleep(for: .milliseconds(100))
                guard !Task.isCancelled else { return }
                withAnimation(.easeOut(duration: 0.18)) {
                    proxy.scrollTo(Self.bottomAnchor, anchor: .bottom)
                }
            }
        }
    }

    private func timeline(_ messages: [BotMessage]) -> some View {
        ForEach(BotTimelineItem.items(messages: messages, runs: bots.runs[bot.id] ?? [])) { item in
            switch item {
            case let .message(message):
                BotMessageRow(
                    bot: bot,
                    message: message,
                    recipient: BotTimelineItem.recipient(of: message, in: messages),
                    openLink: openLink
                )
            case let .activity(run):
                BotRunActivity(run: run, steps: bots.details[run.id]?.steps) {
                    try? await bots.loadDetail(runID: run.id, using: appState.api)
                }
            case let .problem(run):
                BotProblemRow(run: run)
            }
        }
    }

    /// Follow new entries, but leave the scroll position alone when nothing changed.
    private var scrollSignal: [String] {
        [
            messages?.last.map { "\($0.id)" } ?? "",
            activeRun.map { "\($0.id)-\($0.state.rawValue)-\($0.steps)" } ?? "",
            approvals.last?.id ?? "",
        ]
    }

    private var empty: some View {
        VStack(spacing: 18) {
            BotAvatar(bot: bot, size: 60)
            VStack(spacing: 8) {
                Text("Talk to \(bot.name)")
                    .font(AppStyle.display(26))
                    .kerning(-0.6)
                    .foregroundStyle(AppStyle.ink)
                    .multilineTextAlignment(.center)
                Text(bot.instructions)
                    .font(.system(size: 13))
                    .foregroundStyle(AppStyle.inkMuted)
                    .multilineTextAlignment(.center)
                    .lineLimit(3)
                    .frame(maxWidth: 440)
            }
            AppFlowLayout {
                Button("Run its task now", action: runNow)
                Button("Ask what it can do") {
                    draft = "What can you help me with?"
                    composerIsFocused = true
                }
            }
            .fixedSize()
            Text("It remembers this conversation, and its replies to scheduled runs appear here too.")
                .font(.system(size: 12))
                .foregroundStyle(AppStyle.inkMuted)
                .multilineTextAlignment(.center)
        }
        .padding(28)
        .frame(maxWidth: .infinity, minHeight: 320)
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
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .background(AppStyle.inset, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .padding(.horizontal, 22)
        .frame(maxWidth: 900)
        .frame(maxWidth: .infinity)
    }

    // MARK: Composer

    private var trimmedDraft: String { draft.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var isBusy: Bool { activeRun.map { $0.trigger != "teammate" } ?? false }
    private var isRisky: Bool { bot.warnings?.isEmpty == false }
    private var canSend: Bool { !trimmedDraft.isEmpty && !isSending && appState.serverIsRunning }

    private var composer: some View {
        VStack(alignment: .leading, spacing: 0) {
            TextField("Message \(bot.name)", text: $draft, axis: .vertical)
                .focused($composerIsFocused)
                .textFieldStyle(.plain)
                .font(AppStyle.prose)
                .lineLimit(1 ... 8)
                .padding(.horizontal, 16)
                .padding(.top, 14)
                .padding(.bottom, 10)
                .onSubmit(submit)
                .accessibilityIdentifier("bot-composer")
            HStack(spacing: 8) {
                Button(action: showAccess) {
                    Label {
                        Text(isBusy ? "You can write now. It answers after this run." : BotFormat.access(bot))
                            .foregroundStyle(AppStyle.inkMuted)
                    } icon: {
                        Image(systemName: isBusy ? "clock" : isRisky ? "exclamationmark.shield.fill" : "lock.shield")
                            .foregroundStyle(!isBusy && isRisky ? AppStyle.amber : AppStyle.inkMuted)
                    }
                    .font(.system(size: 11.5))
                    .lineLimit(1)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(isRisky ? "This access has a risk. See what \(bot.name) can use" : "See what \(bot.name) can use")
                .padding(.leading, 6)
                Spacer(minLength: 0)
                if let activeRun {
                    roundButton("Stop \(bot.name)", symbol: "stop.fill", filled: false) { stop(activeRun) }
                        .keyboardShortcut(.escape, modifiers: [])
                        .accessibilityIdentifier("stop-bot")
                }
                roundButton("Send message", symbol: "arrow.up", filled: true, action: submit)
                    .opacity(canSend ? 1 : 0.3)
                    .disabled(!canSend)
                    .keyboardShortcut(.return, modifiers: .command)
            }
            .padding(.horizontal, 10)
            .padding(.bottom, 10)
        }
        .background(AppStyle.surface, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 20, style: .continuous)
                .strokeBorder(composerIsFocused ? AppStyle.inkFaint : AppStyle.line, lineWidth: 1)
        }
        .shadow(color: .black.opacity(0.06), radius: 18, x: 0, y: 6)
        .padding(.horizontal, 22)
        .padding(.top, 10)
        .padding(.bottom, 18)
        .frame(maxWidth: 900)
        .frame(maxWidth: .infinity)
    }

    private func roundButton(
        _ title: String,
        symbol: String,
        filled: Bool,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.system(size: filled ? 13 : 11, weight: .bold))
                .foregroundStyle(filled ? AppStyle.onGraphite : AppStyle.ink)
                .frame(width: 32, height: 32)
                .background(filled ? AppStyle.graphite : AppStyle.inset, in: Circle())
                .overlay(Circle().strokeBorder(filled ? .clear : AppStyle.line, lineWidth: 1))
                .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(title)
        .help(title)
    }

    private func submit() {
        guard canSend else { return }
        let text = trimmedDraft
        draft = ""
        isSending = true
        Task {
            let sent = await send(text)
            // Give the words back rather than losing them.
            if !sent, draft.isEmpty { draft = text }
            isSending = false
        }
    }
}
