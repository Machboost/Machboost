import MachBoostDaemonClient
import SwiftUI

struct BotsView: View {
    @Environment(AppState.self) private var appState
    let open: (String) -> Void
    let create: () -> Void
    let edit: (BotEditing) -> Void
    let delete: (BotSummary) -> Void

    private var bots: BotsModel { appState.bots }

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            ScrollView {
                list
                    .padding(24)
                    .frame(maxWidth: 1_000, alignment: .leading)
                    .frame(maxWidth: .infinity)
            }
        }
        .background(AppStyle.canvas)
        .task {
            await bots.poll(every: .seconds(2)) { appState.serverIsRunning ? appState.api : nil }
        }
    }

    private var header: some View {
        HStack(alignment: .top, spacing: 12) {
            AppPageHeading("Bots", subtitle: "Local helpers you can talk to or put on a schedule")
            Spacer()
            if let overview = bots.overview, !overview.bots.isEmpty {
                Button {
                    Task { await appState.performBotAction { try await $0.setBotsPaused(!overview.paused) } }
                } label: {
                    Label(
                        overview.paused ? "Resume bots" : "Pause all",
                        systemImage: overview.paused ? "play.fill" : "pause.fill"
                    )
                }
                .controlSize(.large)
                .help(overview.paused ? "Let bots continue" : "Stop all bot work now")
                .accessibilityIdentifier("bots-pause")
            }
            Button(action: create) {
                Label("New bot", systemImage: "plus")
            }
            .buttonStyle(.appPrimary)
            .controlSize(.large)
            .disabled(bots.overview == nil)
            .accessibilityIdentifier("new-bot")
        }
        .padding(24)
    }

    @ViewBuilder
    private var list: some View {
        if let overview = bots.overview, appState.serverIsRunning {
            VStack(alignment: .leading, spacing: 24) {
                BotAvailabilityNotice(overview: overview)
                if !bots.approvals.isEmpty {
                    VStack(alignment: .leading, spacing: 10) {
                        AppSectionLabel("Waiting for you")
                        ForEach(bots.approvals) { BotApprovalCard(approval: $0) }
                    }
                }
                if overview.bots.isEmpty {
                    examples
                } else {
                    VStack(alignment: .leading, spacing: 10) {
                        AppSectionLabel("Your bots")
                        ForEach(overview.bots) { bot in
                            BotRow(
                                bot: bot,
                                paused: overview.paused,
                                open: { open(bot.id) },
                                edit: { edit(BotEditing(draft: bot.draft)) },
                                delete: { delete(bot) }
                            )
                        }
                    }
                    policy(overview.settings.inferencePolicy)
                }
            }
        } else {
            ContentUnavailableView(
                bots.isUnavailable ? "Bots need a newer server" : "Bots are not running",
                systemImage: "sparkles",
                description: Text(
                    bots.isUnavailable
                        ? "Quit and reopen MachBoost to update its local server."
                        : "Start the local server to create and run bots."
                )
            )
            .frame(maxWidth: .infinity, minHeight: 320)
        }
    }

    private var examples: some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 5) {
                Text("Start with an example")
                    .font(.system(size: 17, weight: .medium))
                    .foregroundStyle(AppStyle.ink)
                Text("Each one opens for you to review first. None can change files or go online.")
                    .font(.system(size: 13))
                    .foregroundStyle(AppStyle.inkMuted)
            }
            LazyVGrid(
                columns: [GridItem(.adaptive(minimum: 230), spacing: 12, alignment: .top)],
                spacing: 12
            ) {
                ForEach(BotExample.all()) { example in
                    exampleCard(example)
                }
            }
        }
    }

    private func exampleCard(_ example: BotExample) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            AppIconTile(symbol: example.symbol)
            VStack(alignment: .leading, spacing: 5) {
                Text(example.title)
                    .font(.system(size: 14, weight: .medium))
                    .foregroundStyle(AppStyle.ink)
                Text(example.summary)
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.inkMuted)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
            Text(BotFormat.schedule(example.draft.schedule))
                .font(.system(size: 11))
                .foregroundStyle(AppStyle.inkMuted)
            Button("Use this") {
                edit(BotEditing(draft: example.draft, needsFolder: example.needsFolder))
            }
            .accessibilityLabel("Use \(example.title)")
        }
        .frame(maxWidth: .infinity, minHeight: 190, alignment: .leading)
        .appCard()
    }

    private func policy(_ policy: BotSettings.InferencePolicy) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            AppSectionLabel("While you are chatting")
            HStack(spacing: 16) {
                Text(
                    policy == .idle
                        ? "Bots wait, and give way if you start a chat."
                        : "Bots keep working next to your chats, which can slow both down."
                )
                .font(.system(size: 13))
                .foregroundStyle(AppStyle.inkMuted)
                Spacer()
                AppSegmentedPicker(
                    "While you are chatting",
                    selection: Binding(
                        get: { policy },
                        set: { value in
                            Task { await appState.performBotAction { try await $0.setBotInferencePolicy(value) } }
                        }
                    ),
                    options: [
                        .init(value: .idle, title: "Wait"),
                        .init(value: .shared, title: "Keep working"),
                    ]
                )
                .frame(width: 240)
            }
            .appCard()
        }
    }
}

/// A draft to open in the editor. Examples that read files need a folder first.
struct BotEditing: Identifiable {
    let id = UUID()
    let draft: BotDraft
    var needsFolder = false
}

/// The editor and delete confirmation, shared by every screen that offers them.
struct BotSheets: ViewModifier {
    @Environment(AppState.self) private var appState
    @Binding var editing: BotEditing?
    @Binding var deleting: BotSummary?
    let created: (String) -> Void
    let deleted: (String) -> Void

    func body(content: Content) -> some View {
        content
            .sheet(item: $editing) { editing in
                BotEditor(editing: editing, save: save)
                    .appControlStyles()
            }
            .confirmationDialog(
                "Delete \(deleting?.name ?? "this bot")?",
                isPresented: Binding(
                    get: { deleting != nil },
                    set: { if !$0 { deleting = nil } }
                ),
                presenting: deleting
            ) { bot in
                Button("Delete bot", role: .destructive) {
                    Task {
                        if await appState.performBotAction({ try await $0.deleteBot(id: bot.id) }) {
                            deleted(bot.id)
                            await appState.bots.browsers.remove(bot.id)
                        }
                    }
                }
            } message: { _ in
                Text("Its conversation, run history, and memory are deleted too. This cannot be undone.")
            }
    }

    private func save(_ draft: BotDraft) async -> Bool {
        let alreadyNotified = draft.id.flatMap(appState.bots.bot)?.notify == true
        var savedID: String?
        let saved = await appState.performBotAction { savedID = try await $0.saveBot(draft) }
        guard saved else { return false }
        editing = nil
        if draft.id == nil, let savedID { created(savedID) }
        if draft.notify == true, !alreadyNotified {
            // Waits for the person to answer macOS, so it must not hold up the editor.
            Task { await appState.bots.notifier.turnOnIfUndecided() }
        }
        return true
    }
}

private struct BotAvailabilityNotice: View {
    let overview: BotsOverview

    var body: some View {
        HStack(spacing: 12) {
            Image(systemName: symbol)
                .font(.system(size: 14, weight: .medium))
                .foregroundStyle(color)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 3) {
                Text(title)
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(AppStyle.ink)
                Text(detail)
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.inkMuted)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
        .padding(14)
        .background(
            AppStyle.inset,
            in: RoundedRectangle(cornerRadius: AppStyle.cardRadius, style: .continuous)
        )
    }

    private var symbol: String {
        overview.paused ? "pause.circle" : overview.running ? "powersleep" : "exclamationmark.circle"
    }

    private var color: Color {
        overview.paused || !overview.running ? AppStyle.amber : AppStyle.inkMuted
    }

    private var title: String {
        if overview.paused { return "All bots are paused" }
        if !overview.running { return "Another MachBoost server is running these bots" }
        return "Bots run while MachBoost is open and your Mac is awake"
    }

    private var detail: String {
        if overview.paused { return "Nothing runs until you resume them. Unfinished runs pick up where they stopped." }
        if !overview.running { return "Changes you make here still apply." }
        return "If a scheduled time is missed, the bot runs once as soon as it can."
    }
}

private struct BotRow: View {
    @Environment(AppState.self) private var appState
    let bot: BotSummary
    let paused: Bool
    let open: () -> Void
    let edit: () -> Void
    let delete: () -> Void

    var body: some View {
        HStack(alignment: .top, spacing: 14) {
            Button(action: open) {
                HStack(alignment: .top, spacing: 14) {
                    BotAvatar(bot: bot, size: 36)
                    VStack(alignment: .leading, spacing: 5) {
                        HStack(spacing: 8) {
                            Text(bot.name)
                                .font(.system(size: 14, weight: .medium))
                                .foregroundStyle(AppStyle.ink)
                                .lineLimit(1)
                            if let run = bot.status.lastRun {
                                BotStateChip(state: run.state, paused: paused)
                            }
                        }
                        Text(timing)
                            .font(.system(size: 12))
                            .foregroundStyle(AppStyle.inkMuted)
                        if let summary {
                            Text(summary)
                                .font(.system(size: 12))
                                .foregroundStyle(isProblem ? AppStyle.amber : AppStyle.inkMuted)
                                .lineLimit(2)
                                .multilineTextAlignment(.leading)
                        }
                    }
                    Spacer(minLength: 0)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("bot-\(bot.name)")

            BotRunButton(bot: bot)
                .controlSize(.small)
            // The app's switch style always draws its label, so it is set for VoiceOver only.
            Toggle("", isOn: Binding(
                get: { bot.enabled },
                set: { enabled in
                    Task { await appState.performBotAction { try await $0.setBotEnabled(id: bot.id, enabled: enabled) } }
                }
            ))
            .accessibilityLabel("Schedule for \(bot.name)")
            .padding(.top, 3)
            .help(bot.enabled ? "Turn the schedule off" : "Turn the schedule on")
            Menu {
                Button("Open", action: open)
                Button("Edit", action: edit)
                Divider()
                Button("Delete", role: .destructive, action: delete)
            } label: {
                Image(systemName: "ellipsis")
            }
            .menuStyle(.borderlessButton)
            .tint(AppStyle.inkMuted)
            .menuIndicator(.hidden)
            .frame(width: 24)
            .padding(.top, 5)
            .accessibilityLabel("More actions for \(bot.name)")
        }
        .appCard(padding: 16)
    }

    private var timing: String {
        let schedule = BotFormat.schedule(bot.schedule)
        if bot.schedule.kind == .manual { return schedule }
        guard bot.enabled else { return "\(schedule) · schedule off" }
        guard let next = bot.status.nextRunAt else { return schedule }
        return "\(schedule) · next \(BotFormat.date(next))"
    }

    private var isProblem: Bool {
        bot.status.disabledReason != nil || bot.status.lastRun?.error != nil
    }

    private var summary: String? {
        (bot.status.disabledReason ?? bot.status.lastRun?.error).map(BotFormat.problem)
            ?? bot.status.lastRun?.result
    }
}

struct BotRunButton: View {
    @Environment(AppState.self) private var appState
    let bot: BotSummary

    var body: some View {
        if let run = bot.status.lastRun, run.state.isActive {
            Button {
                Task { await appState.performBotAction { try await $0.cancelBotRun(id: run.id) } }
            } label: {
                Label("Stop", systemImage: "stop.fill")
            }
            .accessibilityLabel("Stop \(bot.name)")
        } else {
            Button {
                Task { await appState.performBotAction { try await $0.runBot(id: bot.id) } }
            } label: {
                Label("Run now", systemImage: "play.fill")
            }
            .accessibilityLabel("Run \(bot.name) now")
        }
    }
}

struct BotStateChip: View {
    let state: BotRun.State
    var paused = false

    var body: some View {
        AppStatusChip(title, color: color)
    }

    private var title: String {
        switch state {
        case .queued: paused ? "Paused" : "Queued"
        case .running: "Working"
        case .waitingApproval: "Needs you"
        case .waitingBot: "Asking a teammate"
        case .succeeded: "Done"
        case .failed: "Failed"
        case .cancelled: "Stopped"
        case .budgetExceeded: "Hit a limit"
        case .interrupted: "Interrupted"
        }
    }

    private var color: Color {
        switch state {
        case .succeeded: AppStyle.green
        case .running, .waitingBot: AppStyle.accent
        case .failed: AppStyle.red
        case .waitingApproval, .budgetExceeded, .interrupted: AppStyle.amber
        case .queued, .cancelled: AppStyle.inkFaint
        }
    }
}

/// One call waiting for an answer, with exactly what it would send.
struct BotApprovalCard: View {
    @Environment(AppState.self) private var appState
    @State private var isAnswering = false
    let approval: BotApproval

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top, spacing: 12) {
                AppIconTile(symbol: isWeb || isSearch ? "globe" : "hand.raised", color: AppStyle.amber)
                VStack(alignment: .leading, spacing: 4) {
                    Text(title)
                        .font(.system(size: 14, weight: .medium))
                        .foregroundStyle(AppStyle.ink)
                    Text("\(source) · expires \(BotFormat.date(approval.expiresAt))")
                        .font(.system(size: 12))
                        .foregroundStyle(AppStyle.inkMuted)
                }
                Spacer(minLength: 0)
            }
            if let files = BotFileRequest(approval.call) {
                BotFileRequestView(request: files)
            } else {
                contents
            }
            if let warning {
                Label(warning, systemImage: "exclamationmark.triangle.fill")
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.amber)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("address-warning")
            }
            HStack(spacing: 8) {
                Spacer()
                Button(isTakeover ? "Can’t do this" : "Deny") { resolve(approve: false) }
                    .accessibilityHint("The bot continues without this call")
                Button(isTakeover ? "I’m done" : "Approve") { resolve(approve: true) }
                    .buttonStyle(AppButtonStyle(kind: warning == nil ? .primary : .secondary))
                    .accessibilityHint("Allows this one call")
            }
            .disabled(isAnswering)
        }
        .appCard()
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("bot-approval")
    }

    private var contents: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(isWeb ? "It will open exactly this address:" : isSearch ? "DuckDuckGo receives exactly these words:" : request == nil ? "It will send exactly this:" : "Exactly this:")
                .font(.system(size: 12))
                .foregroundStyle(AppStyle.inkMuted)
            Text(verbatim: covered)
                .font(.system(size: 12, design: .monospaced))
                .foregroundStyle(AppStyle.ink)
                .textSelection(.enabled)
                // Never shortened: what is cut off could be what matters.
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(12)
                .background(
                    AppStyle.inset,
                    in: RoundedRectangle(cornerRadius: AppStyle.controlRadius, style: .continuous)
                )
        }
    }

    private var isWeb: Bool { BotFormat.isWebPage(approval.call) }
    private var isSearch: Bool { BotFormat.isWebSearch(approval.call) }
    private var address: String? { BotFormat.webAddress(approval.call) }
    private var warning: String? { request?.warning ?? address.flatMap(BotRisk.address) }
    private var request: (any BotActionRequest)? {
        BotBrowserRequest(approval.call) ?? BotMacRequest(approval.call)
    }
    private var isTakeover: Bool { BotBrowserTakeover(approval) != nil }

    private var title: String {
        if isWeb { return "\(botName) wants to read a web page" }
        if isSearch { return "\(botName) wants to search the web" }
        if request == nil, let summary = approval.call.summary { return "\(botName): \(BotFormat.visible(summary))" }
        return "\(botName) wants to \(request?.action ?? "use \(approval.call.tool)")"
    }

    private var covered: String {
        if let address { return BotFormat.visible(address) }
        if isSearch, case let .object(values) = approval.call.arguments, values.count == 1,
           case let .string(query) = values["query"] { return BotFormat.visible(query) }
        return request?.details.map { "\($0.label): \($0.text)" }.joined(separator: "\n")
            ?? (approval.call.summary == nil ? nil : BotFormat.lines(approval.call.arguments))
            ?? BotFormat.arguments(approval.call.arguments)
    }

    private var botName: String {
        appState.bots.bot(id: approval.call.botID)?.name ?? "A bot"
    }

    private var source: String {
        if isWeb || isSearch { return "Public web" }
        if BotBrowserRequest.isBuiltIn(approval.call) { return "Browser" }
        if approval.call.serverID == BotFormat.filesServerID { return "Files" }
        if BotMacRequest.isBuiltIn(approval.call) { return "Mac apps" }
        if approval.call.summary != nil { return "Your bots" }
        return appState.mcpServers.first { $0.id == approval.call.serverID }?.name ?? "Connector"
    }

    private func resolve(approve: Bool) {
        isAnswering = true
        if approve, BotMacRequest.isBuiltIn(approval.call) { appState.bots.mac.invite(approval.call.botID) }
        Task {
            await appState.performBotAction {
                try await $0.resolveBotApproval(approval, approve: approve)
            }
            isAnswering = false
        }
    }
}
