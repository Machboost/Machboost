import MachBoostDaemonClient
import SwiftUI

struct BotsView: View {
    @Environment(AppState.self) private var appState
    @State private var selectedBotID: String?
    @State private var editing: BotEditing?
    @State private var deleting: BotSummary?

    private var bots: BotsModel { appState.bots }

    var body: some View {
        VStack(spacing: 0) {
            if let bot = selectedBot {
                BotDetailView(
                    bot: bot,
                    back: { selectedBotID = nil },
                    edit: { editing = BotEditing(draft: bot.draft) },
                    delete: { deleting = bot },
                    perform: perform
                )
                .id(bot.id)
            } else {
                header
                Divider()
                ScrollView {
                    list
                        .padding(24)
                        .frame(maxWidth: 1_000, alignment: .leading)
                        .frame(maxWidth: .infinity)
                }
            }
        }
        .background(AppStyle.canvas)
        .task {
            await bots.poll(every: .seconds(2)) { appState.serverIsRunning ? appState.api : nil }
        }
        .sheet(item: $editing) { editing in
            BotEditor(editing: editing) { draft in
                let saved = await perform { try await $0.saveBot(draft) }
                if saved { self.editing = nil }
                return saved
            }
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
                Task { await perform { try await $0.deleteBot(id: bot.id) } }
            }
        } message: { _ in
            Text("Its run history and notes are deleted too. This cannot be undone.")
        }
#if DEBUG
        .onChange(of: bots.overview?.bots.first?.id, initial: true) { openUITestScreen() }
#endif
    }

    private var selectedBot: BotSummary? {
        bots.overview?.bots.first { $0.id == selectedBotID }
    }

    private var header: some View {
        HStack(alignment: .top, spacing: 12) {
            AppPageHeading("Bots", subtitle: "Local helpers that work on a schedule")
            Spacer()
            if let overview = bots.overview, !overview.bots.isEmpty {
                Button {
                    Task { await perform { try await $0.setBotsPaused(!overview.paused) } }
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
            Button {
                editing = BotEditing(draft: BotDraft())
            } label: {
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
                    BotApprovalList(approvals: bots.approvals, perform: perform)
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
                                open: { selectedBotID = bot.id },
                                edit: { editing = BotEditing(draft: bot.draft) },
                                delete: { deleting = bot },
                                perform: perform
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
                editing = BotEditing(draft: example.draft, needsFolder: example.needsFolder)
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
                            Task { await perform { try await $0.setBotInferencePolicy(value) } }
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

    @discardableResult
    private func perform(
        _ action: @MainActor (any MachBoostBotAPI) async throws -> Void
    ) async -> Bool {
        do {
            try await bots.perform(using: appState.api, action)
            return true
        } catch {
            appState.presentedError = error.localizedDescription
            return false
        }
    }

#if DEBUG
    private func openUITestScreen() {
        switch ProcessInfo.processInfo.environment["MACHBOOST_UI_TEST_BOTS_SCREEN"] {
        case "detail": selectedBotID = bots.overview?.bots.first?.id
        case "editor": editing = bots.overview?.bots.dropFirst().first.map { BotEditing(draft: $0.draft) }
        case "example": editing = BotEditing(draft: BotExample.all()[0].draft, needsFolder: true)
        default: break
        }
    }
#endif
}

/// A draft to open in the editor. Examples that read files need a folder first.
struct BotEditing: Identifiable {
    let id = UUID()
    let draft: BotDraft
    var needsFolder = false
}

typealias BotAction = @MainActor (
    @MainActor (any MachBoostBotAPI) async throws -> Void
) async -> Bool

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
    let bot: BotSummary
    let paused: Bool
    let open: () -> Void
    let edit: () -> Void
    let delete: () -> Void
    let perform: BotAction

    var body: some View {
        HStack(alignment: .top, spacing: 14) {
            Button(action: open) {
                HStack(alignment: .top, spacing: 14) {
                    AppIconTile(
                        symbol: bot.schedule.kind == .manual ? "hand.tap" : "clock",
                        color: bot.enabled ? AppStyle.accent : .secondary
                    )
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

            BotRunButton(bot: bot, perform: perform)
                .controlSize(.small)
            // The app's switch style always draws its label, so it is set for VoiceOver only.
            Toggle("", isOn: Binding(
                get: { bot.enabled },
                set: { enabled in
                    Task { _ = await perform { try await $0.setBotEnabled(id: bot.id, enabled: enabled) } }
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

private struct BotRunButton: View {
    let bot: BotSummary
    let perform: BotAction

    var body: some View {
        if let run = bot.status.lastRun, run.state.isActive {
            Button {
                Task { _ = await perform { try await $0.cancelBotRun(id: run.id) } }
            } label: {
                Label("Stop", systemImage: "stop.fill")
            }
            .accessibilityLabel("Stop \(bot.name)")
        } else {
            Button {
                Task { _ = await perform { try await $0.runBot(id: bot.id) } }
            } label: {
                Label("Run now", systemImage: "play.fill")
            }
            .accessibilityLabel("Run \(bot.name) now")
        }
    }
}

private struct BotStateChip: View {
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
        case .running: AppStyle.accent
        case .failed: AppStyle.red
        case .waitingApproval, .budgetExceeded, .interrupted: AppStyle.amber
        case .queued, .cancelled: AppStyle.inkFaint
        }
    }
}

private struct BotApprovalList: View {
    @Environment(AppState.self) private var appState
    let approvals: [BotApproval]
    let perform: BotAction

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            AppSectionLabel("Waiting for you")
            ForEach(approvals) { approval in
                card(approval)
            }
        }
    }

    private func card(_ approval: BotApproval) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top, spacing: 12) {
                AppIconTile(symbol: "hand.raised", color: AppStyle.amber)
                VStack(alignment: .leading, spacing: 4) {
                    Text("\(botName(approval)) wants to use \(approval.call.tool)")
                        .font(.system(size: 14, weight: .medium))
                        .foregroundStyle(AppStyle.ink)
                    Text("\(connectorName(approval)) · expires \(BotFormat.date(approval.expiresAt))")
                        .font(.system(size: 12))
                        .foregroundStyle(AppStyle.inkMuted)
                }
                Spacer(minLength: 0)
            }
            VStack(alignment: .leading, spacing: 6) {
                Text("It will send exactly this:")
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.inkMuted)
                Text(BotFormat.arguments(approval.call.arguments))
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundStyle(AppStyle.ink)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(12)
                    .background(
                        AppStyle.inset,
                        in: RoundedRectangle(cornerRadius: AppStyle.controlRadius, style: .continuous)
                    )
            }
            HStack(spacing: 8) {
                Spacer()
                Button("Deny") { resolve(approval, approve: false) }
                Button("Allow once") { resolve(approval, approve: true) }
                    .buttonStyle(.appPrimary)
            }
        }
        .appCard()
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("bot-approval")
    }

    private func resolve(_ approval: BotApproval, approve: Bool) {
        Task {
            _ = await perform { try await $0.resolveBotApproval(approval, approve: approve) }
        }
    }

    private func botName(_ approval: BotApproval) -> String {
        appState.bots.overview?.bots.first { $0.id == approval.call.botID }?.name ?? "A bot"
    }

    private func connectorName(_ approval: BotApproval) -> String {
        appState.mcpServers.first { $0.id == approval.call.serverID }?.name ?? "Connector"
    }
}

private struct BotDetailView: View {
    private enum Section: String, CaseIterable {
        case runs = "Runs"
        case notes = "Notes"
    }

    @Environment(AppState.self) private var appState
    @State private var section = Section.runs
    @State private var expandedRunID: String?
    let bot: BotSummary
    let back: () -> Void
    let edit: () -> Void
    let delete: () -> Void
    let perform: BotAction

    private var approvals: [BotApproval] {
        appState.bots.approvals.filter { $0.call.botID == bot.id }
    }

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 24) {
                    if !approvals.isEmpty {
                        BotApprovalList(approvals: approvals, perform: perform)
                    }
                    task
                    VStack(alignment: .leading, spacing: 12) {
                        AppSegmentedPicker(
                            "Bot history",
                            selection: $section,
                            options: Section.allCases.map { .init(value: $0, title: $0.rawValue) }
                        )
                        .frame(maxWidth: 240)
                        if section == .runs { runs } else { notes }
                    }
                }
                .padding(24)
                .frame(maxWidth: 1_000, alignment: .leading)
                .frame(maxWidth: .infinity)
            }
        }
        .task(id: bot.status.lastRun) {
            // The latest run changes whenever a step finishes, so this follows it live.
            try? await appState.bots.refresh(botID: bot.id, using: appState.api)
            if let expandedRunID { await loadDetail(expandedRunID) }
#if DEBUG
            if ProcessInfo.processInfo.environment["MACHBOOST_UI_TEST_BOTS_SCREEN"] == "detail",
               expandedRunID == nil, let run = appState.bots.runs[bot.id]?.first {
                toggle(run)
            }
#endif
        }
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 14) {
            Button(action: back) {
                Label("All bots", systemImage: "chevron.left")
            }
            .buttonStyle(.appGhost)
            .controlSize(.small)
            .padding(.leading, -11)
            HStack(alignment: .top, spacing: 12) {
                AppPageHeading(bot.name, subtitle: BotFormat.schedule(bot.schedule))
                Spacer()
                BotRunButton(bot: bot, perform: perform)
                    .controlSize(.large)
                Button("Edit", action: edit)
                    .controlSize(.large)
                Button(action: delete) {
                    Image(systemName: "trash")
                }
                .buttonStyle(AppIconButtonStyle())
                .padding(.top, 4)
                .help("Delete bot")
                .accessibilityLabel("Delete \(bot.name)")
            }
        }
        .padding(24)
    }

    private var task: some View {
        VStack(alignment: .leading, spacing: 14) {
            if let reason = bot.status.disabledReason {
                Label(BotFormat.problem(reason), systemImage: "exclamationmark.triangle.fill")
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.amber)
            }
            Text(bot.instructions)
                .font(.system(size: 13))
                .foregroundStyle(AppStyle.ink)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
            Divider()
            fact("Model", bot.model)
            fact("Folder", bot.fileRoot.map { "\($0) (read only)" } ?? "No file access")
            fact("Tools", tools)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .appCard()
    }

    private var tools: String {
        guard !bot.grants.isEmpty else { return "None" }
        return bot.grants.map {
            BotToolAccess(grant: $0) == .read ? "\($0.tool) (reads)" : "\($0.tool) (asks first)"
        }
        .joined(separator: ", ")
    }

    private func fact(_ title: String, _ value: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Text(title)
                .foregroundStyle(AppStyle.inkMuted)
                .frame(width: 56, alignment: .leading)
            Text(value)
                .foregroundStyle(AppStyle.ink)
                .textSelection(.enabled)
        }
        .font(.system(size: 12))
    }

    @ViewBuilder
    private var runs: some View {
        let runs = appState.bots.runs[bot.id] ?? []
        if runs.isEmpty {
            placeholder("No runs yet. Use Run now to try it.")
        } else {
            VStack(spacing: 0) {
                ForEach(runs) { run in
                    runRow(run)
                    if run.id != runs.last?.id { Divider() }
                }
            }
            .appCard(padding: nil)
        }
    }

    private func runRow(_ run: BotRun) -> some View {
        let expanded = expandedRunID == run.id
        return VStack(alignment: .leading, spacing: 12) {
            Button { toggle(run) } label: {
                HStack(spacing: 10) {
                    BotStateChip(state: run.state, paused: appState.bots.overview?.paused == true)
                    Text(BotFormat.date(run.startedAt ?? run.queuedAt))
                        .foregroundStyle(AppStyle.ink)
                    Text(run.trigger == "schedule" ? "Scheduled" : "Started by you")
                        .foregroundStyle(AppStyle.inkMuted)
                    Spacer()
                    Text("\(run.tokens) tokens")
                        .foregroundStyle(AppStyle.inkMuted)
                        .monospacedDigit()
                    Image(systemName: "chevron.right")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(AppStyle.inkFaint)
                        .rotationEffect(.degrees(expanded ? 90 : 0))
                }
                .font(.system(size: 12))
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityValue(expanded ? "Expanded" : "Collapsed")
            .accessibilityIdentifier("bot-\(run.id)")
            if expanded {
                timeline(run)
            }
        }
        .padding(16)
    }

    @ViewBuilder
    private func timeline(_ run: BotRun) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            if let error = run.error {
                Label(BotFormat.problem(error), systemImage: "exclamationmark.triangle.fill")
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.amber)
                    .fixedSize(horizontal: false, vertical: true)
            }
            ForEach(appState.bots.details[run.id]?.steps ?? []) { step in
                BotStepView(step: step)
            }
        }
    }

    @ViewBuilder
    private var notes: some View {
        let notes = appState.bots.notes[bot.id] ?? []
        if notes.isEmpty {
            placeholder("No notes yet. Bots save these to remember things between runs.")
        } else {
            VStack(spacing: 0) {
                ForEach(notes) { note in
                    HStack(alignment: .top, spacing: 12) {
                        Text(note.content)
                            .font(.system(size: 13))
                            .foregroundStyle(AppStyle.ink)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        Button { deleteNote(note) } label: {
                            Image(systemName: "xmark")
                        }
                        .buttonStyle(AppIconButtonStyle())
                        .help("Delete note")
                        .accessibilityLabel("Delete note")
                    }
                    .padding(14)
                    if note.id != notes.last?.id { Divider() }
                }
            }
            .appCard(padding: nil)
        }
    }

    private func placeholder(_ text: String) -> some View {
        Text(text)
            .font(.system(size: 13))
            .foregroundStyle(AppStyle.inkMuted)
            .frame(maxWidth: .infinity, alignment: .leading)
            .appCard()
    }

    private func toggle(_ run: BotRun) {
        guard expandedRunID != run.id else {
            expandedRunID = nil
            return
        }
        expandedRunID = run.id
        Task { await loadDetail(run.id) }
    }

    private func loadDetail(_ runID: String) async {
        do {
            try await appState.bots.loadDetail(runID: runID, using: appState.api)
        } catch is CancellationError {
        } catch let error as URLError where error.code == .cancelled {
        } catch {
            appState.presentedError = error.localizedDescription
        }
    }

    private func deleteNote(_ note: BotNote) {
        Task {
            if await perform({ try await $0.deleteBotNote(id: note.id) }) {
                try? await appState.bots.refresh(botID: bot.id, using: appState.api)
            }
        }
    }
}

private struct BotStepView: View {
    let step: BotStep

    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: symbol)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(color)
                .frame(width: 16, height: 16)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 5) {
                Text(title)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(AppStyle.ink)
                if !step.message.content.isEmpty {
                    // Plain text: links or images in bot output must not be live.
                    Text(verbatim: step.message.content)
                        .font(.system(size: 12, design: isTool ? .monospaced : .default))
                        .foregroundStyle(isTool ? AppStyle.inkMuted : AppStyle.ink)
                        .lineLimit(isTool ? 12 : nil)
                        .textSelection(.enabled)
                }
                ForEach(step.message.toolCalls ?? [], id: \.self) { call in
                    Text(verbatim: "\(call.function.name) \(BotFormat.arguments(call.function.arguments ?? .null))")
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(AppStyle.inkMuted)
                        .lineLimit(8)
                        .textSelection(.enabled)
                }
            }
        }
    }

    private var isTool: Bool { step.message.role == "tool" }

    private var title: String {
        switch step.message.role {
        case "user": return "Started"
        case "assistant": return step.message.toolCalls?.isEmpty == false ? "Asked for a tool" : "Replied"
        default:
            let name = step.message.name ?? "Tool"
            switch step.state {
            case "done": return name
            case "started": return "\(name) is running"
            case "denied": return "\(name) was not allowed"
            case "unknown": return "\(name) may not have finished"
            default: return "\(name) failed"
            }
        }
    }

    private var symbol: String {
        switch step.message.role {
        case "user": "play.circle"
        case "assistant": "text.bubble"
        default: step.state == "denied" ? "hand.raised" : "wrench.and.screwdriver"
        }
    }

    private var color: Color {
        guard isTool, step.state != "done", step.state != "started" else { return AppStyle.inkMuted }
        return AppStyle.amber
    }
}
