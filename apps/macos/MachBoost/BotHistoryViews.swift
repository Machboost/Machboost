import MachBoostDaemonClient
import SwiftUI

struct BotPlaceholder: View {
    let text: String

    init(_ text: String) {
        self.text = text
    }

    var body: some View {
        Text(text)
            .font(.system(size: 13))
            .foregroundStyle(AppStyle.inkMuted)
            .frame(maxWidth: .infinity, alignment: .leading)
            .appCard()
    }
}

struct BotRunsView: View {
    @Environment(AppState.self) private var appState
    @State private var expandedRunID: String?
    let bot: BotSummary

    var body: some View {
        let runs = appState.bots.runs[bot.id] ?? []
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text(BotFormat.schedule(bot.schedule))
                    .font(.system(size: 13))
                    .foregroundStyle(AppStyle.inkMuted)
                Spacer()
                BotRunButton(bot: bot)
            }
            if runs.isEmpty {
                BotPlaceholder("No runs yet. Use Run now to try it.")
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
    }

    private func runRow(_ run: BotRun) -> some View {
        let expanded = expandedRunID == run.id
        return VStack(alignment: .leading, spacing: 12) {
            Button { toggle(run) } label: {
                HStack(spacing: 10) {
                    BotStateChip(state: run.state, paused: appState.bots.overview?.paused == true)
                    Text(BotFormat.date(run.startedAt ?? run.queuedAt))
                        .foregroundStyle(AppStyle.ink)
                    Text(BotFormat.trigger(run))
                        .foregroundStyle(AppStyle.inkMuted)
                    Spacer(minLength: 0)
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
}

struct BotNotesView: View {
    @Environment(AppState.self) private var appState
    let bot: BotSummary

    var body: some View {
        let notes = appState.bots.notes[bot.id] ?? []
        if notes.isEmpty {
            BotPlaceholder("No notes yet. Bots save these to remember things between runs.")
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

    private func deleteNote(_ note: BotNote) {
        Task {
            if await appState.performBotAction({ try await $0.deleteBotNote(id: note.id) }) {
                try? await appState.bots.refresh(botID: bot.id, using: appState.api)
            }
        }
    }
}

/// What the bot was told to do and what it may use.
struct BotAboutView: View {
    @Environment(AppState.self) private var appState
    let bot: BotSummary
    let edit: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            if let reason = bot.status.disabledReason {
                Label(BotFormat.problem(reason), systemImage: "exclamationmark.triangle.fill")
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.amber)
            }
            ForEach(bot.warnings ?? [], id: \.self) { warning in
                Label(warning, systemImage: "exclamationmark.shield.fill")
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.amber)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("bot-warning")
            }
            HStack(alignment: .firstTextBaseline) {
                AppSectionLabel("What it does")
                Spacer()
                Button("Edit", action: edit)
                    .controlSize(.small)
                    .accessibilityLabel("Edit \(bot.name)")
            }
            Text(bot.instructions)
                .font(.system(size: 13))
                .foregroundStyle(AppStyle.ink)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
            Divider()
            fact("Model", bot.model)
            fact("Folder", bot.fileRoot.map { "\($0) (\(folderAccess))" } ?? "No file access")
            if let browser = bot.browser {
                fact("Browser", browser == .off ? "Off" : browser == .ask ? "Asks before it acts" : "Acts by itself")
            }
            if let mac = bot.mac {
                let apps = (bot.macApps ?? []).map(\.name).formatted(.list(type: .and))
                fact("Mac apps", mac == .off ? "Off" : "\(apps.isEmpty ? "None chosen" : apps). \(mac == .ask ? "Asks before it acts" : "Acts by itself")")
            }
            if let web = bot.web { fact("Web", BotFormat.web(web)) }
            fact("Tools", tools)
            if bot.teammates != nil { fact("Teammates", teammates) }
            fact("Runs", BotFormat.schedule(bot.schedule))
            if let notify = bot.notify {
                fact("Notifies", notify ? "When it finishes, fails, or needs approval" : "Only when it needs approval")
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 4)
    }

    private var folderAccess: String {
        let asks = bot.filesAsk ?? true ? ", asks first" : ", without asking"
        return switch bot.files ?? .read {
        case .read: "read only"
        case .edit: "read and edit\(asks)"
        case .run: "edit and run commands\(asks)"
        }
    }

    private var tools: String {
        guard !bot.grants.isEmpty else { return "None" }
        return bot.grants.map {
            BotToolAccess(grant: $0) == .read ? "\($0.tool) (reads)" : "\($0.tool) (asks first)"
        }
        .joined(separator: ", ")
    }

    private var teammates: String {
        let names = (bot.teammates ?? []).compactMap { appState.bots.bot(id: $0)?.name }
        return names.isEmpty ? "None" : names.joined(separator: ", ")
    }

    private func fact(_ title: String, _ value: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Text(title)
                .foregroundStyle(AppStyle.inkMuted)
                .frame(width: 72, alignment: .leading)
            Text(value)
                .foregroundStyle(AppStyle.ink)
                .textSelection(.enabled)
        }
        .font(.system(size: 12))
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
