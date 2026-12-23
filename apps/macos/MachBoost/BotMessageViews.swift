import AppKit
import MachBoostDaemonClient
import SwiftUI

/// A bot's initial on a tint of its own, so bots are easy to tell apart.
struct BotAvatar: View {
    let bot: BotSummary
    var size: CGFloat = 28
    var status: Color? = nil

    var body: some View {
        Text(bot.name.prefix(1).uppercased())
            .font(.system(size: size * 0.42, weight: .semibold))
            .foregroundStyle(AppStyle.ink)
            .frame(width: size, height: size)
            .background(tint, in: Circle())
            .overlay(alignment: .bottomTrailing) {
                if let status {
                    Circle()
                        .fill(status)
                        .frame(width: size * 0.3, height: size * 0.3)
                        .padding(1.5)
                        .background(AppStyle.sidebar, in: Circle())
                        .offset(x: 2, y: 2)
                }
            }
            .accessibilityHidden(true)
    }

    private var tint: Color {
        let tints = [AppStyle.lavender, AppStyle.foam, AppStyle.coral.opacity(0.32)]
        // Stable across launches, unlike a hash value.
        let sum = bot.id.unicodeScalars.reduce(0) { $0 + Int($1.value) }
        return tints[sum % tints.count]
    }
}

struct BotMessageRow: View {
    /// Longer messages from the owner, such as shared pages, start folded.
    private static let foldedLength = 900

    @State private var isUnfolded = false
    let bot: BotSummary
    let message: BotMessage
    /// The teammate a peer message was written to, if known.
    let recipient: String?
    let openLink: (URL) -> Void

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            icon
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 6) {
                    Text(author)
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(AppStyle.ink)
                        .lineLimit(1)
                    if let audience {
                        Text(audience)
                            .font(.system(size: 12))
                            .foregroundStyle(AppStyle.inkMuted)
                            .lineLimit(1)
                    }
                    Text(BotFormat.time(message.createdAt))
                        .font(.system(size: 11).monospacedDigit())
                        .foregroundStyle(AppStyle.inkMuted)
                        .lineLimit(1)
                    Spacer(minLength: 0)
                    Button(action: copy) {
                        Image(systemName: "doc.on.doc")
                    }
                    .buttonStyle(AppIconButtonStyle())
                    .accessibilityLabel("Copy message")
                    .help("Copy message")
                }
                content
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(message.role == .bot ? 0 : 14)
            .background { bubble }
        }
        .padding(.horizontal, 24)
        .padding(.vertical, message.role == .bot ? 14 : 8)
        .frame(maxWidth: 900, alignment: .leading)
        .frame(maxWidth: .infinity)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("bot-message-\(message.role.rawValue)")
        .contextMenu { Button("Copy", action: copy) }
    }

    @ViewBuilder
    private var icon: some View {
        switch message.role {
        case .bot: BotAvatar(bot: bot)
        case .user: symbol("person.fill")
        case .peer: symbol("person.2.fill")
        }
    }

    private func symbol(_ name: String) -> some View {
        Image(systemName: name)
            .font(.system(size: 11, weight: .semibold))
            .foregroundStyle(AppStyle.inkMuted)
            .frame(width: 28, height: 28)
            .background(AppStyle.inset, in: Circle())
            .accessibilityHidden(true)
    }

    private var author: String {
        switch message.role {
        case .user: "You"
        case .bot: bot.name
        case .peer: message.sender
        }
    }

    private var audience: String? {
        guard message.role == .peer else { return nil }
        return "to \(recipient ?? (message.sender == bot.name ? "a teammate" : bot.name))"
    }

    private var isFolded: Bool {
        message.role != .bot && message.content.count > Self.foldedLength && !isUnfolded
    }

    @ViewBuilder
    private var content: some View {
        MessageContentView(
            content: isFolded ? message.content.prefix(Self.foldedLength) + "…" : message.content
        )
        .environment(\.openURL, OpenURLAction { url in
            openLink(url)
            return .handled
        })
        if isFolded {
            Button("Show whole message") { isUnfolded = true }
                .controlSize(.small)
        }
    }

    @ViewBuilder
    private var bubble: some View {
        let shape = RoundedRectangle(cornerRadius: 16, style: .continuous)
        switch message.role {
        case .bot: EmptyView()
        case .user: shape.fill(AppStyle.surface).overlay(shape.strokeBorder(AppStyle.line, lineWidth: 1))
        case .peer: shape.fill(AppStyle.inset)
        }
    }

    private func copy() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(message.content, forType: .string)
    }
}

/// Lines conversation entries up with the text of the messages around them.
struct BotEntryInset: ViewModifier {
    func body(content: Content) -> some View {
        content
            .padding(.leading, 64)
            .padding(.trailing, 24)
            .padding(.vertical, 6)
            .frame(maxWidth: 900, alignment: .leading)
            .frame(maxWidth: .infinity)
    }
}

/// The tools a finished run used. Its steps load only when someone looks.
struct BotRunActivity: View {
    @State private var isExpanded = false
    let run: BotRun
    let steps: [BotStep]?
    let load: () async -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Button { isExpanded.toggle() } label: {
                HStack(spacing: 7) {
                    Image(systemName: "chevron.right")
                        .font(.system(size: 9, weight: .semibold))
                        .rotationEffect(.degrees(isExpanded ? 90 : 0))
                    Text("Used tools \(run.toolCalls) \(run.toolCalls == 1 ? "time" : "times")")
                }
                .font(.system(size: 12))
                .foregroundStyle(AppStyle.inkMuted)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityValue(isExpanded ? "Expanded" : "Collapsed")
            .accessibilityIdentifier("activity-\(run.id)")
            if isExpanded {
                if let steps {
                    BotActivityList(activities: BotActivity.activities(in: steps))
                } else {
                    ProgressView().controlSize(.small)
                }
            }
        }
        .modifier(BotEntryInset())
        .task(id: isExpanded) {
            if isExpanded { await load() }
        }
    }
}

struct BotActivityList: View {
    @State private var expandedID: Int?
    let activities: [BotActivity]

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ForEach(activities) { activity in
                row(activity)
                if activity.id != activities.last?.id { Divider() }
            }
        }
        .background(AppStyle.surface, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .strokeBorder(AppStyle.line, lineWidth: 1)
        }
    }

    private func row(_ activity: BotActivity) -> some View {
        let isExpanded = expandedID == activity.id
        return VStack(alignment: .leading, spacing: 10) {
            Button { expandedID = isExpanded ? nil : activity.id } label: {
                HStack(spacing: 9) {
                    Image(systemName: activity.symbol)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(AppStyle.inkMuted)
                        .frame(width: 16)
                        .accessibilityHidden(true)
                    Text(verbatim: activity.title)
                        .foregroundStyle(AppStyle.ink)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer(minLength: 8)
                    Text(activity.status)
                        .foregroundStyle(isProblem(activity) ? AppStyle.amber : AppStyle.inkMuted)
                }
                .font(.system(size: 12))
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityValue(isExpanded ? "Expanded" : "Collapsed")
            if isExpanded {
                // Plain text: links in tool output must not be live.
                if !activity.arguments.isEmpty { detail(activity.arguments) }
                if !activity.output.isEmpty { detail(activity.output) }
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
    }

    private func detail(_ text: String) -> some View {
        ScrollView {
            Text(verbatim: text)
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(AppStyle.inkMuted)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .frame(maxHeight: 160)
        .fixedSize(horizontal: false, vertical: true)
    }

    private func isProblem(_ activity: BotActivity) -> Bool {
        switch activity.state {
        case .denied, .failed, .unknown: true
        case .running, .done: false
        }
    }
}

/// Explains a run that ended without a reply.
struct BotProblemRow: View {
    let run: BotRun

    var body: some View {
        Label(text, systemImage: isStopped ? "stop.circle" : "exclamationmark.triangle.fill")
            .font(.system(size: 12))
            .foregroundStyle(isStopped ? AppStyle.inkMuted : AppStyle.amber)
            .fixedSize(horizontal: false, vertical: true)
            .modifier(BotEntryInset())
    }

    private var isStopped: Bool { run.state == .cancelled }

    private var text: String {
        let time = BotFormat.time(run.finishedAt ?? run.queuedAt)
        if isStopped { return "Stopped before replying · \(time)" }
        let reason = run.error.map(BotFormat.problem)
            ?? (run.state == .succeeded ? "Finished without a reply" : "This run did not finish")
        return "\(reason) · \(time)"
    }
}

/// What the bot is doing now, with the tools it has used so far.
struct BotWorkingRow: View {
    let bot: BotSummary
    let run: BotRun
    let steps: [BotStep]
    /// The reply so far.
    let text: String
    let isPaused: Bool

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            BotAvatar(bot: bot)
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 8) {
                    if text.isEmpty || isPaused {
                        if isMoving { ProgressView().controlSize(.small) }
                        Text(status)
                            .font(.system(size: 13))
                            .foregroundStyle(AppStyle.inkMuted)
                    } else {
                        Text(bot.name)
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(AppStyle.ink)
                            .lineLimit(1)
                    }
                }
                .frame(minHeight: 28)
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("bot-working")
                let activities = BotActivity.activities(in: steps)
                if !activities.isEmpty { BotActivityList(activities: activities) }
                if !text.isEmpty {
                    MessageContentView(content: text)
                        // A half-written address must not be clickable.
                        .environment(\.openURL, OpenURLAction { _ in .discarded })
                        .accessibilityElement(children: .contain)
                        .accessibilityIdentifier("bot-live-text")
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(.horizontal, 24)
        .padding(.vertical, 10)
        .frame(maxWidth: 900, alignment: .leading)
        .frame(maxWidth: .infinity)
    }

    private var isMoving: Bool {
        !isPaused && run.state != .waitingApproval
    }

    private var status: String {
        if isPaused { return "All bots are paused. \(bot.name) continues when you resume them." }
        switch run.state {
        case .queued: return "Waiting to start"
        case .waitingApproval: return "Waiting for your approval"
        case .waitingBot: return "Waiting for a teammate to answer"
        default: return steps.contains { $0.message.role == "tool" } ? "Working" : "Thinking"
        }
    }
}
