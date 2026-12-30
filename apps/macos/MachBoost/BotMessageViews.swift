import AppKit
import MachBoostDaemonClient
import SwiftUI

/// Lets a view wrap at a maximum width without stretching to it, as a frame would.
struct WidthLimit: Layout {
    let maximum: CGFloat

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout Void) -> CGSize {
        subviews.first?.sizeThatFits(limited(proposal)) ?? .zero
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout Void) {
        subviews.first?.place(at: bounds.origin, proposal: ProposedViewSize(bounds.size))
    }

    private func limited(_ proposal: ProposedViewSize) -> ProposedViewSize {
        ProposedViewSize(width: min(proposal.width ?? maximum, maximum), height: proposal.height)
    }
}

/// Shapes one message to its words, on the side of whoever said it.
struct MessageBubble<Content: View>: View {
    enum Side { case owner, bot, peer }

    private var maximumWidth: CGFloat { side == .bot ? BotColumn.maximumWidth : 620 }
    private static var corner: CGFloat { 17 }
    private static var joinedCorner: CGFloat { 6 }

    let side: Side
    var joinsAbove = false
    var joinsBelow = false
    @ViewBuilder let content: Content

    var body: some View {
        WidthLimit(maximum: maximumWidth) {
            if side == .bot {
                // An answer is a page to read, in chats and with bots alike.
                content
            } else {
                content
                    .environment(\.messageFillsWidth, false)
                    .foregroundStyle(AppStyle.ink)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .background(side == .owner ? AppStyle.ownBubble : AppStyle.inset.opacity(0.6), in: shape)
            }
        }
    }

    /// Messages in a row from one sender read as one block.
    private var shape: UnevenRoundedRectangle {
        let above = joinsAbove ? Self.joinedCorner : Self.corner
        let below = joinsBelow ? Self.joinedCorner : Self.corner
        return side == .owner
            ? UnevenRoundedRectangle(
                topLeadingRadius: Self.corner, bottomLeadingRadius: Self.corner,
                bottomTrailingRadius: below, topTrailingRadius: above, style: .continuous
            )
            : UnevenRoundedRectangle(
                topLeadingRadius: above, bottomLeadingRadius: below,
                bottomTrailingRadius: Self.corner, topTrailingRadius: Self.corner, style: .continuous
            )
    }
}

/// Fades controls out until someone points at what they belong to. They are never fully
/// clear, because that would also hide them from VoiceOver and the keyboard.
struct ShownOnHover: ViewModifier {
    private static let restingOpacity = 0.02
    let isHovered: Bool

    func body(content: Content) -> some View {
        content
            .opacity(isHovered ? 1 : Self.restingOpacity)
            .animation(.easeOut(duration: 0.12), value: isHovered)
    }
}

/// Keeps every entry of a conversation in one centered column.
struct BotColumn: ViewModifier {
    static let maximumWidth: CGFloat = 780
    var isTrailing = false

    func body(content: Content) -> some View {
        content
            .frame(maxWidth: Self.maximumWidth, alignment: isTrailing ? .trailing : .leading)
            .padding(.horizontal, 20)
            .frame(maxWidth: .infinity)
    }
}

struct BotMessageRow: View {
    /// Longer messages from the owner, such as shared pages, start folded.
    private static let foldedLength = 900

    @State private var isUnfolded = false
    @State private var isHovered = false
    let bot: BotSummary
    let message: BotMessage
    /// The teammate a peer message was written to, if known.
    let recipient: String?
    var joinsAbove = false
    var joinsBelow = false
    let openLink: (URL) -> Void

    var body: some View {
        HStack(alignment: .bottom, spacing: 6) {
            if isOwn {
                Spacer(minLength: 48)
                details
            }
            VStack(alignment: .leading, spacing: 5) {
                if message.role == .peer, !joinsAbove { peerLabel }
                bubble
            }
            if !isOwn {
                details
                Spacer(minLength: 48)
            }
        }
        .modifier(BotColumn(isTrailing: isOwn))
        .padding(.top, joinsAbove ? 3 : 12)
        .contentShape(Rectangle())
        .onHover { isHovered = $0 }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("bot-message-\(message.role.rawValue)")
        .contextMenu { Button("Copy", action: copy) }
    }

    private var isOwn: Bool { message.role == .user }

    /// Kept out of the way until someone points at the message.
    private var details: some View {
        HStack(spacing: 4) {
            Text(BotFormat.time(message.createdAt))
                .font(.system(size: 10.5).monospacedDigit())
                .foregroundStyle(AppStyle.inkFaint)
            Button(action: copy) { Image(systemName: "doc.on.doc").font(.system(size: 11)) }
                .buttonStyle(AppIconButtonStyle())
                .accessibilityLabel("Copy message")
                .help("Copy message")
        }
        .fixedSize()
        .modifier(ShownOnHover(isHovered: isHovered))
    }

    private var peerLabel: some View {
        HStack(spacing: 6) {
            BotFace(name: message.sender, size: 18)
            Text(message.sender)
                .font(.system(size: 11.5, weight: .semibold))
                .foregroundStyle(AppStyle.ink)
            Text("to \(recipient ?? (message.sender == bot.name ? "a teammate" : bot.name))")
                .font(.system(size: 11.5))
                .foregroundStyle(AppStyle.inkMuted)
        }
        .lineLimit(1)
    }

    private var isFolded: Bool {
        message.role != .bot && message.content.count > Self.foldedLength && !isUnfolded
    }

    private var bubble: some View {
        MessageBubble(
            side: isOwn ? .owner : message.role == .peer ? .peer : .bot,
            joinsAbove: joinsAbove, joinsBelow: joinsBelow
        ) {
            VStack(alignment: .leading, spacing: 8) {
                MessageContentView(
                    content: isFolded ? message.content.prefix(Self.foldedLength) + "…" : message.content
                )
                .tint(AppStyle.accent)
                .environment(\.openURL, OpenURLAction { url in
                    openLink(url)
                    return .handled
                })
                if isFolded {
                    Button("Show whole message") { isUnfolded = true }
                        .controlSize(.small)
                }
            }
        }
    }

    private func copy() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(message.content, forType: .string)
    }
}

/// Opens a new day in a conversation.
struct BotDayLabel: View {
    let date: Date

    var body: some View {
        Text("\(day) \(date.formatted(date: .omitted, time: .shortened))")
            .font(.system(size: 11, weight: .medium))
            .foregroundStyle(AppStyle.inkFaint)
            .frame(maxWidth: .infinity)
            .padding(.top, 22)
            .padding(.bottom, 4)
    }

    private var day: String {
        if Calendar.current.isDateInToday(date) { return "Today" }
        if Calendar.current.isDateInYesterday(date) { return "Yesterday" }
        return date.formatted(.dateTime.weekday(.abbreviated).month(.abbreviated).day())
    }
}

/// Lines conversation entries up with the messages around them.
struct BotEntryInset: ViewModifier {
    func body(content: Content) -> some View {
        content
            .modifier(BotColumn())
            .padding(.top, 12)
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
                    Text(BotFormat.count(run.toolCalls, "step"))
                    Image(systemName: "chevron.right")
                        .font(.system(size: 8.5, weight: .semibold))
                        .foregroundStyle(AppStyle.inkFaint)
                        .rotationEffect(.degrees(isExpanded ? 90 : 0))
                }
                .font(.system(size: 13.5))
                .contentShape(Rectangle())
            }
            .buttonStyle(QuietLineStyle())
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
    private static let maximumWidth: CGFloat = 620
    @State private var expandedID: Int?
    let activities: [BotActivity]

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ForEach(activities) { activity in
                row(activity)
                if activity.id != activities.last?.id { Divider() }
            }
        }
        .background(AppStyle.inset.opacity(0.6), in: RoundedRectangle(cornerRadius: 13, style: .continuous))
        .frame(maxWidth: Self.maximumWidth)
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
                    mark(activity)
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

    @ViewBuilder
    private func mark(_ activity: BotActivity) -> some View {
        switch activity.state {
        case .running:
            ProgressView().controlSize(.mini).accessibilityLabel(activity.status)
        case .done:
            Image(systemName: "checkmark")
                .font(.system(size: 9, weight: .bold))
                .foregroundStyle(AppStyle.green)
                .accessibilityLabel(activity.status)
        case .denied, .failed, .unknown:
            Text(activity.status).foregroundStyle(AppStyle.amber)
        }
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
        VStack(alignment: .leading, spacing: 8) {
            let activities = BotActivity.activities(in: steps)
            if !activities.isEmpty { BotActivityList(activities: activities) }
            if !text.isEmpty {
                MessageBubble(side: .bot) {
                    MessageContentView(content: text)
                        // A half-written address must not be clickable.
                        .environment(\.openURL, OpenURLAction { _ in .discarded })
                }
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("bot-live-text")
            }
            HStack(spacing: 8) {
                BotFace(name: bot.name, size: 22, mood: isMoving ? .thinking : isPaused ? .asleep : .asking)
                if text.isEmpty || isPaused {
                    Text(status)
                        .font(.system(size: 12))
                        .foregroundStyle(AppStyle.inkMuted)
                }
            }
            .accessibilityElement(children: .combine)
            .accessibilityLabel(status)
            .accessibilityIdentifier("bot-working")
        }
        .modifier(BotEntryInset())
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
