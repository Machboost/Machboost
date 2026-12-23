import MachBoostDaemonClient
import SwiftUI

/// A bot's conversation in the sidebar, with where it stands and what is new.
struct BotSidebarRow: View {
    @State private var isHovered = false
    let bot: BotSummary
    let latestReply: BotMessage?
    let isUnread: Bool
    let isPaused: Bool
    let isSelected: Bool
    let open: () -> Void

    var body: some View {
        Button(action: open) {
            HStack(spacing: 10) {
                BotAvatar(bot: bot, size: 30, status: status.color)
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text(bot.name)
                            .font(.system(size: 13, weight: isUnread ? .semibold : .medium))
                            .foregroundStyle(AppStyle.ink)
                            .lineLimit(1)
                        Spacer(minLength: 0)
                        if let latestReply, !status.needsAnswer {
                            Text(RelativeAge.text(Date(timeIntervalSince1970: latestReply.createdAt)))
                                .font(.system(size: 10.5).monospacedDigit())
                                .foregroundStyle(AppStyle.inkFaint)
                                .fixedSize()
                        }
                    }
                    HStack(spacing: 6) {
                        Text(preview)
                            .font(.system(size: 11))
                            .foregroundStyle(status.needsAnswer ? AppStyle.amber : AppStyle.inkMuted)
                            .lineLimit(1)
                        Spacer(minLength: 0)
                        if status.needsAnswer {
                            Image(systemName: "hand.raised.fill")
                                .font(.system(size: 10))
                                .foregroundStyle(AppStyle.amber)
                        }
                        if isUnread {
                            Circle().fill(AppStyle.coral).frame(width: 7, height: 7)
                        }
                    }
                }
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
            .background(
                isSelected ? AppStyle.inset : isHovered ? AppStyle.hover.opacity(0.6) : Color.clear,
                in: RoundedRectangle(cornerRadius: 10, style: .continuous)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { isHovered = $0 }
        .accessibilityLabel(bot.name)
        .accessibilityValue(isUnread ? "\(status.title), new reply" : status.title)
        .accessibilityAddTraits(isSelected ? .isSelected : [])
        .accessibilityIdentifier("sidebar-bot-\(bot.name)")
        .help(status.title)
    }

    private var status: BotPresence { BotPresence(bot: bot, isPaused: isPaused) }

    private var preview: String {
        switch status {
        case .needsAnswer, .working, .problem: return status.title
        case .ready, .paused: break
        }
        guard let latestReply else { return "Say hello" }
        return latestReply.content.split(whereSeparator: \.isNewline).first.map(String.init) ?? ""
    }
}

/// Where a bot stands, for its status dot.
enum BotPresence: Equatable {
    case ready, working, needsAnswer, problem, paused

    init(bot: BotSummary, isPaused: Bool) {
        let run = bot.status.lastRun
        switch run?.state {
        case .waitingApproval: self = .needsAnswer
        case _ where isPaused: self = .paused
        case .queued, .running, .waitingBot: self = .working
        case .failed, .budgetExceeded, .interrupted: self = .problem
        case .succeeded, .cancelled, nil: self = bot.status.disabledReason == nil ? .ready : .problem
        }
    }

    var title: String {
        switch self {
        case .ready: "Ready"
        case .working: "Working"
        case .needsAnswer: "Needs your approval"
        case .problem: "Last run did not finish"
        case .paused: "Paused"
        }
    }

    var color: Color {
        switch self {
        case .ready: AppStyle.green
        case .working: AppStyle.coral
        case .needsAnswer: AppStyle.amber
        case .problem: AppStyle.red
        case .paused: AppStyle.inkFaint
        }
    }

    var needsAnswer: Bool { self == .needsAnswer }
}

enum RelativeAge {
    static func text(_ date: Date) -> String {
        let seconds = max(0, Date.now.timeIntervalSince(date))
        switch seconds {
        case ..<60: return "now"
        case ..<3_600: return "\(Int(seconds / 60))m"
        case ..<86_400: return "\(Int(seconds / 3_600))h"
        case ..<604_800: return "\(Int(seconds / 86_400))d"
        default: return date.formatted(.dateTime.month(.abbreviated).day())
        }
    }
}
