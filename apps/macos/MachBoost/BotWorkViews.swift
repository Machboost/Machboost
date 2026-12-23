import MachBoostDaemonClient
import SwiftUI

/// A page a bot made, right where it was made in the conversation.
struct BotPageCard: View {
    @State private var isHovered = false
    let page: BotPage
    let open: () -> Void

    var body: some View {
        Button(action: open) {
            HStack(spacing: 12) {
                Image(systemName: "chart.bar.doc.horizontal")
                    .font(.system(size: 16, weight: .medium))
                    .foregroundStyle(AppStyle.accent)
                    .frame(width: 38, height: 38)
                    .background(AppStyle.brand.opacity(0.14), in: RoundedRectangle(cornerRadius: 11, style: .continuous))
                VStack(alignment: .leading, spacing: 2) {
                    Text(page.title)
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(AppStyle.ink)
                        .lineLimit(1)
                    Text(page.version > 1 ? "Interactive page · version \(page.version)" : "Interactive page")
                        .font(.system(size: 11.5))
                        .foregroundStyle(AppStyle.inkMuted)
                }
                Spacer(minLength: 12)
                Image(systemName: "arrow.up.right")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(AppStyle.inkMuted)
            }
            .padding(10)
            .frame(maxWidth: 380)
            .background(isHovered ? AppStyle.hover : AppStyle.inset, in: RoundedRectangle(cornerRadius: 17, style: .continuous))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { isHovered = $0 }
        .accessibilityLabel("Open page \(page.title)")
        .accessibilityIdentifier("bot-page-card")
    }
}

/// What the main bot did to another bot, with the way back.
struct BotChangeRow: View {
    let change: BotChange
    /// Nil once the bot is gone.
    let open: (() -> Void)?
    let undo: () -> Void

    var body: some View {
        HStack(spacing: 10) {
            BotFace(name: change.botName, size: 28, mood: change.action == "deleted" ? .asleep : .calm)
            VStack(alignment: .leading, spacing: 1) {
                Text(change.botName)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(AppStyle.ink)
                    .lineLimit(1)
                Text(summary)
                    .font(.system(size: 11.5))
                    .foregroundStyle(AppStyle.inkMuted)
            }
            Spacer(minLength: 12)
            if change.canUndo { Button("Undo", action: undo).buttonStyle(.appGhost) }
            if let open { Button("Open", action: open) }
        }
        .controlSize(.small)
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .frame(maxWidth: 380)
        .background(AppStyle.inset, in: RoundedRectangle(cornerRadius: 17, style: .continuous))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("bot-change")
    }

    private var summary: String {
        switch change.action {
        case "created": "New bot"
        case "changed": "Changed"
        case "access": "Access changed"
        case "deleted": "Deleted"
        default: change.action.capitalized
        }
    }
}

/// Every page a bot made, and the one being looked at.
struct BotPagesView: View {
    @Environment(AppState.self) private var appState
    let bot: BotSummary
    @Binding var openPageID: String?

    private var pages: [BotPage] { appState.bots.pages[bot.id] ?? [] }

    var body: some View {
        if let page = pages.first(where: { $0.id == openPageID }), let crew = appState.api as? any MachBoostBotCrewAPI {
            BotPageView(
                page: page,
                api: crew,
                shareEndpoint: appState.pageShareEndpoint,
                changed: refresh,
                close: { openPageID = nil }
            )
            .id(page.id)
        } else if pages.isEmpty {
            VStack(spacing: 12) {
                Image(systemName: "chart.bar.doc.horizontal")
                    .font(.system(size: 26, weight: .light))
                    .foregroundStyle(AppStyle.inkFaint)
                Text("Ask \(bot.name) for a dashboard, a chart, or a small tool. It opens here.")
                    .font(.system(size: 13))
                    .foregroundStyle(AppStyle.inkMuted)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 260)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else {
            ScrollView {
                VStack(alignment: .leading, spacing: 8) {
                    ForEach(pages) { page in BotPageCard(page: page) { openPageID = page.id } }
                }
                .padding(16)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    private func refresh() {
        Task { await appState.bots.refreshWork(botID: bot.id, using: appState.api) }
    }
}
