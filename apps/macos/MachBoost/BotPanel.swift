import MachBoostDaemonClient
import SwiftUI

/// What can be open beside a bot's conversation.
enum BotPanelTab: String, CaseIterable, Identifiable {
    case browser, mac, pages, runs, notes, about

    var id: String { rawValue }

    var title: String {
        switch self {
        case .browser: "Browser"
        case .mac: "Mac"
        case .pages: "Pages"
        case .runs: "Runs"
        case .notes: "Notes"
        case .about: "About"
        }
    }

    var symbol: String {
        switch self {
        case .browser: "globe"
        case .mac: "cursorarrow.rays"
        case .pages: "chart.bar.doc.horizontal"
        case .runs: "clock.arrow.circlepath"
        case .notes: "note.text"
        case .about: "slider.horizontal.3"
        }
    }
}

/// The surface beside a conversation, as large as the person wants it.
struct BotPanel<Page: View>: View {
    let tabs: [BotPanelTab]
    @Binding var tab: BotPanelTab
    let close: () -> Void
    @ViewBuilder let page: (BotPanelTab) -> Page

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                Spacer(minLength: 0)
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 2) { ForEach(tabs) { button($0, showsTitles: true) } }
                    HStack(spacing: 2) { ForEach(tabs) { button($0, showsTitles: false) } }
                }
                .padding(3)
                .background(AppStyle.inset, in: Capsule())
                Spacer(minLength: 0)
            }
            .padding(.leading, 12)
            .padding(.trailing, 40)
            .overlay(alignment: .trailing) {
                Button(action: close) { Image(systemName: "xmark") }
                    .buttonStyle(AppIconButtonStyle())
                    .padding(.trailing, 10)
                    .accessibilityLabel("Close side panel")
                    .help("Close side panel")
            }
            .frame(height: 54)
            page(tab)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .background(AppStyle.surface)
        .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .strokeBorder(AppStyle.line, lineWidth: 1)
        }
        .padding([.trailing, .bottom], 10)
        .padding(.top, 2)
    }

    private func button(_ item: BotPanelTab, showsTitles: Bool) -> some View {
        let isSelected = item == tab
        return Button { tab = item } label: {
            HStack(spacing: 5) {
                Image(systemName: item.symbol).font(.system(size: 11, weight: .medium))
                if isSelected || showsTitles {
                    Text(item.title).font(.system(size: 12, weight: .medium)).lineLimit(1).fixedSize()
                }
            }
            .foregroundStyle(isSelected ? AppStyle.ink : AppStyle.inkMuted)
            .padding(.horizontal, 11)
            .frame(height: 27)
            .background(isSelected ? AppStyle.thumb : .clear, in: Capsule())
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(item.title)
        .help(item.title)
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }
}

/// Splits the window between a conversation and its panel, with a divider to drag.
struct BotSplit<Main: View, Side: View>: View {
    /// Below this width the panel covers the conversation instead of squeezing it.
    private static var sideBySideWidth: CGFloat { 780 }
    private static var minimumMain: CGFloat { 380 }
    private static var minimumSide: CGFloat { 340 }

    @AppStorage("machboost.bots.panelShare") private var share = 0.46
    @State private var dragStart: Double?
    let showsSide: Bool
    @ViewBuilder let main: Main
    @ViewBuilder let side: Side

    var body: some View {
        GeometryReader { geometry in
            let width = geometry.size.width
            let fits = width >= Self.sideBySideWidth
            HStack(spacing: 0) {
                if !showsSide || fits {
                    main.frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                if showsSide {
                    if fits { divider(width: width) }
                    side.frame(width: fits ? sideWidth(in: width) : width)
                }
            }
        }
    }

    private func sideWidth(in width: CGFloat) -> CGFloat {
        min(max(width * share, Self.minimumSide), width - Self.minimumMain)
    }

    private func divider(width: CGFloat) -> some View {
        Capsule()
            .fill(dragStart == nil ? AppStyle.line : AppStyle.inkFaint)
            .frame(width: 3, height: 34)
            .frame(maxHeight: .infinity)
            .frame(width: 10)
            .contentShape(Rectangle())
            .onHover { $0 ? NSCursor.resizeLeftRight.push() : NSCursor.pop() }
            .gesture(
                DragGesture(coordinateSpace: .global)
                    .onChanged { value in
                        let start = dragStart ?? sideWidth(in: width)
                        dragStart = start
                        let wanted = start - value.translation.width
                        share = min(max(wanted, Self.minimumSide), width - Self.minimumMain) / width
                    }
                    .onEnded { _ in dragStart = nil }
            )
            .accessibilityHidden(true)
    }
}
