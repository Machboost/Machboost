import SwiftUI

/// A conversation that follows what is being written, until someone scrolls up to read.
struct FollowingScroll<Content: View>: View {
    private static var bottom: String { "conversation-bottom" }
    private static var space: String { "conversation-scroll" }
    /// How far from the end still counts as being there.
    private static var slack: CGFloat { 90 }

    /// Changes whenever something was added.
    let signal: [String]
    /// Changes when the owner sent something, which always goes to the end.
    let jumpSignal: Int
    var bottomIdentifier = ""
    @ViewBuilder let content: Content
    @State private var isAtEnd = true
    @State private var top: CGFloat = 0

    var body: some View {
        GeometryReader { viewport in
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(spacing: 0) {
                        content
                        Color.clear
                            .frame(height: 1)
                            .id(Self.bottom)
                            .accessibilityIdentifier(bottomIdentifier)
                    }
                    // A short conversation starts at the top, like a page.
                    .frame(maxWidth: .infinity, minHeight: viewport.size.height, alignment: .top)
                    .background {
                        GeometryReader { conversation in
                            Color.clear.preference(key: Extent.self, value: conversation.frame(in: .named(Self.space)))
                        }
                    }
                }
                .defaultScrollAnchor(.bottom)
                .coordinateSpace(name: Self.space)
                // Words fade out below the top bar instead of running through its title.
                .clipped()
                .overlay(alignment: .top) {
                    LinearGradient(colors: [AppStyle.canvas, AppStyle.canvas.opacity(0)], startPoint: .top, endPoint: .bottom)
                        .frame(height: 16)
                        .allowsHitTesting(false)
                }
                .onPreferenceChange(Extent.self) { extent in
                    let height = viewport.size.height
                    Task { @MainActor in track(extent, in: height) }
                }
                .overlay(alignment: .bottom) {
                    if !isAtEnd {
                        Button { scroll(proxy) } label: {
                            Image(systemName: "arrow.down")
                                .font(.system(size: 12, weight: .semibold))
                                .foregroundStyle(AppStyle.ink)
                                .frame(width: 32, height: 32)
                                .background(AppStyle.surface, in: Circle())
                                .overlay(Circle().strokeBorder(AppStyle.line, lineWidth: 1))
                                .shadow(color: .black.opacity(0.14), radius: 8, y: 3)
                                .contentShape(Circle())
                        }
                        .buttonStyle(.plain)
                        .padding(.bottom, 10)
                        .accessibilityLabel("Jump to the latest message")
                        .help("Jump to the latest message")
                        .transition(.opacity.combined(with: .scale(scale: 0.9)))
                    }
                }
                .animation(.easeOut(duration: 0.15), value: isAtEnd)
                .onAppear { proxy.scrollTo(Self.bottom, anchor: .bottom) }
                .onChange(of: jumpSignal) { scroll(proxy) }
                .onChange(of: viewport.size) {
                    if isAtEnd { proxy.scrollTo(Self.bottom, anchor: .bottom) }
                }
                .task(id: signal) {
                    // New rows need a moment to take their final height.
                    try? await Task.sleep(for: .milliseconds(80))
                    guard !Task.isCancelled, isAtEnd else { return }
                    proxy.scrollTo(Self.bottom, anchor: .bottom)
                }
            }
        }
    }

    /// Text that is added also moves the end out of sight. Only a conversation that moves
    /// down was scrolled up by someone who wants to read.
    private func track(_ extent: CGRect, in height: CGFloat) {
        let movedDown = extent.minY > top + 1
        top = extent.minY
        let atEnd = extent.maxY <= height + Self.slack || (isAtEnd && !movedDown)
        if isAtEnd != atEnd { isAtEnd = atEnd }
    }

    private func scroll(_ proxy: ScrollViewProxy) {
        isAtEnd = true
        withAnimation(.easeOut(duration: 0.2)) { proxy.scrollTo(Self.bottom, anchor: .bottom) }
    }
}

private struct Extent: PreferenceKey {
    static let defaultValue = CGRect.zero
    static func reduce(value: inout CGRect, nextValue: () -> CGRect) { value = nextValue() }
}
