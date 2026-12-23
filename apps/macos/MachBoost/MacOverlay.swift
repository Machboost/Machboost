import AppKit
import SwiftUI

/// Draws a bot's cursor over every app, and a small panel to pause or stop it.
///
/// The cursor's window lets every click through and never takes the focus.
@MainActor
final class MacOverlay: MacStage {
    private static let cursorSize = NSSize(width: 340, height: 72)
    /// Where the tip of the arrow is in the cursor's window, from its top left.
    static let tip = CGPoint(x: 12, y: 12)
    private static let panelMargin: CGFloat = 28
    private static let frameTime = Duration.milliseconds(16)
    private static let pressTime = Duration.milliseconds(450)
    private static let speed = 1_500.0
    private static let glideTime = 0.25 ... 0.8

    private let look = MacCursorLook()
    private var cursor: NSPanel?
    private var panel: NSPanel?

    func appear(for control: MacControl) {
        disappear()
        look.isPressing = false
        let cursor = Self.window(size: Self.cursorSize)
        cursor.ignoresMouseEvents = true
        cursor.contentView = NSHostingView(rootView: MacCursorView(control: control, look: look))
        cursor.setAccessibilityElement(false)
        self.cursor = cursor

        let hosting = NSHostingView(rootView: MacControlBar(control: control).appControlStyles())
        let panel = Self.window(size: hosting.fittingSize)
        panel.contentView = hosting
        self.panel = panel
        place(panel, on: Self.screen(at: NSEvent.mouseLocation))
        panel.orderFrontRegardless()
    }

    func disappear() {
        for window in [cursor, panel] { window?.close() }
        cursor = nil
        panel = nil
    }

    func glide(to frame: CGRect) async throws {
        guard let cursor else { return }
        let end = Self.cocoa(CGPoint(x: frame.midX, y: frame.midY), mainHeight: Self.mainHeight)
        if let panel, let screen = Self.screen(at: end), panel.screen != screen { place(panel, on: screen) }
        // The first glide starts where the person's own pointer is, because they look there.
        let start = cursor.isVisible ? tipLocation(of: cursor) : NSEvent.mouseLocation
        move(cursor, to: start)
        cursor.orderFrontRegardless()
        let clock = ContinuousClock()
        let began = clock.now
        let isStill = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
        let duration = Self.duration(from: start, to: end)
        while !isStill {
            let progress = (clock.now - began) / .seconds(duration)
            guard progress < 1 else { break }
            move(cursor, to: Self.point(from: start, to: end, progress: progress))
            try await Task.sleep(for: Self.frameTime)
        }
        move(cursor, to: end)
        // Without movement, people still need a moment to see where it is.
        if isStill { try await Task.sleep(for: .seconds(Self.glideTime.lowerBound)) }
        try Task.checkCancellation()
    }

    func press() {
        look.isPressing = true
        Task {
            try? await Task.sleep(for: Self.pressTime)
            look.isPressing = false
        }
    }

    // MARK: Geometry

    static func duration(from start: CGPoint, to end: CGPoint) -> Double {
        min(max(hypot(end.x - start.x, end.y - start.y) / speed, glideTime.lowerBound), glideTime.upperBound)
    }

    /// Leaves slowly, arrives slowly, and bends a little on the way, as a hand would.
    static func point(from start: CGPoint, to end: CGPoint, progress: Double) -> CGPoint {
        let progress = min(max(progress, 0), 1)
        let eased = progress * progress * (3 - 2 * progress)
        let bend = sin(eased * .pi) * 0.08
        let (dx, dy) = (end.x - start.x, end.y - start.y)
        return CGPoint(x: start.x + dx * eased - dy * bend, y: start.y + dy * eased + dx * bend)
    }

    /// Accessibility measures from the top left of the main screen, and AppKit from its
    /// bottom left. This holds on every screen.
    static func cocoa(_ point: CGPoint, mainHeight: CGFloat) -> CGPoint {
        CGPoint(x: point.x, y: mainHeight - point.y)
    }

    private static var mainHeight: CGFloat { NSScreen.screens.first?.frame.height ?? 0 }

    private static func screen(at point: CGPoint) -> NSScreen? {
        NSScreen.screens.first { NSMouseInRect(point, $0.frame, false) } ?? NSScreen.main
    }

    private func move(_ cursor: NSPanel, to point: CGPoint) {
        cursor.setFrameTopLeftPoint(CGPoint(x: point.x - Self.tip.x, y: point.y + Self.tip.y))
    }

    private func tipLocation(of cursor: NSPanel) -> CGPoint {
        CGPoint(x: cursor.frame.minX + Self.tip.x, y: cursor.frame.maxY - Self.tip.y)
    }

    private func place(_ panel: NSPanel, on screen: NSScreen?) {
        guard let area = screen?.visibleFrame else { return }
        panel.setFrameOrigin(CGPoint(x: area.midX - panel.frame.width / 2, y: area.minY + Self.panelMargin))
    }

    private static func window(size: NSSize) -> NSPanel {
        let window = MacOverlayPanel(
            contentRect: NSRect(origin: .zero, size: size), styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered, defer: false
        )
        window.isReleasedWhenClosed = false
        window.isOpaque = false
        window.backgroundColor = .clear
        window.hasShadow = false
        window.hidesOnDeactivate = false
        window.level = .statusBar
        window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        window.isExcludedFromWindowsMenu = true
        window.animationBehavior = .none
        return window
    }
}

private final class MacOverlayPanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}

@MainActor
@Observable
final class MacCursorLook {
    var isPressing = false
}

/// The bot's own cursor, in the color of its face, with a few words on what it is doing.
struct MacCursorView: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let control: MacControl
    let look: MacCursorLook

    var body: some View {
        ZStack(alignment: .topLeading) {
            if let session = control.session {
                let color = BotFace.color(name: session.name, isMain: session.isMain)
                Circle()
                    .strokeBorder(color, lineWidth: 2)
                    .frame(width: 24, height: 24)
                    .scaleEffect(look.isPressing || reduceMotion ? 1 : 0.3)
                    .opacity(look.isPressing ? 0.9 : 0)
                    .animation(reduceMotion ? nil : .easeOut(duration: 0.3), value: look.isPressing)
                    .position(MacOverlay.tip)
                MacCursorArrow()
                    .fill(color)
                    .overlay(MacCursorArrow().stroke(.white, style: StrokeStyle(lineWidth: 1.8, lineJoin: .round)))
                    .frame(width: 19, height: 23)
                    .shadow(color: .black.opacity(0.3), radius: 3, y: 1.5)
                    .offset(x: MacOverlay.tip.x, y: MacOverlay.tip.y)
                HStack(spacing: 6) {
                    BotFace(name: session.name, size: 18, mood: session.pause == nil ? .calm : .asleep, isMain: session.isMain)
                    Text(session.activity ?? session.name)
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(.white)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                .padding(.leading, 4)
                .padding(.trailing, 10)
                .padding(.vertical, 4)
                .background(color, in: Capsule())
                .overlay(Capsule().strokeBorder(.white.opacity(0.35), lineWidth: 1))
                .shadow(color: .black.opacity(0.25), radius: 5, y: 2)
                .offset(x: MacOverlay.tip.x + 18, y: MacOverlay.tip.y + 20)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .accessibilityHidden(true)
    }
}

private struct MacCursorArrow: Shape {
    func path(in rect: CGRect) -> Path {
        var path = Path()
        path.move(to: CGPoint(x: rect.minX, y: rect.minY))
        path.addLine(to: CGPoint(x: rect.minX, y: rect.maxY * 0.86))
        path.addLine(to: CGPoint(x: rect.width * 0.32, y: rect.maxY * 0.66))
        path.addLine(to: CGPoint(x: rect.maxX * 0.92, y: rect.maxY * 0.64))
        path.closeSubpath()
        return path
    }
}

/// Who has the Mac, and how to change that. It floats above every app.
struct MacControlBar: View {
    let control: MacControl

    var body: some View {
        HStack(spacing: 10) {
            if let session = control.session {
                BotFace(name: session.name, size: 30, mood: mood(session), isMain: session.isMain)
                VStack(alignment: .leading, spacing: 1) {
                    Text(title(session))
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(AppStyle.ink)
                    Text(detail(session))
                        .font(.system(size: 11.5))
                        .foregroundStyle(AppStyle.inkMuted)
                }
                .lineLimit(1)
                .truncationMode(.middle)
                .frame(maxWidth: .infinity, alignment: .leading)
                if session.needsApproval {
                    Button("Review") { control.review(session.botID) }
                        .buttonStyle(.appAccent)
                } else if session.pause != nil {
                    Button(session.pause == .notInvited ? "Start" : "Continue", action: control.resume)
                        .buttonStyle(.appAccent)
                } else {
                    Button("Pause", action: control.pause)
                }
                Button(session.pause == .notInvited ? "Not now" : "Stop", action: control.stop)
                    .buttonStyle(.appDestructive)
                    .help("Stop \(session.name). Escape does the same.")
            }
        }
        .padding(.leading, 10)
        .padding(.trailing, 12)
        .frame(width: 460, height: 54)
        .background(AppStyle.surface, in: Capsule())
        .overlay(Capsule().strokeBorder(AppStyle.line, lineWidth: 1))
        .shadow(color: .black.opacity(0.22), radius: 14, y: 5)
        .padding(20)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Bot using your Mac")
        .accessibilityIdentifier("mac-control")
    }

    private func mood(_ session: MacControl.Session) -> BotMood {
        if session.needsApproval || session.pause == .notInvited { return .asking }
        return session.pause == nil ? .thinking : .asleep
    }

    private func title(_ session: MacControl.Session) -> String {
        if session.needsApproval { return "\(session.name) needs your approval" }
        switch session.pause {
        case .notInvited: return "\(session.name) wants to use your Mac"
        case .person: return "\(session.name) is paused"
        case .screenLocked: return "\(session.name) stopped when the screen locked"
        case nil: return "\(session.name) is using your Mac"
        }
    }

    private func detail(_ session: MacControl.Session) -> String {
        if session.needsApproval { return "Its question is in MachBoost." }
        switch session.pause {
        case .notInvited: return "Nothing happens until you press Start."
        case .person: return "You have control now."
        case .screenLocked: return "Continue when you are ready."
        case nil: return session.activity ?? "Thinking. Touch your mouse to pause, or press Escape to stop."
        }
    }
}
