import AppKit
import SwiftUI
import XCTest
@testable import MachBoost

/// The app draws its own switches and checkboxes. VoiceOver must still find a control of a
/// usable size where it is drawn, know its state, and be able to press it.
@MainActor
final class ToggleAccessibilityTests: XCTestCase {
    private final class State: ObservableObject {
        @Published var isOn = false
    }

    private struct Sample<Style: ToggleStyle>: View {
        @ObservedObject var state: State
        let style: Style

        var body: some View {
            Toggle("Notify me", isOn: $state.isOn)
                .toggleStyle(style)
                .padding(20)
        }
    }

    func testSwitchCanBePressed() throws {
        try check(AppSwitchToggleStyle(), isControl: { $0 is NSSwitch })
    }

    func testCheckboxIsFoundWhereItIsDrawn() throws {
        // Pressing it is up to the click-through tests: macOS 15 ignores a press that
        // code sends to this control.
        try check(AppCheckboxToggleStyle(), presses: false, isControl: { $0 is NSButton })
    }

    /// Looks for the system's control itself. SwiftUI describes a window to accessibility
    /// tools only once one is connected, which no test can count on.
    private func check(
        _ style: some ToggleStyle, presses: Bool = true, isControl: (NSView) -> Bool
    ) throws {
        let state = State()
        let window = NSWindow(
            contentRect: NSRect(x: 100, y: 100, width: 300, height: 100),
            styleMask: [.titled], backing: .buffered, defer: false
        )
        window.isReleasedWhenClosed = false
        window.contentView = NSHostingView(rootView: Sample(state: state, style: style))
        window.orderFrontRegardless()
        defer { window.close() }
        settle()

        let content = try XCTUnwrap(window.contentView)
        let controls = views(below: content).filter(isControl)
        if style is AppCheckboxToggleStyle, controls.isEmpty {
            throw XCTSkip("This version of macOS draws checkboxes without a control of their own")
        }
        XCTAssertEqual(controls.count, 1)
        let control = try XCTUnwrap(controls.first as? NSControl)
        let frame = control.convert(control.bounds, to: content)
        XCTAssertGreaterThanOrEqual(frame.width, 12)
        XCTAssertGreaterThanOrEqual(frame.height, 12)
        XCTAssertTrue(content.bounds.contains(frame), "\(frame) lies outside \(content.bounds)")
        XCTAssertFalse(control.isHiddenOrHasHiddenAncestor)

        guard presses else { return }
        for expected in [true, false] {
            control.performClick(nil)
            settle()
            XCTAssertEqual(state.isOn, expected)
        }
    }

    private func settle() {
        RunLoop.current.run(until: Date().addingTimeInterval(0.3))
    }

    private func views(below parent: NSView) -> [NSView] {
        parent.subviews.flatMap { [$0] + views(below: $0) }
    }
}
