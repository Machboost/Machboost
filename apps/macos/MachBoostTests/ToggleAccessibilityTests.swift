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
        try check(AppSwitchToggleStyle(), subrole: .switch)
    }

    func testCheckboxCanBePressed() throws {
        try check(AppCheckboxToggleStyle(), subrole: nil)
    }

    private func check(_ style: some ToggleStyle, subrole: NSAccessibility.Subrole?) throws {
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

        let controls = elements(below: try XCTUnwrap(window.contentView)).filter {
            $0.accessibilityRole() == .checkBox
        }
        XCTAssertEqual(controls.count, 1, "one control, not a drawn and a system one")
        let control = try XCTUnwrap(controls.first)
        if let subrole { XCTAssertEqual(control.accessibilitySubrole(), subrole) }

        let frame = control.accessibilityFrame()
        XCTAssertGreaterThanOrEqual(frame.width, 12)
        XCTAssertGreaterThanOrEqual(frame.height, 12)
        XCTAssertTrue(window.frame.contains(frame), "\(frame) lies outside \(window.frame)")

        for expected in [true, false] {
            XCTAssertTrue(control.accessibilityPerformPress())
            settle()
            XCTAssertEqual(state.isOn, expected)
        }
    }

    private func settle() {
        RunLoop.current.run(until: Date().addingTimeInterval(0.3))
    }

    private func elements(below parent: Any) -> [any NSAccessibilityProtocol] {
        let children = (parent as? any NSAccessibilityProtocol)?.accessibilityChildren() ?? []
        return children.flatMap { child -> [any NSAccessibilityProtocol] in
            let own = (child as? any NSAccessibilityProtocol).map { [$0] } ?? []
            return own + elements(below: child)
        }
    }
}
