import AppKit
import SwiftUI
import XCTest
@testable import MachBoost
import MachBoostDaemonClient

final class BotAccessTests: XCTestCase {
    private func tool(_ name: String, server: String = "a", readOnly: Bool?) -> BotTool {
        BotTool(serverID: server, serverName: server.uppercased(), tool: name, description: nil, fingerprint: name, readOnly: readOnly)
    }

    func testAConnectorIsTurnedOnAsAWhole() throws {
        let connectors = BotConnector.grouped([
            tool("get", readOnly: true), tool("add", readOnly: false), tool("other", server: "b", readOnly: nil),
        ])
        XCTAssertEqual(connectors.map(\.name), ["A", "B"])
        let first = connectors[0]
        XCTAssertEqual(first.access(in: []), .off)

        let other = try XCTUnwrap(BotToolAccess.ask.grant(for: connectors[1].tools[0]))
        let on = first.setting(.on, in: [other])
        XCTAssertEqual(on.first { $0.tool == "get" }?.mode, "allow")
        XCTAssertEqual(on.first { $0.tool == "add" }?.mode, "ask")
        XCTAssertTrue(on.contains(other))
        XCTAssertEqual(first.access(in: on), .on)
        XCTAssertEqual(first.access(in: first.setting(.ask, in: on)), .ask)
        XCTAssertEqual(first.setting(.off, in: on), [other])

        // Picked by hand, or offered since: neither is the whole connector.
        XCTAssertEqual(first.access(in: on.filter { $0.tool != "add" }), .custom)
        XCTAssertEqual(first.setting(.custom, in: on), on)
    }

    func testAToolThatMayChangeThingsAlwaysAsks() {
        // An older server does not say, so nothing is assumed to only read.
        let connector = BotConnector.grouped([tool("get", readOnly: nil)])[0]
        XCTAssertEqual(connector.choices, [.off, .ask])
        XCTAssertEqual(connector.setting(.on, in: []).map(\.mode), ["ask"])
    }

    /// The app's switch style once turned every choice in these menus grey.
    @MainActor
    func testEveryChoiceInTheAccessMenusCanBePicked() async throws {
        let choice = ToolChoice(
            label: "Web", selection: BotWebAccess.ask,
            options: [(.off, "Off"), (.ask, "Asks each time"), (.known, "Asks about unknown pages"), (.allow, "Never asks")]
        ) { _ in }
        let web = try await opened(choice.appControlStyles())
        for title in ["Off", "Asks each time", "Asks about unknown pages", "Never asks"] {
            XCTAssertEqual(web[title], true, title)
        }

        let folder = BotFolderMenu(files: .edit, asks: true, setFiles: { _, _ in }, change: {}, remove: {}, stopAsking: {})
        let items = try await opened(folder.appControlStyles())
        for title in ["Change folder…", "Remove folder", "Only read", "Edit and run commands", "Ask before each change"] {
            XCTAssertEqual(items[title], true, title)
        }
    }

    /// Reads which items of a view's first menu work. Menus are built when they open, so this
    /// opens it in an invisible window, and closes it before it is drawn.
    @MainActor
    private func opened(_ view: some View) async throws -> [String: Bool] {
        let size = NSSize(width: 500, height: 60)
        let window = NSWindow(contentRect: NSRect(origin: .zero, size: size), styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.alphaValue = 0.01
        window.contentView = NSHostingView(rootView: view.frame(width: size.width, height: size.height, alignment: .leading))
        window.orderFrontRegardless()
        defer { window.close() }
        try await Task.sleep(for: .milliseconds(300))

        nonisolated(unsafe) var items: [String: Bool] = [:]
        let observer = NotificationCenter.default.addObserver(
            forName: NSMenu.didBeginTrackingNotification, object: nil, queue: nil
        ) { note in
            nonisolated(unsafe) let opened = note.object as? NSMenu
            MainActor.assumeIsolated {
                guard let menu = opened else { return }
                for item in menu.items where !item.isSeparatorItem {
                    items[item.title] = (items[item.title] ?? true) && item.isEnabled
                }
                // Tracking has only just begun, and can be ended from its own loop.
                menu.perform(#selector(NSMenu.cancelTrackingWithoutAnimation), with: nil, afterDelay: 0, inModes: [.eventTracking])
            }
        }
        defer { NotificationCenter.default.removeObserver(observer) }
        let press = try XCTUnwrap(NSEvent.mouseEvent(
            with: .leftMouseDown, location: NSPoint(x: 16, y: size.height / 2), modifierFlags: [],
            timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber,
            context: nil, eventNumber: 0, clickCount: 1, pressure: 1
        ))
        let release = try XCTUnwrap(NSEvent.mouseEvent(
            with: .leftMouseUp, location: press.locationInWindow, modifierFlags: [],
            timestamp: press.timestamp + 0.05, windowNumber: window.windowNumber,
            context: nil, eventNumber: 0, clickCount: 1, pressure: 0
        ))
        // The press waits for its release, so that has to be on its way already.
        NSApp.postEvent(release, atStart: false)
        window.sendEvent(press)
        for _ in 0 ..< 20 where items.isEmpty { try await Task.sleep(for: .milliseconds(50)) }
        return items
    }
}
