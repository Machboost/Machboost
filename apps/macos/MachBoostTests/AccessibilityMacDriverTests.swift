import AppKit
import MachBoostDaemonClient
import SwiftUI
import XCTest
@testable import MachBoost

/// Works a window of the test's own process, which macOS allows without permission.
/// No other app is touched.
@MainActor
final class AccessibilityMacDriverTests: XCTestCase {
    private var driver: AccessibilityMacDriver!
    private var window: NSWindow!
    private var hidden: [NSWindow] = []
    private let appID = Bundle.main.bundleIdentifier ?? ""

    override func setUp() async throws {
        hidden = NSApplication.shared.windows.filter(\.isVisible)
        hidden.forEach { $0.orderOut(nil) }
        // The app answers questions about its own windows on the main thread.
        let main = try XCTUnwrap(DispatchQueue.main as Any as? DispatchSerialQueue)
        driver = AccessibilityMacDriver(queue: main) { _ in true }
        window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 500, height: 420), styleMask: [.titled], backing: .buffered, defer: false
        )
        window.isReleasedWhenClosed = false
        window.title = "Practice"
        window.alphaValue = 0
        window.orderBack(nil)
        // A new window takes a moment to be known by its name, and longer while the app starts.
        for _ in 0 ..< 500 where (try? await driver.read(appID).window) != "Practice" {
            try await Task.sleep(for: .milliseconds(20))
        }
    }

    override func tearDown() async throws {
        window.close()
        hidden.forEach { $0.orderBack(nil) }
    }

    func testWindowIsDescribedWithNumbersAndWithoutPrivateText() async throws {
        let secure = NSSecureTextField(string: "hunter2")
        secure.setAccessibilityLabel("Password")
        let card = NSTextField(string: "4111 1111")
        card.setAccessibilityLabel("Card number")
        let off = NSButton(title: "Later", target: nil, action: nil)
        off.isEnabled = false
        let gone = NSButton(title: "Gone", target: nil, action: nil)
        gone.isHidden = true
        let gift = NSButton(checkboxWithTitle: "Gift wrap", target: nil, action: nil)
        gift.state = .on
        add([NSButton(title: "Save", target: nil, action: nil), field("Name", "Ada"), secure, card, off, gone, gift,
             NSTextField(labelWithString: "Three items left")])
        let page = try await driver.read(appID)

        XCTAssertEqual(page.window, "Practice")
        for line in ["button “Save”", "text field “Name” (now “Ada”", "password field “Password” (for your owner only",
                     "text field “Card number” (for your owner only", "button “Later” (unavailable)",
                     "checkbox “Gift wrap” (on", "Three items left"] {
            XCTAssertTrue(page.text.contains(line), "\(line) is missing from:\n\(page.text)")
        }
        for secret in ["hunter2", "4111", "Gone"] { XCTAssertFalse(page.text.contains(secret), page.text) }
        XCTAssertEqual(Set(page.elements.values.filter(\.isProtected).map(\.name)), ["Password", "Card number"])
        XCTAssertFalse(page.elements.values.contains { $0.name == "Later" })
    }

    /// macOS makes a button of every part of a menu's label: the picture, the text, and the arrow.
    func testAMenuInTheMessageBoxIsOneButton() async throws {
        add([NSHostingView(rootView: BotFolderMenu(
            files: .edit, asks: true, setFiles: { _, _ in }, change: {}, remove: {}, stopAsking: {}
        ))])
        try await Task.sleep(for: .milliseconds(300))
        let page = try await driver.read(appID)
        XCTAssertEqual(page.elements.values.filter { $0.name == "Folder access" }.count, 1, page.text)
    }

    func testButtonIsPressedOnce() async throws {
        let target = Target()
        add([NSButton(title: "Save", target: target, action: #selector(Target.act))])
        let (save, _) = try await find("Save")
        let frame = try await driver.frame(of: save)
        XCTAssertGreaterThan(frame.width, 10)
        try await driver.press(save)
        XCTAssertEqual(target.count, 1)
    }

    func testAgreementDoesNotCoverAnythingThatHasChanged() async throws {
        let target = Target()
        let button = NSButton(title: "Save", target: target, action: #selector(Target.act))
        add([button])
        let (save, _) = try await find("Save")
        button.title = "Delete all"
        await assertRefused { try await self.driver.press(save) }
        button.title = "Save"
        window.title = "Another window"
        await assertRefused { try await self.driver.press(save) }
        window.title = "Practice"
        // Numbers from an earlier reading are never reused.
        _ = try await driver.read(appID)
        await assertRefused { try await self.driver.press(save) }
        let (fresh, _) = try await find("Save")
        button.removeFromSuperview()
        await assertRefused { try await self.driver.press(fresh) }
        XCTAssertEqual(target.count, 0)
    }

    func testTextIsTypedExactly() async throws {
        let scroll = NSTextView.scrollableTextView()
        let note = try XCTUnwrap(scroll.documentView as? NSTextView)
        note.string = "Milk"
        note.setAccessibilityLabel("Note")
        let name = field("Name", "Ada")
        add([name, scroll])

        let (nameTarget, _) = try await find("Name")
        let first = try await driver.type("Grace & Co “é” 👋", into: nameTarget, replacing: true)
        XCTAssertNil(first)
        XCTAssertEqual(name.stringValue, "Grace & Co “é” 👋")
        let (noteTarget, _) = try await find("Note")
        let second = try await driver.type("\nEggs", into: noteTarget, replacing: false)
        XCTAssertNil(second)
        XCTAssertEqual(note.string, "Milk\nEggs")
        _ = try await driver.type("Tea", into: noteTarget, replacing: true)
        XCTAssertEqual(note.string, "Tea")
    }

    func testPrivateFieldsRefuseEvenAnExactRequest() async throws {
        let secure = NSSecureTextField(string: "")
        secure.setAccessibilityLabel("Password")
        add([secure])
        let (target, _) = try await find("Password")
        await assertRefused { _ = try await self.driver.type("stolen", into: target, replacing: true) }
        await assertRefused { try await self.driver.press(target) }
        XCTAssertEqual(secure.stringValue, "")
    }

    func testLongListsScrollAndStayWithinTheLimits() async throws {
        let scroll = NSScrollView()
        let table = NSTableView()
        let rows = Rows(count: 20_000)
        table.addTableColumn(NSTableColumn(identifier: .init("name")))
        table.dataSource = rows
        table.delegate = rows
        scroll.documentView = table
        scroll.hasVerticalScroller = true
        add([scroll])
        table.reloadData()
        let clock = ContinuousClock()
        let started = clock.now
        let page = try await driver.read(appID)
        print("LISTTIME \(clock.now - started) \(page.elements.count) elements \(page.text.count) characters")
        XCTAssertLessThan(clock.now - started, .seconds(5))
        XCTAssertLessThan(page.text.count, 14_000)
        XCTAssertLessThanOrEqual(page.elements.count, 250)
        XCTAssertTrue(page.text.contains("row “Item 0”"), page.text)
        XCTAssertFalse(page.text.contains("Item 900"))

        try await driver.scroll(appID, target: nil, up: false)
        try await Task.sleep(for: .milliseconds(300))
        // One page on, with a little left in sight to keep the place.
        XCTAssertGreaterThan(scroll.contentView.bounds.minY, 100)
        XCTAssertLessThan(scroll.contentView.bounds.minY, 200)
        let (row, _) = try await find(first: "row")
        try await driver.press(row)
        XCTAssertGreaterThan(table.selectedRow, 0)
    }

    func testMenusAreListedAndTheMacsOwnMenuIsOutOfReach() async throws {
        let target = Target()
        let file = NSMenuItem(title: "Practice", action: nil, keyEquivalent: "")
        let menu = NSMenu(title: "Practice")
        menu.autoenablesItems = false
        for title in ["Make Tea…", "Services"] {
            menu.addItem(withTitle: title, action: #selector(Target.act), keyEquivalent: "").target = target
        }
        file.submenu = menu
        let bar = try XCTUnwrap(NSApplication.shared.mainMenu)
        bar.addItem(file)
        defer { bar.removeItem(file) }
        let listed = try await driver.choose(["Practice"], in: appID, window: nil)
        XCTAssertEqual(listed, "“Practice” has: Make Tea….")
        let chosen = try await driver.choose(["practice", "Make Tea..."], in: appID, window: "Practice")
        XCTAssertNil(chosen)
        for _ in 0 ..< 100 where target.count == 0 { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertEqual(target.count, 1)
        await assertRefused { _ = try await self.driver.choose(["Apple"], in: self.appID, window: nil) }
        await assertRefused { _ = try await self.driver.choose(["Practice", "Make Tea"], in: self.appID, window: "Elsewhere") }
    }

    func testBlockedAppsAreNotEvenRead() async throws {
        let strict = AccessibilityMacDriver()
        for app in [appID, "com.apple.Terminal"] {
            await assertRefused { _ = try await strict.read(app) }
        }
        XCTAssertFalse(MacAppCatalog.apps().contains { MacAppRules.isBlocked($0.id) })
        XCTAssertNil(MacAppCatalog.app(at: URL(filePath: "/System/Applications/Utilities/Terminal.app")))
        XCTAssertNotNil(MacAppCatalog.app(at: URL(filePath: "/System/Applications/TextEdit.app")))
    }

    func testNamesOfPrivateThings() {
        for name in ["Password", "Pass code", "PIN", "Card number", "CVC", "Security Code", "One-time code", "Recovery key", "SSN"] {
            XCTAssertTrue(MacAppRules.isPrivate(name), name)
        }
        for name in ["Passenger", "Pinned", "Search", "Spinning", "Code review", "Encoding"] {
            XCTAssertFalse(MacAppRules.isPrivate(name), name)
        }
    }

    func testKeysAreFoundOnThisKeyboard() {
        XCTAssertEqual(MacKeyboard.code(for: "return"), 36)
        XCTAssertNotNil(MacKeyboard.code(for: "s"))
        XCTAssertNil(MacKeyboard.code(for: "nonsense"))
    }

    // MARK: Helpers

    private func add(_ views: [NSView]) {
        let content = window.contentView!
        for (index, view) in views.enumerated() {
            let isTall = view is NSScrollView
            view.frame = NSRect(x: 20, y: 20 + CGFloat(index) * 40, width: 400, height: isTall ? 200 : 26)
            content.addSubview(view)
        }
        content.layoutSubtreeIfNeeded()
    }

    private func field(_ name: String, _ value: String) -> NSTextField {
        let field = NSTextField(string: value)
        field.setAccessibilityLabel(name)
        return field
    }

    private func find(_ name: String? = nil, first role: String? = nil) async throws -> (MacTarget, BotMacElement) {
        let page = try await driver.read(appID)
        let match = page.elements.sorted { Int($0.key)! < Int($1.key)! }
            .last { ($0.value.name == name || name == nil) && ($0.value.role == role || role == nil) }
        let found = try XCTUnwrap(match, page.text)
        let expect = BotMacAction.Expectation(window: page.window, role: found.value.role, name: found.value.name)
        return (MacTarget(appID: appID, ref: Int(found.key)!, expect: expect), found.value)
    }

    private func assertRefused(_ action: () async throws -> Void, line: UInt = #line) async {
        do {
            try await action()
            XCTFail("This should have been refused.", line: line)
        } catch {
            XCTAssertTrue(error is MacProblem, "\(error)", line: line)
        }
    }
}

@MainActor
private final class Target: NSObject {
    private(set) var count = 0
    @objc func act() { count += 1 }
}

@MainActor
private final class Rows: NSObject, NSTableViewDataSource, NSTableViewDelegate {
    let count: Int
    init(count: Int) { self.count = count }
    func numberOfRows(in tableView: NSTableView) -> Int { count }
    func tableView(_ tableView: NSTableView, viewFor column: NSTableColumn?, row: Int) -> NSView? {
        NSTextField(labelWithString: "Item \(row)")
    }
}
