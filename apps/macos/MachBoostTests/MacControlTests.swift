import AppKit
import MachBoostDaemonClient
import SwiftUI
import XCTest
@testable import MachBoost

/// Checks when a bot may use the Mac, with a pretend person and pretend apps.
@MainActor
final class MacControlTests: XCTestCase {
    private var driver: FakeMacDriver!
    private var watch: FakeMacWatch!
    private var stage: FakeMacStage!
    private var permission: FakeMacPermission!
    private var control: MacControl!

    override func setUp() async throws {
        driver = FakeMacDriver()
        watch = FakeMacWatch()
        stage = FakeMacStage()
        permission = FakeMacPermission()
        control = MacControl(
            driver: driver, permission: permission, watch: watch, stage: stage,
            timing: .init(
                quiet: 0.05, quietLimit: 0.4, watch: .milliseconds(5), refresh: .milliseconds(20),
                settleStep: .milliseconds(5), settleLimit: .milliseconds(20), grace: 0
            )
        )
        control.update(bots: [Self.bot("a"), Self.bot("b")], approvals: [])
        control.invite("a")
    }

    // MARK: Working

    func testCursorArrivesBeforeTheButtonIsPressed() async throws {
        stage.glide = .milliseconds(30)
        let outcome = await control.perform(Self.press())

        XCTAssertEqual(outcome.status, .done, outcome.message)
        XCTAssertEqual(outcome.page?.window, "All iCloud")
        XCTAssertEqual(stage.events, ["appear", "glide 10,20", "press"])
        let log = await driver.log
        XCTAssertEqual(log.first, "press 1")
        XCTAssertEqual(control.session?.botID, "a")
        XCTAssertNil(control.session?.activity)
    }

    func testEveryKindOfActionReachesTheApp() async throws {
        let expect = Self.expect
        let actions: [(BotMacAction, String)] = [
            (Self.action(.open, window: "Two"), "open com.apple.Notes Two"),
            (Self.action(.type, ref: 1, expect: expect, text: "Milk", replace: true), "type Milk true"),
            (Self.action(.menu, path: ["File", "New"]), "menu File>New"),
            (Self.action(.keys, key: "s", modifiers: ["command"]), "keys command+s"),
            (Self.action(.scroll, direction: "up"), "scroll true"),
        ]
        for (action, expected) in actions {
            let outcome = await control.perform(action)
            XCTAssertEqual(outcome.status, .done, outcome.message)
            let log = await driver.log
            XCTAssertTrue(log.contains(expected), "\(log)")
        }
        XCTAssertTrue(stage.events.contains("glide 100,10"), "The cursor goes to the menu.")
        let still = await control.perform(Self.action(.wait, seconds: 0))
        XCTAssertEqual(still.message, "The window did not change.")
    }

    func testProblemsAreExplainedWithTheWindowAsItIs() async throws {
        await driver.fail(with: .changed)
        let outcome = await control.perform(Self.press())
        XCTAssertEqual(outcome.status, .error)
        XCTAssertTrue(outcome.message.contains("changed"))
        XCTAssertNotNil(outcome.page)
        XCTAssertFalse(stage.events.contains("press"))
    }

    // MARK: Who may start

    func testNothingStartsWithoutThePersonsGo() async throws {
        let outcome = await control.perform(Self.press(bot: "b"))
        XCTAssertEqual(outcome.status, .held)
        XCTAssertEqual(control.session?.pause, .notInvited)
        XCTAssertEqual(control.heldBots.sorted(), ["a", "b"])
        await assertNothingDone()

        control.resume()
        XCTAssertEqual(control.heldBots, ["a"])
        let again = await control.perform(Self.press(bot: "b"))
        XCTAssertEqual(again.status, .done)
    }

    func testSpokenWordsHaltAndResumeButNeverStart() async throws {
        XCTAssertFalse(MacVoiceCommand.stop.perform(on: control), "Without a session it is a message")
        _ = await control.perform(Self.press())

        MacVoiceCommand.holdEarly("Stop by the", on: control)
        XCTAssertNil(control.session?.pause)
        MacVoiceCommand.holdEarly("Pause", on: control)
        XCTAssertEqual(control.session?.pause, .person)
        XCTAssertTrue(MacVoiceCommand.continue.perform(on: control))
        XCTAssertNil(control.session?.pause)
        XCTAssertTrue(MacVoiceCommand.stop.perform(on: control))
        XCTAssertNil(control.session)

        _ = await control.perform(Self.press(bot: "b"))
        XCTAssertEqual(control.session?.pause, .notInvited)
        XCTAssertFalse(MacVoiceCommand.continue.perform(on: control))
        XCTAssertEqual(control.session?.pause, .notInvited, "Only a click lets an uninvited bot begin")
    }

    func testOnlyASingleWordIsASpokenCommand() {
        XCTAssertEqual(MacVoiceCommand(" Stop."), .stop)
        XCTAssertEqual(MacVoiceCommand("Continue!"), .continue)
        for words in ["", "stop by the store", "yes", "approve", "allow", "go ahead"] {
            XCTAssertNil(MacVoiceCommand(words), words)
        }
    }

    func testAnInvitationIsForOneSession() async throws {
        _ = await control.perform(Self.press())
        control.update(bots: [Self.bot("a", isActive: false), Self.bot("b")], approvals: [])
        XCTAssertNil(control.session)
        XCTAssertEqual(stage.events.last, "disappear")
        let outcome = await control.perform(Self.press())
        XCTAssertEqual(outcome.status, .held)
        XCTAssertEqual(control.session?.pause, .notInvited)
    }

    func testOneBotAtATime() async throws {
        _ = await control.perform(Self.press())
        control.invite("b")
        let outcome = await control.perform(Self.press(bot: "b"))
        XCTAssertEqual(outcome.status, .held)
        XCTAssertEqual(control.heldBots, ["b"])
        XCTAssertEqual(control.session?.botID, "a")
    }

    func testNothingHappensWithoutPermission() async throws {
        permission.isGranted = false
        let outcome = await control.perform(Self.press())
        XCTAssertEqual(outcome.status, .error)
        XCTAssertTrue(outcome.message.contains("press Allow"))
        XCTAssertNil(control.session)
        XCTAssertEqual(permission.opened, 0)
        await assertNothingDone()
    }

    func testAnAppOpensWithoutPermissionButIsNotRead() async throws {
        permission.isGranted = false
        control.invite("a")
        let outcome = await control.perform(BotMacAction(id: "1", botID: "a", kind: .open, app: "com.apple.Notes"))
        XCTAssertEqual(outcome.status, .done)
        XCTAssertNil(outcome.page)
        XCTAssertTrue(outcome.message.contains("It is open now"))
        let log = await driver.log
        XCTAssertEqual(log, ["launch com.apple.Notes"])
    }

    func testBlockedAppsAreRefusedWhateverTheServerSays() async throws {
        let own = try XCTUnwrap(Bundle.main.bundleIdentifier)
        for app in ["com.apple.Terminal", "com.1password.1password", "com.apple.systempreferences", "io.machboost.MachBoost", own] {
            for kind in [BotMacAction.Kind.read, .open, .keys] {
                let outcome = await control.perform(Self.action(kind, app: app, key: "return"))
                XCTAssertEqual(outcome.status, .error, app)
            }
        }
        await assertNothingDone()
    }

    // MARK: Stepping in

    func testTouchingTheMouseStopsTheCursorBeforeItActs() async throws {
        stage.glide = .seconds(5)
        let work = Task { await control.perform(Self.press()) }
        try await until { self.stage.events.contains("glide 10,20") }
        watch.touch()
        let outcome = await work.value

        XCTAssertEqual(outcome.status, .held)
        XCTAssertEqual(control.session?.pause, .person)
        XCTAssertEqual(control.heldBots.sorted(), ["a", "b"])
        await assertNothingDone()

        stage.glide = .zero
        control.resume()
        let again = await control.perform(Self.press())
        XCTAssertEqual(again.status, .done)
    }

    func testUsingTheMacBetweenActionsPausesToo() async throws {
        _ = await control.perform(Self.press())
        watch.touch()
        try await until { self.control.session?.pause == .person }
        let outcome = await control.perform(Self.press())
        XCTAssertEqual(outcome.status, .held)
    }

    func testUsingMachBoostItselfDoesNotPause() async throws {
        watch.isInMachBoost = true
        _ = await control.perform(Self.press())
        watch.touch()
        try await Task.sleep(for: .milliseconds(40))
        XCTAssertNil(control.session?.pause)
    }

    func testWaitsForThePersonToLetGoOfTheMouse() async throws {
        watch.touch()
        let started = Date.now
        let outcome = await control.perform(Self.press())
        XCTAssertEqual(outcome.status, .done)
        XCTAssertGreaterThan(Date.now.timeIntervalSince(started), 0.04)

        control.pause()
        control.resume()
        watch.isBusy = true
        let busy = await control.perform(Self.press())
        XCTAssertEqual(busy.status, .held)
        XCTAssertEqual(control.session?.pause, .person)
    }

    func testAnsweringAnApprovalIsNotSteppingIn() async throws {
        _ = await control.perform(Self.press())
        watch.touch()
        try await until { self.control.session?.pause == .person }
        control.update(bots: [Self.bot("a")], approvals: [Self.approval(bot: "a")])
        XCTAssertNil(control.session?.pause)
        XCTAssertEqual(control.session?.needsApproval, true)
        watch.touch()
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertNil(control.session?.pause)
        control.update(bots: [Self.bot("a")], approvals: [])
        let outcome = await control.perform(Self.press())
        XCTAssertEqual(outcome.status, .done)
    }

    func testEscapeAndStopEndTheRun() async throws {
        var cancelled: [String] = []
        control.cancelRun = { cancelled.append($0) }
        stage.glide = .seconds(5)
        let work = Task { await control.perform(Self.press()) }
        try await until { self.stage.events.contains("glide 10,20") }
        watch.onEscape?()
        let outcome = await work.value

        XCTAssertEqual(outcome.status, .error)
        XCTAssertNil(control.session)
        XCTAssertNil(watch.onEscape)
        try await until { cancelled == ["a"] }
        // What the server had already sent is refused, until the person asks again.
        let late = await control.perform(Self.press())
        XCTAssertEqual(late.status, .error)
        await assertNothingDone()
        control.invite("a")
        let asked = await control.perform(Self.press())
        XCTAssertEqual(asked.status, .done)
    }

    func testNothingRunsWhileTheScreenIsLocked() async throws {
        watch.isScreenLocked = true
        let outcome = await control.perform(Self.press())
        XCTAssertEqual(outcome.status, .held)
        XCTAssertEqual(control.session?.pause, .screenLocked)
        control.resume()
        XCTAssertEqual(control.session?.pause, .screenLocked)
        await assertNothingDone()

        watch.isScreenLocked = false
        control.resume()
        let after = await control.perform(Self.press())
        XCTAssertEqual(after.status, .done)
        watch.isScreenLocked = true
        try await until { self.control.session?.pause == .screenLocked }
    }

    func testTurningAccessOffEndsTheSession() async throws {
        _ = await control.perform(Self.press())
        control.update(bots: [Self.bot("b")], approvals: [])
        XCTAssertNil(control.session)
    }

    func testAsksTheServerForNewsWhileWorking() async throws {
        var asked = 0
        control.refresh = { asked += 1 }
        _ = await control.perform(Self.press())
        try await until { asked > 1 }
    }

    // MARK: What people see

    func testApprovalsShowEverythingTheyCover() throws {
        let typed = try XCTUnwrap(BotMacRequest(Self.call("mac_type", [
            "app": .string("Notes"), "window": .string("All\u{202E}"), "control": .string("text area “Note”"),
            "text": .string("Milk\nEggs"), "replaces": .boolean(true),
        ])))
        XCTAssertEqual(typed.action, "type in Notes")
        XCTAssertEqual(typed.details.map(\.label), ["App", "Window", "Field", "Replace with"])
        XCTAssertEqual(typed.details[1].text, "All\\u{202e}")
        XCTAssertEqual(typed.details[3].text, "Milk\nEggs")
        let keys = BotMacRequest(Self.call("mac_keys", ["app": .string("Notes"), "keys": .string("shift+command+s")]))
        XCTAssertEqual(keys?.details.last?.text, "Shift-Command-S")
        let open = BotMacRequest(Self.call("mac_open", ["app": .string("Mail"), "adds": .string("com.apple.mail")]))
        XCTAssertTrue(open?.warning?.contains("still asks") == true)
        let alone = BotMacRequest(Self.call("mac_open", [
            "app": .string("Mail"), "adds": .string("com.apple.mail"), "acts": .boolean(true),
        ]))
        XCTAssertTrue(alone?.warning?.contains("without asking") == true)
        // Something this cannot show is never presented as if it were complete.
        XCTAssertNil(BotMacRequest(Self.call("mac_press", [
            "app": .string("Notes"), "control": .string("button"), "extra": .string("surprise"),
        ])))
        XCTAssertNil(BotMacRequest(Self.call("mac_press", ["app": .string("Notes")], server: "connector")))
    }

    func testOlderServersAreNeverSentTheNewSettings() throws {
        let old = String(decoding: try JSONEncoder().encode(BotDraft(name: "A")), as: UTF8.self)
        XCTAssertFalse(old.contains("mac"))
        let new = BotDraft(name: "A", mac: .ask, macApps: [BotMacApp(id: "com.apple.Notes", name: "Notes")])
        let sent = String(decoding: try JSONEncoder().encode(new), as: UTF8.self)
        XCTAssertTrue(sent.contains(#""mac_apps":[{"#), sent)
        XCTAssertFalse(BotSettings().supportsMac)
    }

    func testCursorPathStartsAndEndsWhereItShouldAndBends() {
        let start = CGPoint(x: 0, y: 0), end = CGPoint(x: 1_000, y: 0)
        XCTAssertEqual(MacOverlay.point(from: start, to: end, progress: 0), start)
        let last = MacOverlay.point(from: start, to: end, progress: 1)
        XCTAssertEqual(last.x, end.x, accuracy: 0.01)
        XCTAssertEqual(last.y, end.y, accuracy: 0.01)
        XCTAssertGreaterThan(MacOverlay.point(from: start, to: end, progress: 0.5).y, 20)
        XCTAssertEqual(MacOverlay.duration(from: start, to: CGPoint(x: 1, y: 1)), 0.25)
        XCTAssertEqual(MacOverlay.duration(from: start, to: CGPoint(x: 90_000, y: 1)), 0.8)
        // A screen to the left of and above the main one.
        XCTAssertEqual(MacOverlay.cocoa(CGPoint(x: -500, y: -100), mainHeight: 900), CGPoint(x: -500, y: 1_000))
    }

    func testDrawsTheCursorAndItsControls() async throws {
        guard let folder = ProcessInfo.processInfo.environment["MACHBOOST_MAC_PICTURES"] else {
            throw XCTSkip("Set MACHBOOST_MAC_PICTURES to a folder to see them.")
        }
        stage.glide = .seconds(60)
        let states: [(String, () async throws -> Void)] = [
            ("start", { _ = await self.control.perform(Self.press(bot: "b")) }),
            ("working", {
                self.control.resume()
                Task { await self.control.perform(Self.press(bot: "b")) }
                try await self.until { self.control.session?.activity != nil }
            }),
            ("paused", { self.control.pause() }),
            ("approval", { self.control.update(bots: [Self.bot("b")], approvals: [Self.approval(bot: "b")]) }),
        ]
        for (state, reach) in states {
            try await reach()
            for (name, scheme) in [("light", ColorScheme.light), ("dark", .dark)] {
                let view = VStack(alignment: .leading, spacing: 0) {
                    MacCursorView(control: control, look: MacCursorLook()).frame(width: 340, height: 72)
                    MacControlBar(control: control).appControlStyles()
                }
                .background(scheme == .dark ? Color(white: 0.25) : Color(white: 0.85))
                .environment(\.colorScheme, scheme)
                let hosting = NSHostingView(rootView: view)
                hosting.appearance = NSAppearance(named: scheme == .dark ? .darkAqua : .aqua)
                hosting.frame = NSRect(origin: .zero, size: hosting.fittingSize)
                hosting.layoutSubtreeIfNeeded()
                let bitmap = try XCTUnwrap(hosting.bitmapImageRepForCachingDisplay(in: hosting.bounds))
                hosting.cacheDisplay(in: hosting.bounds, to: bitmap)
                try bitmap.representation(using: .png, properties: [:])?
                    .write(to: URL(filePath: folder).appending(path: "\(state)-\(name).png"))
            }
        }
    }

    // MARK: Helpers

    private static let expect = BotMacAction.Expectation(window: "All iCloud", role: "button", name: "New Note")

    private static func action(
        _ kind: BotMacAction.Kind, bot: String = "a", app: String = "com.apple.Notes", window: String? = nil,
        ref: Int? = nil, expect: BotMacAction.Expectation? = nil, text: String? = nil, replace: Bool? = nil,
        path: [String]? = nil, key: String? = nil, modifiers: [String]? = nil, direction: String? = nil,
        seconds: Int? = nil
    ) -> BotMacAction {
        BotMacAction(
            id: UUID().uuidString, botID: bot, kind: kind, app: app, window: window, ref: ref, expect: expect,
            text: text, replace: replace, path: path, key: key, modifiers: modifiers, direction: direction,
            seconds: seconds
        )
    }

    private static func press(bot: String = "a") -> BotMacAction { action(.press, bot: bot, ref: 1, expect: expect) }

    private static func bot(_ id: String, isActive: Bool = true) -> BotSummary {
        BotSummary(
            id: id, name: "Bot \(id)", instructions: "", model: "m", enabled: true, schedule: BotSchedule(),
            grants: [], fileRoot: nil,
            budget: BotBudget(
                maxSteps: 1, maxToolCalls: 1, maxTokensPerStep: 1, maxTokensPerRun: 1, maxTokensPerDay: 1, maxActiveSeconds: 1
            ),
            status: BotStatus(lastRun: BotRun(
                id: "run_\(id)", botID: id, trigger: "message", state: isActive ? .running : .succeeded, queuedAt: 0
            )),
            mac: .ask
        )
    }

    private static func call(_ tool: String, _ arguments: [String: JSONValue], server: String = "mac", bot: String = "a") -> BotApproval.Call {
        BotApproval.Call(botID: bot, serverID: server, tool: tool, arguments: .object(arguments), summary: "Wants to")
    }

    private static func approval(bot: String) -> BotApproval {
        BotApproval(
            id: "approval", runID: "run_\(bot)", callHash: "", expiresAt: 0, call: call("mac_press", [:])
        )
    }

    private func until(_ condition: @MainActor () -> Bool, line: UInt = #line) async throws {
        for _ in 0 ..< 400 {
            if condition() { return }
            try await Task.sleep(for: .milliseconds(5))
        }
        XCTFail("This never happened.", line: line)
    }

    private func assertNothingDone(line: UInt = #line) async {
        let log = await driver.log
        XCTAssertEqual(log, [], line: line)
    }
}

private actor FakeMacDriver: MacDriver {
    private(set) var log: [String] = []
    private var problem: MacProblem?

    func fail(with problem: MacProblem) { self.problem = problem }

    func apps() -> [BotMacScreen.ListedApp] { [] }
    func launch(_ appID: String) { log.append("launch \(appID)") }
    func open(_ appID: String, window: String?) { log.append("open \(appID) \(window ?? "")") }
    func read(_ appID: String) -> BotMacScreen {
        BotMacScreen(
            app: appID, name: "Notes", window: "All iCloud", text: "[1] button “New Note”",
            elements: ["1": BotMacElement(role: "button", name: "New Note", kind: "button")]
        )
    }
    func frame(of target: MacTarget) throws -> CGRect {
        if let problem { throw problem }
        return CGRect(x: 0, y: 0, width: 20, height: 40)
    }
    func frame(ofMenu name: String, in appID: String) -> CGRect { CGRect(x: 90, y: 0, width: 20, height: 20) }
    func press(_ target: MacTarget) { log.append("press \(target.ref)") }
    func type(_ text: String, into target: MacTarget, replacing: Bool) -> String? {
        log.append("type \(text) \(replacing)")
        return nil
    }
    func choose(_ path: [String], in appID: String, window: String?) -> String? {
        log.append("menu \(path.joined(separator: ">"))")
        return nil
    }
    func press(_ shortcut: MacShortcut, in appID: String, window: String?) {
        log.append("keys \((shortcut.modifiers + [shortcut.key]).joined(separator: "+"))")
    }
    func scroll(_ appID: String, target: MacTarget?, up: Bool) { log.append("scroll \(up)") }
}

@MainActor
private final class FakeMacWatch: MacWatch {
    private var touched = Date.distantPast
    var isBusy = false
    var isScreenLocked = false
    var isInMachBoost = false
    var onEscape: (() -> Void)?
    var secondsSinceInput: TimeInterval { isBusy ? 0 : Date.now.timeIntervalSince(touched) }
    func touch() { touched = .now }
}

@MainActor
private final class FakeMacStage: MacStage {
    private(set) var events: [String] = []
    var glide = Duration.zero

    func appear(for control: MacControl) { events.append("appear") }
    func glide(to frame: CGRect) async throws {
        events.append("glide \(Int(frame.midX)),\(Int(frame.midY))")
        try await Task.sleep(for: glide)
    }
    func press() { events.append("press") }
    func disappear() { events.append("disappear") }
}

@MainActor
private final class FakeMacPermission: MacPermission {
    var isGranted = true
    private(set) var opened = 0
    func openSettings() { opened += 1 }
}
