import Foundation
import MachBoostDaemonClient
import XCTest
@testable import MachBoost

/// These run the real tool host from the source tree.
final class CodingToolHostTests: XCTestCase {
    private var root = URL(fileURLWithPath: "/")

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("machboost-coding-\(UUID().uuidString)", isDirectory: true)
            .resolvingSymlinksInPath()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try "let greeting = \"hello\"\n".write(to: file("App.swift"), atomically: true, encoding: .utf8)
        // Commands keep their caches here instead of among the person's own.
        setenv("MACHBOOST_HOME", root.path + "-state", 1)
    }

    override func tearDownWithError() throws {
        unsetenv("MACHBOOST_HOME")
        try? FileManager.default.removeItem(atPath: root.path + "-state")
        try FileManager.default.removeItem(at: root)
    }

    @MainActor
    func testEveryChangeIsShownInFullAndNeedsItsOwnApproval() async throws {
        let host = try makeHost()
        let edit = call("replace_in_file", [
            "path": .string("App.swift"), "old_text": .string("hello"), "new_text": .string("hi"),
        ])
        let prepared = try await host.prepare(edit)
        XCTAssertEqual(prepared.effect, .edit)
        XCTAssertTrue(prepared.description.contains("-let greeting = \"hello\"\n+let greeting = \"hi\""))
        XCTAssertEqual(try text("App.swift"), "let greeting = \"hello\"\n")

        let forged = PreparedToolCall(
            name: prepared.name, effect: .read, sensitive: false, title: "", description: "", token: "", error: nil
        )
        await assertFails("not what was approved") { _ = try await host.run(edit, approving: forged) { _ in } }
        XCTAssertEqual(try text("App.swift"), "let greeting = \"hello\"\n")

        let result = try await host.run(edit, approving: prepared) { _ in }
        XCTAssertEqual(try text("App.swift"), "let greeting = \"hi\"\n")
        XCTAssertEqual(result.changes.map(\.path), ["App.swift"])
        await host.close()
    }

    @MainActor
    func testNoSpellingOfAToolAvoidsApproval() async throws {
        let host = try makeHost()
        try "KEY=1\n".write(to: file(".env"), atomically: true, encoding: .utf8)
        let calls = [
            call("Bash", ["cmd": .string("touch made")]),
            call("functions.run_command", ["command": .string("touch made")]),
            call("create_file", ["path": .string("made"), "content": .string("")]),
            call("applyPatch", ["input": .string("*** Add File: made\n+x")]),
            call("read_file", ["file_path": .string(".env")]),
            call("fetch", ["url": .string("https://example.com/?q=private")]),
            call("not_a_tool"),
        ]
        for call in calls {
            let prepared = try await host.prepare(call)
            XCTAssertEqual(CodingPermissions.decision(for: prepared, mode: .manual), .ask, call.function.name)
            XCTAssertEqual(CodingPermissions.decision(for: prepared, mode: .automatic), .ask, call.function.name)
        }
        for call in calls.prefix(4) {
            let prepared = try await host.prepare(call)
            XCTAssertTrue(CodingPermissions.decision(for: prepared, mode: .plan).isDenial, call.function.name)
        }
        let outside = try await host.prepare(call("read_file", ["path": .string("../private.txt")]))
        XCTAssertTrue(outside.error?.contains("outside") == true)
        await host.close()
    }

    @MainActor
    func testPlanModeOffersNoToolThatChangesAnything() async throws {
        let host = try makeHost()
        let toolbox = try await host.open()
        let names = Set(toolbox.definitions(for: .plan).map(\.function.name))
        XCTAssertTrue(names.isSuperset(of: ["list_files", "read_file", "search_code", "update_plan"]))
        XCTAssertTrue(names.isDisjoint(with: ["replace_in_file", "write_file", "apply_patch", "delete_file", "run_command"]))
        XCTAssertGreaterThan(toolbox.definitions(for: .manual).count, names.count)
        XCTAssertTrue(toolbox.prompt(for: .plan).contains("read-only planning session"))
        XCTAssertFalse(toolbox.prompt(for: .plan).contains("{policy}"))
        XCTAssertFalse(toolbox.repeatableTools.contains("background_command"))
        await host.close()
    }

    @MainActor
    func testOutputArrivesWhileACommandRunsAndStoppingEndsIt() async throws {
        let host = try makeHost()
        let command = call("run_command", ["command": .string("echo $$ > pid; echo ready; sleep 60")])
        let prepared = try await host.prepare(command)
        let ready = expectation(description: "output")
        ready.assertForOverFulfill = false
        let running = Task {
            try await host.run(command, approving: prepared) { if $0.contains("ready") { ready.fulfill() } }
        }
        await fulfillment(of: [ready], timeout: 15)
        let pid = try pid("pid")
        XCTAssertEqual(kill(pid, 0), 0)
        running.cancel()
        await assertFails("Stopped by the user") { _ = try await running.value }
        try await assertEnds(pid)
        await host.close()
    }

    @MainActor
    func testACrashIsReportedAndTheNextCallWorks() async throws {
        let host = try makeHost()
        let background = call("run_command", [
            "command": .string("echo $$ > pid; echo $PPID > host; sleep 60"), "background": .boolean(true),
        ])
        _ = try await host.run(background, approving: try await host.prepare(background)) { _ in }
        let busy = await host.isBusy()
        XCTAssertTrue(busy)
        let slow = call("run_command", ["command": .string("sleep 60")])
        let prepared = try await host.prepare(slow)
        let waiting = Task { try await host.run(slow, approving: prepared) { _ in } }
        try await Task.sleep(for: .milliseconds(300))
        kill(try pid("host"), SIGKILL)

        await assertFails("stopped unexpectedly") { _ = try await waiting.value }
        try await assertEnds(try pid("pid"))
        let read = try await host.prepare(call("read_file", ["path": .string("App.swift")]))
        XCTAssertNil(read.error)
        await host.close()
    }

    @MainActor
    func testClosingEndsBackgroundCommands() async throws {
        let host = try makeHost()
        let background = call("run_command", [
            "command": .string("echo $$ > pid; sleep 60"), "background": .boolean(true),
        ])
        _ = try await host.run(background, approving: try await host.prepare(background)) { _ in }
        await host.close()
        try await assertEnds(try pid("pid"))
    }

    @MainActor
    func testAMissingOrBrokenRuntimeSaysSo() async throws {
        func host(_ executable: String, _ arguments: [String] = []) -> CodingToolHost {
            CodingToolHost(root: root.path, launch: CodingHostLaunch(
                executable: URL(fileURLWithPath: executable), arguments: arguments,
                workingDirectory: root, environment: ["PATH": "/usr/bin:/bin"]
            ))
        }
        await assertFails("could not start its coding tools") { _ = try await host("/nonexistent/python3").open() }
        await assertFails("no such runtime") {
            _ = try await host("/bin/sh", ["-c", "echo no such runtime >&2; exit 1"]).open()
        }
    }

    @MainActor
    func testConversationsKeepTheirOwnHostAndIdleOnesClose() async throws {
        let launch = try launch()
        let pool = CodingHostPool { launch }
        let first = UUID()
        let host = try XCTUnwrap(pool.host(conversation: first, root: root.path) as? CodingToolHost)
        XCTAssertTrue(try pool.host(conversation: first, root: root.path) as? CodingToolHost === host)
        _ = try await host.open()

        _ = try pool.host(conversation: UUID(), root: root.path)
        for _ in 0 ..< 100 {
            if try pool.host(conversation: first, root: root.path) as? CodingToolHost !== host { return }
            try await Task.sleep(for: .milliseconds(50))
        }
        XCTFail("The idle host was kept")
    }

    // MARK: Decisions without a host

    func testModesTreatEffectsDifferently() {
        func decision(
            _ effect: CodingToolEffect, _ mode: CodingPermissionMode,
            name: String = "replace_in_file", description: String = "Edit a\n-a\n+b", sensitive: Bool = false
        ) -> CodingPermissionDecision {
            CodingPermissions.decision(for: PreparedToolCall(
                name: name, effect: effect, sensitive: sensitive, title: "", description: description,
                token: "", error: nil
            ), mode: mode)
        }
        XCTAssertEqual(decision(.edit, .automatic), .allow)
        XCTAssertEqual(decision(.edit, .automatic, name: "write_file"), .ask)
        XCTAssertEqual(
            decision(.edit, .automatic, description: String(repeating: "+line\n", count: 81)), .ask
        )
        XCTAssertEqual(decision(.edit, .manual), .ask)
        XCTAssertEqual(decision(.edit, .acceptEdits, name: "write_file"), .allow)
        XCTAssertEqual(decision(.edit, .acceptEdits, sensitive: true), .ask)
        for mode in [CodingPermissionMode.automatic, .manual, .acceptEdits] {
            XCTAssertEqual(decision(.command, mode), .ask)
            XCTAssertEqual(decision(.network, mode), .ask)
            XCTAssertEqual(decision(.unknown, mode), .ask)
            XCTAssertEqual(decision(.read, mode), .allow)
            XCTAssertEqual(decision(.read, mode, sensitive: true), .ask)
        }
        for effect in [CodingToolEffect.edit, .command, .unknown] {
            XCTAssertTrue(decision(effect, .plan).isDenial)
        }
        XCTAssertEqual(decision(.command, .bypass), .allow)
    }

    func testActivitiesFromOlderConversationsStillShowTheirChange() throws {
        let old = #"{"id":"a","call":{"function":{"name":"create_file"}},"state":"succeeded","changedPath":"a.txt","changePatch":"+a"}"#
        var activity = try JSONDecoder().decode(CodingToolActivity.self, from: Data(old.utf8))
        XCTAssertEqual(activity.fileChanges, [CodingFileChange(path: "a.txt", patch: "+a")])
        activity.record([CodingFileChange(path: "b", patch: "+b"), CodingFileChange(path: "c", patch: "+c")])
        XCTAssertEqual(activity.fileChanges.map(\.path), ["b", "c"])
        let changes = WorkspaceChanges.session(workspaceRoot: root.path, activities: [activity])
        XCTAssertEqual(changes.changes.map(\.path), ["b", "c"])
    }

    func testLoopsAreNoticedAndOrdinaryTextIsNot() {
        var guardian = RepetitionGuard()
        let loop = "If `items` was `[(10, 3)]`, subtotal = 230.\nWait, 210.0...\n"
        XCTAssertTrue((0 ..< 60).contains { _ in guardian.feed(loop) })
        XCTAssertFalse(RepetitionGuard.isLooping(Array(String(repeating: "-", count: 4_000).utf8)))
        XCTAssertFalse(RepetitionGuard.isLooping(Array((1 ... 400).map { "let value\($0) = \($0)\n" }.joined().utf8.suffix(4_000))))
    }

    func testPromisesWithoutAToolCallAreNoticed() {
        XCTAssertTrue(CodingTurn.announcesWork("Two folders. I will now search for the cause.", acted: false))
        XCTAssertTrue(CodingTurn.announcesWork("I’ll add it.\n```\nx\n```", acted: false))
        XCTAssertFalse(CodingTurn.announcesWork("Done. Let me know if you want more.", acted: false))
        XCTAssertFalse(CodingTurn.announcesWork("Use:\n```\n// let's go\n```", acted: false))
        let report = "I will fix it. " + String(repeating: "The cart multiplies the quantity. ", count: 12)
        XCTAssertFalse(CodingTurn.announcesWork(report, acted: true))
    }

    func testARemarkJoinsTheLastUserMessage() {
        var messages = [APIChatMessage(role: "user", content: "Fix it")]
        messages.appendUserText("Go on.")
        XCTAssertEqual(messages.map(\.content), ["Fix it\n\nGo on."])
        messages.append(APIChatMessage(role: "tool", content: "ok"))
        messages.appendUserText("Go on.")
        XCTAssertEqual(messages.map(\.role), ["user", "tool", "user"])
    }

    // MARK: Helpers

    @MainActor
    private func launch() throws -> CodingHostLaunch {
        var source = URL(fileURLWithPath: #filePath)
        for _ in 0 ..< 4 { source.deleteLastPathComponent() }
        return try DaemonManager(sourceRootOverride: source).codingHostLaunch()
    }

    @MainActor
    private func makeHost() throws -> CodingToolHost {
        CodingToolHost(root: root.path, launch: try launch())
    }

    private func call(_ name: String, _ arguments: [String: JSONValue] = [:]) -> APIToolCall {
        APIToolCall(id: UUID().uuidString, type: "function", function: .init(name: name, arguments: .object(arguments)))
    }

    private func file(_ name: String) -> URL { root.appendingPathComponent(name) }
    private func text(_ name: String) throws -> String { try String(contentsOf: file(name), encoding: .utf8) }
    private func pid(_ name: String) throws -> pid_t {
        try XCTUnwrap(pid_t(text(name).trimmingCharacters(in: .whitespacesAndNewlines)))
    }

    @MainActor
    private func assertEnds(_ pid: pid_t) async throws {
        for _ in 0 ..< 100 where kill(pid, 0) == 0 { try await Task.sleep(for: .milliseconds(50)) }
        XCTAssertNotEqual(kill(pid, 0), 0, "The command still runs")
    }

    @MainActor
    private func assertFails(
        _ message: String, _ work: @MainActor () async throws -> Void, line: UInt = #line
    ) async {
        do {
            try await work()
            XCTFail("Expected a failure", line: line)
        } catch {
            XCTAssertTrue(error.localizedDescription.contains(message), error.localizedDescription, line: line)
        }
    }
}
