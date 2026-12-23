import MachBoostDaemonClient
import XCTest
@testable import MachBoost

/// The sandbox as the app sees it, with the real tool host behind it.
@MainActor
final class CodingSandboxTests: XCTestCase {
    private var folder: URL!
    private var root: URL!

    override func setUpWithError() throws {
        folder = URL(fileURLWithPath: "/private/tmp/machboost-test-\(UUID().uuidString.prefix(8))")
        root = folder.appending(path: "project")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try "canary".write(to: folder.appending(path: "secret"), atomically: true, encoding: .utf8)
    }

    override func tearDownWithError() throws {
        try FileManager.default.removeItem(at: folder)
    }

    private func makeHost() throws -> CodingToolHost {
        let source = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        var launch = try DaemonManager(sourceRootOverride: source).codingHostLaunch()
        var environment = launch.environment
        environment["MACHBOOST_HOME"] = folder.appending(path: "state").path
        launch = CodingHostLaunch(
            executable: launch.executable, arguments: launch.arguments,
            workingDirectory: launch.workingDirectory, environment: environment
        )
        return CodingToolHost(root: root.path, launch: launch)
    }

    private func run(_ command: String, on host: CodingToolHost) async throws -> String {
        let call = APIToolCall(
            id: "1", type: "function",
            function: .init(name: "run_command", arguments: .object(["command": .string(command)]))
        )
        return try await host.run(call, approving: try await host.prepare(call)) { _ in }.content
    }

    func testACommandIsConfinedUntilThePersonAllowsOneThing() async throws {
        let host = try makeHost()
        let toolbox = try await host.open()
        XCTAssertTrue(toolbox.sandbox.active)
        XCTAssertTrue(toolbox.prompt(for: .manual).contains("sandbox"))
        let read = "cat \(folder.path)/secret"
        do {
            _ = try await run(read, on: host)
            XCTFail("the command must be refused")
        } catch let CodingToolHostError.blocked(message, blocked) {
            XCTAssertFalse(message.contains("canary"))
            let access = try XCTUnwrap(blocked.first)
            XCTAssertEqual(access.kind, "read")
            XCTAssertTrue(access.allowable)
            _ = try await host.allow(access, scope: .once)
            let output = try await run(read, on: host)
            XCTAssertTrue(output.contains("canary"))
            let status = try await host.allow(access, scope: .project)
            XCTAssertEqual(status.allowed, [access.title])
            let cleared = try await host.forgetSandboxAccess()
            XCTAssertEqual(cleared.allowed, [])
        }
        let off = try await host.setSandbox(active: false)
        XCTAssertFalse(off.active)
        let output = try await run(read, on: host)
        XCTAssertTrue(output.contains("canary"))
        await host.close()
    }

    func testRunningWithoutTheSandboxIsChosenForOneProject() throws {
        let name = "machboost-test-\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: name))
        defer { defaults.removePersistentDomain(forName: name) }
        let choices = CodingSandboxChoices(defaults: defaults)
        XCTAssertTrue(choices.isConfined("/a"))
        choices.setConfined(false, "/a")
        XCTAssertFalse(choices.isConfined("/a"))
        XCTAssertTrue(choices.isConfined("/a/b"))
        choices.setConfined(true, "/a")
        XCTAssertTrue(choices.isConfined("/a"))
    }

    func testLookingAtChangesStartsNothingTheRepositoryNames() throws {
        let flag = folder.appending(path: "ran")
        func git(_ arguments: [String], confined: Bool) throws -> String {
            let process = Process()
            let output = Pipe()
            process.executableURL = confined ? ConfinedGit.executable : URL(fileURLWithPath: "/usr/bin/git")
            let all = ["-C", root.path] + arguments
            process.arguments = confined ? ConfinedGit.arguments(all) : all
            process.standardOutput = output
            process.standardError = Pipe()
            try process.run()
            process.waitUntilExit()
            return String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        }
        _ = try git(["init", "-q"], confined: false)
        try "1\n".write(to: root.appending(path: "a"), atomically: true, encoding: .utf8)
        _ = try git(["add", "a"], confined: false)
        _ = try git(["config", "filter.x.clean", "touch \(flag.path); cat"], confined: false)
        _ = try git(["config", "core.fsmonitor", "touch \(flag.path)"], confined: false)
        try "a filter=x\n".write(to: root.appending(path: ".gitattributes"), atomically: true, encoding: .utf8)
        XCTAssertTrue(try git(["status", "--short"], confined: true).contains("A  a"))
        try "2\n".write(to: root.appending(path: "a"), atomically: true, encoding: .utf8)
        _ = try git(["diff"], confined: true)
        XCTAssertFalse(FileManager.default.fileExists(atPath: flag.path))
    }

    func testFileAccessOfABotIsSentOnlyWhenKnownAndNeverHidden() throws {
        func sent(_ draft: BotDraft) throws -> [String: Any] {
            try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(draft)) as? [String: Any])
        }
        XCTAssertNil(try sent(BotDraft(fileRoot: "/a"))["files"])
        let values = try sent(BotDraft(fileRoot: "/a", files: .run, filesAsk: false))
        XCTAssertEqual(values["files"] as? String, "run")
        XCTAssertEqual(values["files_ask"] as? Bool, false)
        XCTAssertNotNil(BotRisk.files(BotDraft(fileRoot: "/a", files: .run, filesAsk: false)))
        XCTAssertNil(BotRisk.files(BotDraft(fileRoot: "/a", files: .run, filesAsk: true)))

        let request = try XCTUnwrap(BotFileRequest(.init(
            botID: "b", serverID: BotFormat.filesServerID, tool: "run_command",
            arguments: .object([
                "action": .string("Run make"), "folder": .string("/a"),
                "also let it, this once": .array([.string("read ~/x")]),
            ])
        )))
        XCTAssertNil(request.change)
        XCTAssertEqual(request.extra.count, 1)
        XCTAssertTrue(request.extra[0].contains("read ~/x"), request.extra[0])
    }
}
