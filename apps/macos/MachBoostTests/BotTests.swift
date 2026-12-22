import Foundation
import MachBoostDaemonClient
import XCTest
@testable import MachBoost

final class BotTests: XCTestCase {
    func testOverviewDecodesServerFields() async throws {
        let api = api { request in
            XCTAssertEqual(request.httpMethod, "GET")
            XCTAssertEqual(request.url?.path, "/api/bots")
            return """
            {"schema":"machboost.bots.v1","running":true,"paused":false,"pending_approvals":1,
             "settings":{"inference_policy":"shared","max_active_runs":3},
             "bots":[{"id":"bot_1","name":"Brief","instructions":"Go","model":"m","enabled":true,
               "schedule":{"kind":"daily","every_seconds":null,"at":"08:30","weekdays":[0,4],
                 "timezone":"Europe/Madrid"},
               "grants":[{"server_id":"s","tool":"t","effect":"read","mode":"allow","fingerprint":"f"}],
               "file_root":null,"created_at":1.0,"updated_at":2.0,
               "budget":{"max_steps":8,"max_tool_calls":16,"max_tokens_per_step":1024,
                 "max_tokens_per_run":8192,"max_tokens_per_day":65536,"max_active_seconds":600},
               "status":{"next_run_at":10.5,"failures":0,"disabled_reason":null,
                 "last_run":{"id":"run_1","bot_id":"bot_1","trigger":"schedule",
                   "state":"waiting_approval","cancel_requested":false,"scheduled_for":null,
                   "queued_at":1.0,"not_before":null,"started_at":2.0,"finished_at":null,
                   "steps":1,"tool_calls":0,"tokens":5,"active_seconds":0.5,
                   "result":null,"error":null}}}]}
            """
        }

        let overview = try await api.bots()

        XCTAssertEqual(overview.settings.inferencePolicy, .shared)
        let bot = try XCTUnwrap(overview.bots.first)
        XCTAssertNil(bot.web, "Older servers leave the newer settings out")
        XCTAssertEqual(bot.schedule.weekdays, [0, 4])
        XCTAssertEqual(bot.status.lastRun?.state, .waitingApproval)
        XCTAssertEqual(bot.status.lastRun?.state.isActive, true)
        XCTAssertEqual(BotFormat.schedule(bot.schedule), "Mon, Fri at 08:30")
    }

    func testSavingKeepsFingerprintsAndClearsTheFolderExplicitly() async throws {
        let sent = Captured()
        let api = api { request in
            sent.body = try JSONSerialization.jsonObject(with: request.botTestBody) as? [String: Any]
            return #"{"schema":"machboost.bot.v1","bot":{}}"#
        }
        let grant = BotToolGrant(
            serverID: "s", tool: "t", effect: "write", mode: "ask", fingerprint: "seen"
        )

        try await api.saveBot(
            BotDraft(id: "bot_1", name: "Brief", instructions: "Go", model: "m", grants: [grant])
        )

        let body = try XCTUnwrap(sent.body)
        XCTAssertTrue(body["file_root"] is NSNull)
        XCTAssertNil(body["budget"])
        XCTAssertEqual(body["enabled"] as? Bool, true)
        let grants = try XCTUnwrap(body["grants"] as? [[String: String]])
        XCTAssertEqual(grants.first?["fingerprint"], "seen")
    }

    func testNewerSettingsAreSentOnlyWhenTheServerKnowsThem() async throws {
        let sent = Captured()
        let api = api { request in
            sent.body = try JSONSerialization.jsonObject(with: request.botTestBody) as? [String: Any]
            return #"{"schema":"machboost.bot.v1","bot":{"id":"bot_9"}}"#
        }
        var draft = BotDraft(name: "Brief", instructions: "Go", model: "m")

        let savedID = try await api.saveBot(draft)
        XCTAssertEqual(savedID, "bot_9")
        for key in ["teammates", "web", "notify"] { XCTAssertNil(sent.body?[key], key) }

        draft.teammates = []
        draft.web = .ask
        draft.notify = false
        try await api.saveBot(draft)
        XCTAssertEqual(sent.body?["teammates"] as? [String], [])
        XCTAssertEqual(sent.body?["web"] as? String, "ask")
        XCTAssertEqual(sent.body?["notify"] as? Bool, false)
    }

    func testSendingAMessagePostsItAndDecodesTheRun() async throws {
        let sent = Captured()
        let api = api(status: 202) { request in
            XCTAssertEqual(request.httpMethod, "POST")
            XCTAssertEqual(request.url?.path, "/api/bots/message")
            sent.body = try JSONSerialization.jsonObject(with: request.botTestBody) as? [String: Any]
            return """
            {"message":{"id":3,"bot_id":"b","role":"user","sender":"you","content":"Hi",
              "run_id":null,"created_at":1.5},
             "run":{"id":"r","bot_id":"b","trigger":"message","state":"waiting_bot",
              "queued_at":1.0,"steps":0,"tool_calls":0,"tokens":0}}
            """
        }

        let receipt = try await api.sendBotMessage(botID: "b", content: "Hi")

        XCTAssertEqual(sent.body as? [String: String], ["bot_id": "b", "content": "Hi"])
        XCTAssertEqual(receipt.message.role, .user)
        XCTAssertEqual(receipt.run?.state, .waitingBot)
        XCTAssertEqual(receipt.run?.state.isActive, true)
    }

    func testAConnectorCannotPassItsToolOffAsWebReading() {
        func call(_ serverID: String?) -> BotApproval.Call {
            .init(botID: "b", serverID: serverID, tool: "read_web_page", arguments: .null)
        }
        XCTAssertTrue(BotFormat.isWebPage(call("web")))
        XCTAssertTrue(BotFormat.isWebPage(call(nil)))
        XCTAssertFalse(BotFormat.isWebPage(call("mcp_1")))
    }

    func testRunIDsReachTheServerUnescaped() async throws {
        let api = api { request in
            XCTAssertEqual(request.url?.absoluteString, "http://127.0.0.1:11435/api/bots/runs/run_a1")
            return """
            {"run":{"id":"run_a1","bot_id":"b","trigger":"manual","state":"succeeded",
              "queued_at":1.0,"steps":0,"tool_calls":0,"tokens":0},"steps":[]}
            """
        }
        let detail = try await api.botRun(id: "run_a1")
        XCTAssertEqual(detail.run.id, "run_a1")
    }

    func testConnectorCatalogDecodes() async throws {
        let api = api { request in
            XCTAssertEqual(request.httpMethod, "GET")
            XCTAssertEqual(request.url?.path, "/api/connectors/catalog")
            return """
            {"connectors":[{"id":"x","name":"X","description":"D","homepage":"https://x.example",
              "transport":"stdio","url":null,"command":"npx","args":["-y"],
              "fields":[{"name":"KEY","label":"Key","kind":"env","secret":true,"required":true}]}]}
            """
        }

        let connector = try await api.connectorCatalog().first

        XCTAssertEqual(connector?.args, ["-y"])
        XCTAssertEqual(connector?.fields.first?.kind, .env)
    }

    func testApprovalSendsTheHashThatWasShown() async throws {
        let sent = Captured()
        let api = api { request in
            XCTAssertEqual(request.httpMethod, "POST")
            XCTAssertEqual(request.url?.path, "/api/bots/approvals/resolve")
            sent.body = try JSONSerialization.jsonObject(with: request.botTestBody) as? [String: Any]
            return #"{"schema":"machboost.bot-approval.v1","approval":{}}"#
        }
        let approval = BotApproval(
            id: "approval_1",
            runID: "run_1",
            callHash: "abc",
            expiresAt: 1,
            call: .init(botID: "b", serverID: "s", tool: "t", arguments: .object([:]))
        )

        try await api.resolveBotApproval(approval, approve: false)

        XCTAssertEqual(sent.body?["call_hash"] as? String, "abc")
        XCTAssertEqual(sent.body?["decision"] as? String, "deny")
    }

    func testApprovalArgumentsExposeInvisibleCharacters() {
        let text = BotFormat.arguments(.object(["to": .string("a\u{202E}b"), "n": .number(7)]))

        XCTAssertTrue(text.contains("a\\u{202e}b"))
        XCTAssertTrue(text.contains("\"n\" : 7"))
    }

    func testProblemsAreWordedForPeople() {
        XCTAssertEqual(
            BotFormat.problem("disabled after 3 consecutive failures: max_steps reached"),
            "Disabled after 3 consecutive failures: step limit reached"
        )
        XCTAssertEqual(BotFormat.problem("approval expired"), "Approval expired")
    }

    func testToolAccessNeverAllowsUnattendedWrites() throws {
        let tool = BotTool(
            serverID: "s", serverName: "S", tool: "t", description: nil, fingerprint: "f"
        )
        XCTAssertNil(BotToolAccess.off.grant(for: tool))
        for access in [BotToolAccess.ask, .read] {
            let grant = try XCTUnwrap(access.grant(for: tool))
            XCTAssertEqual(BotToolAccess(grant: grant), access)
            XCTAssertFalse(grant.effect == "write" && grant.mode == "allow")
        }
        let cautious = BotToolGrant(
            serverID: "s", tool: "t", effect: "read", mode: "ask", fingerprint: "f"
        )
        XCTAssertEqual(BotToolAccess(grant: cautious), .ask)
    }

    func testExamplesStartWithoutAnyAccess() {
        let examples = BotExample.all(timezone: "UTC")

        XCTAssertEqual(examples.count, 3)
        for example in examples {
            XCTAssertTrue(example.draft.grants.isEmpty)
            XCTAssertNil(example.draft.fileRoot)
            XCTAssertNil(example.draft.id)
            XCTAssertEqual(example.draft.schedule.timezone, "UTC")
        }
    }

    func testSchedulesReadNaturallyAndRoundTrip() {
        let cases: [(BotSchedule, String)] = [
            (BotSchedule(), "Only when you run it"),
            (BotSchedule(kind: .interval, everySeconds: 3_600), "Every hour"),
            (BotSchedule(kind: .interval, everySeconds: 5_400), "Every 90 minutes"),
            (BotSchedule(kind: .interval, everySeconds: 172_800), "Every 2 days"),
            (BotSchedule(kind: .daily, at: "12:00"), "Every day at 12:00"),
            (BotSchedule(kind: .daily, at: "08:30", weekdays: Array(0 ... 4)), "Weekdays at 08:30"),
        ]
        for (schedule, expected) in cases {
            XCTAssertEqual(BotFormat.schedule(schedule), expected)
        }
        XCTAssertEqual(BotInterval(seconds: 5_400).seconds, 5_400)
        XCTAssertEqual(BotClock.date("08:05").map(BotClock.text), "08:05")
        XCTAssertNil(BotClock.date("morning"))
    }

    @MainActor
    func testModelTreatsAnOlderServerAsUnavailable() async throws {
        let api = api(status: 404) { _ in #"{"error":"unknown endpoint: /api/bots"}"# }
        let model = BotsModel()

        try await model.refresh(using: api)

        XCTAssertTrue(model.isUnavailable)
        XCTAssertNil(model.overview)
    }

    private func api(
        status: Int = 200,
        body: @escaping (URLRequest) throws -> String
    ) -> MachBoostAPI {
        BotURLProtocol.handler = { request in
            let response = HTTPURLResponse(
                url: request.url!, statusCode: status, httpVersion: "HTTP/1.1", headerFields: nil
            )!
            return (response, Data(try body(request).utf8))
        }
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [BotURLProtocol.self]
        return MachBoostAPI(
            endpoint: URL(string: "http://127.0.0.1:11435")!,
            session: URLSession(configuration: configuration)
        )
    }
}

private final class Captured: @unchecked Sendable {
    var body: [String: Any]?
}

private final class BotURLProtocol: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var handler: ((URLRequest) throws -> (HTTPURLResponse, Data))?

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        do {
            let (response, data) = try XCTUnwrap(Self.handler)(request)
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: data)
            client?.urlProtocolDidFinishLoading(self)
        } catch {
            client?.urlProtocol(self, didFailWithError: error)
        }
    }

    override func stopLoading() {}
}

private extension URLRequest {
    /// URLSession hands protocols a stream instead of the original body.
    var botTestBody: Data {
        guard let stream = httpBodyStream else { return httpBody ?? Data() }
        stream.open()
        defer { stream.close() }
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 4_096)
        while case let count = stream.read(&buffer, maxLength: buffer.count), count > 0 {
            data.append(contentsOf: buffer.prefix(count))
        }
        return data
    }
}
