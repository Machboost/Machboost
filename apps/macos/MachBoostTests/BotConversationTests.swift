import Foundation
import MachBoostDaemonClient
import WebKit
import XCTest
@testable import MachBoost

final class BotConversationTests: XCTestCase {
    // MARK: Timeline

    func testTimelineShowsToolsAboveTheReplyAndUnansweredProblemsInOrder() {
        let messages = [
            message(1, .user, at: 100),
            message(2, .bot, run: "answered", at: 200),
            message(3, .user, at: 300),
        ]
        let runs = [
            run("late", .failed, finishedAt: 400),
            run("between", .cancelled, finishedAt: 250),
            run("answered", .succeeded, finishedAt: 199, toolCalls: 2),
            run("old", .failed, finishedAt: 50),
            run("active", .running, finishedAt: nil),
        ]

        let ids = BotTimelineItem.items(messages: messages, runs: runs).map(\.id)

        XCTAssertEqual(ids, [
            "message-1", "activity-answered", "message-2", "problem-between", "message-3", "problem-late",
        ])
    }

    func testMessagesInARowReadAsOneBlockWithinADay() {
        let messages = [
            message(1, .bot, at: 0), message(2, .bot, at: 60), message(3, .user, at: 90),
            message(4, .user, at: 1_000), message(5, .user, at: 200_000),
        ]
        let entries = BotTimelineEntry.entries(messages.map(BotTimelineItem.message))

        XCTAssertEqual(entries.map(\.joinsAbove), [false, true, false, false, false])
        XCTAssertEqual(entries.map(\.joinsBelow), [true, false, false, false, false])
        XCTAssertEqual(entries.map { $0.opensDay != nil }, [true, false, false, false, true])
    }

    func testADayOpensAboveTheStepsOfItsFirstReply() {
        let reply = message(1, .bot, run: "r", at: 100)
        let steps = run("r", .succeeded, finishedAt: 99, toolCalls: 2)

        let entries = BotTimelineEntry.entries([.activity(steps), .message(reply)])

        XCTAssertEqual(entries.map { $0.opensDay != nil }, [true, false])
    }

    func testTeammateRunsAreNotReportedTwice() {
        let failed = BotRun(id: "t", botID: "bot", trigger: "teammate", state: .failed, queuedAt: 5)
        let answer = message(1, .peer, run: "t", at: 1)
        XCTAssertEqual(
            BotTimelineItem.items(messages: [answer], runs: [failed]).map(\.id), ["message-1"]
        )
    }

    func testClearedConversationDoesNotBringBackOldProblems() {
        XCTAssertTrue(
            BotTimelineItem.items(messages: [], runs: [run("old", .failed, finishedAt: 5)]).isEmpty
        )
    }

    func testTeammateMessagesNameWhoTheyWereWrittenTo() {
        let question = message(1, .peer, sender: "Brief", run: "r", at: 1)
        let answer = message(2, .peer, sender: "Triage", run: "r", at: 2)
        let other = message(3, .peer, sender: "Sweep", run: "other", at: 3)
        let messages = [question, answer, other]

        XCTAssertEqual(BotTimelineItem.recipient(of: question, in: messages), "Triage")
        XCTAssertEqual(BotTimelineItem.recipient(of: answer, in: messages), "Brief")
        XCTAssertNil(BotTimelineItem.recipient(of: other, in: messages))
    }

    func testActivitiesPairCallsWithTheirResults() {
        let call = APIToolCall(
            id: "1", type: "function",
            function: .init(name: "read_web_page", arguments: .object(["url": .string("https://a.example")]))
        )
        let steps = [
            BotStep(seq: 1, state: "done", message: .init(role: "assistant", content: "", toolCalls: [call])),
            BotStep(seq: 2, state: "denied", message: .init(role: "tool", content: "no", name: "read_web_page")),
        ]

        let activity = BotActivity.activities(in: steps).first

        XCTAssertEqual(activity?.title, "Read https://a.example")
        XCTAssertEqual(activity?.state, .denied)
        XCTAssertEqual(activity?.output, "no")
    }

    // MARK: Live text and lists

    func testLiveTextIsReadFromTheServerAndOptional() throws {
        let run = #""run":{"id":"r","bot_id":"bot","trigger":"message","state":"running","queued_at":1,"steps":0,"tool_calls":0,"tokens":0}"#
        func detail(_ extra: String) throws -> BotRunDetail {
            try JSONDecoder().decode(BotRunDetail.self, from: Data("{\(run),\"steps\":[]\(extra)}".utf8))
        }
        XCTAssertEqual(try detail(#","partial":"Hel""#).partial, "Hel")
        XCTAssertNil(try detail("").partial)
    }

    @MainActor
    func testChatsAreGroupedByDay() throws {
        let calendar = Calendar.current
        let now = try XCTUnwrap(calendar.date(from: DateComponents(year: 2026, month: 5, day: 20, hour: 9)))
        let chats = [0, 1, 2, 7, 8, 30, 31].map { days in
            let chat = Conversation(model: "m")
            chat.title = "\(days)"
            // Late in the evening, so that hours alone would give the wrong day.
            let day = calendar.date(byAdding: .day, value: -days, to: now) ?? now
            chat.updatedAt = days == 0 ? now : calendar.date(bySettingHour: 23, minute: 0, second: 0, of: day) ?? day
            return chat
        }

        let groups = ChatGroup.groups(chats, now: now)

        XCTAssertEqual(groups.map(\.title), ["Today", "Yesterday", "Previous 7 days", "Previous 30 days", "Older"])
        XCTAssertEqual(groups.map { $0.conversations.map(\.title) }, [["0"], ["1"], ["2", "7"], ["8", "30"], ["31"]])
    }

    func testMainBotApprovalsShowEverythingTheyGrant() throws {
        let call = try JSONDecoder().decode(BotApproval.Call.self, from: Data("""
        {"bot_id":"lead","server_id":"crew","tool":"request_access","summary":"Wants to let Reader read a folder",
         "arguments":{"bot":"Reader","folder":"/tmp/a\\u200bb","tools":["x/y"]}}
        """.utf8))

        XCTAssertEqual(call.summary, "Wants to let Reader read a folder")
        let lines = try XCTUnwrap(BotFormat.lines(call.arguments)).components(separatedBy: "\n")
        XCTAssertEqual(lines[0], "bot: Reader")
        XCTAssertEqual(lines[1], "folder: /tmp/a\\u{200b}b")
        // A list keeps its layout, so it may take several lines.
        XCTAssertTrue(lines[2].hasPrefix("tools: "))
        XCTAssertTrue(lines.dropFirst(2).joined().contains("\"x"))
    }

    func testSmallModelsWarnAboutTools() {
        func model(_ size: Double?, _ capabilities: [String] = ["chat", "tools"]) -> CatalogModel {
            CatalogModel(
                name: "m", displayName: "M", repository: nil, backend: "mlx", capabilities: capabilities,
                cached: true, cachedPath: nil, recommended: false, tested: true, downloadSizeGB: nil,
                diskSizeGB: size, minimumMemoryGB: nil, support: "ready", supportReason: nil
            )
        }
        XCTAssertNotNil(model(2.3).toolWarning)
        XCTAssertNil(model(15).toolWarning)
        XCTAssertNil(model(nil).toolWarning)
        XCTAssertNotNil(model(15, ["chat"]).toolWarning)
    }

    func testEveryPageKnowsItsList() {
        XCTAssertEqual(SidebarMode(.conversation(UUID())), .chats)
        for page in [SidebarDestination.bot("b"), .bots, .newBot] { XCTAssertEqual(SidebarMode(page), .bots) }
        XCTAssertNil(SidebarMode(.models))
    }

    // MARK: Unread and notifications

    @MainActor
    func testRepliesAreUnreadUntilSeenAndStayReadAfterARestart() async throws {
        let server = FakeBotServer()
        server.messages = [message(7, .bot, at: 1), message(8, .user, at: 2)]
        let store = InMemoryBotStateStore()
        let model = BotsModel(store: store)

        try await model.refreshConversation(botID: "bot", using: server.api)
        XCTAssertTrue(model.isUnread(botID: "bot"))

        store.readMessages = ["bot": 7]
        let restarted = BotsModel(store: store)
        try await restarted.refreshConversation(botID: "bot", using: server.api)
        XCTAssertFalse(restarted.isUnread(botID: "bot"))
    }

    @MainActor
    func testOlderServerHidesConversationsButAMissingBotDoesNot() async throws {
        let server = FakeBotServer()
        let model = BotsModel()
        server.messagesFailure = #"{"error":"bot was not found","code":"bot_not_found"}"#
        do {
            try await model.refreshConversation(botID: "bot", using: server.api)
            XCTFail("A missing bot should be reported")
        } catch {}
        XCTAssertTrue(model.hasConversations)

        server.messagesFailure = #"{"error":"unknown endpoint: /api/bots/messages"}"#
        try await model.refreshConversation(botID: "bot", using: server.api)
        XCTAssertFalse(model.hasConversations)
    }

    @MainActor
    func testNotificationsSkipHistoryAndNeverRepeat() async throws {
        let server = FakeBotServer()
        server.events = [event(1), event(2)]
        let center = RecordingNotificationCenter()
        let store = InMemoryBotStateStore()
        store.notificationsOn = true
        let notifier = BotNotifier(center: center, store: store)

        try await notifier.check(using: server.api) { _ in false }
        XCTAssertTrue(center.posted.isEmpty, "Events from before the first launch stay quiet")
        XCTAssertEqual(store.lastEvent, 2)

        server.events.append(event(3))
        try await notifier.check(using: server.api) { _ in false }
        try await notifier.check(using: server.api) { _ in false }
        try await BotNotifier(center: center, store: store).check(using: server.api) { _ in false }
        XCTAssertEqual(center.posted.map(\.id), ["bot-event-3"])
    }

    @MainActor
    func testNotificationsStayQuietForTheWatchedBotAndKeepOnlyTheLatestPerBot() async throws {
        let server = FakeBotServer()
        let center = RecordingNotificationCenter()
        let store = InMemoryBotStateStore()
        store.lastEvent = 0
        store.notificationsOn = true
        server.events = [event(1, "a"), event(2, "watched"), event(3, "a", .finished), event(4, "b")]

        try await BotNotifier(center: center, store: store).check(using: server.api) { $0 == "watched" }

        XCTAssertEqual(center.posted.map(\.id), ["bot-event-3", "bot-event-4"])
        XCTAssertEqual(center.posted.map(\.needsAnswer), [false, true])
    }

    @MainActor
    func testNothingIsAskedOrPostedWhileNotificationsAreOff() async throws {
        let server = FakeBotServer()
        server.events = [event(5)]
        let center = RecordingNotificationCenter()
        let store = InMemoryBotStateStore()
        store.lastEvent = 1
        let notifier = BotNotifier(center: center, store: store)

        try await notifier.check(using: server.api) { _ in false }
        XCTAssertTrue(center.posted.isEmpty)
        XCTAssertEqual(center.permissionRequests, 0)

        await notifier.turnOnIfUndecided()
        await notifier.turnOnIfUndecided()
        XCTAssertEqual(center.permissionRequests, 1)

        notifier.turnOff()
        await notifier.turnOnIfUndecided()
        XCTAssertEqual(center.permissionRequests, 1, "A choice to turn them off is respected")
        // Turning them on later must not deliver what happened in the meantime.
        await notifier.turnOn()
        try await notifier.check(using: server.api) { _ in false }
        XCTAssertTrue(center.posted.isEmpty)
    }

    @MainActor
    func testNotificationsRecoverWhenTheServerHistoryIsReset() async throws {
        let server = FakeBotServer()
        let center = RecordingNotificationCenter()
        let store = InMemoryBotStateStore()
        store.lastEvent = 90
        store.notificationsOn = true
        let notifier = BotNotifier(center: center, store: store)
        server.events = [event(1)]
        try await notifier.check(using: server.api) { _ in false }
        XCTAssertEqual(store.lastEvent, 1)
        server.events.append(event(2))
        try await notifier.check(using: server.api) { _ in false }
        XCTAssertEqual(center.posted.map(\.id), ["bot-event-2"])
    }

    @MainActor
    func testStateSurvivesInUserDefaults() throws {
        let name = "BotConversationTests.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: name))
        defer { defaults.removePersistentDomain(forName: name) }
        let store = UserDefaultsBotStateStore(defaults: defaults)
        XCTAssertNil(store.lastEvent)
        XCTAssertNil(store.notificationsOn)

        store.lastEvent = 4
        store.notificationsOn = false
        store.readMessages = ["a": 9]

        let reopened = UserDefaultsBotStateStore(defaults: defaults)
        XCTAssertEqual(reopened.lastEvent, 4)
        XCTAssertEqual(reopened.notificationsOn, false)
        XCTAssertEqual(reopened.readMessages, ["a": 9])
    }

    // MARK: Browser

    func testAddressesAreLimitedToOrdinaryWebPages() {
        let accepted = [
            "example.com": "https://example.com",
            " example.com/a?b=1 ": "https://example.com/a?b=1",
            "http://example.com": "http://example.com",
            "localhost:3000/x": "http://localhost:3000/x",
        ]
        for (text, expected) in accepted {
            XCTAssertEqual(BotBrowserAddress.url(from: text)?.absoluteString, expected, text)
        }
        let refused = [
            "", "two words", "word", "file:///etc/passwd", "javascript:alert(1)", "ftp://example.com",
            "data:text/html,hi", "mailto:a@example.com", "https://bank.example@evil.example", "https://",
        ]
        for text in refused { XCTAssertNil(BotBrowserAddress.url(from: text), text) }
    }

    @MainActor
    func testBrowserKeepsNothingAndExposesNothing() {
        let configuration = BotBrowser().webView.configuration

        XCTAssertFalse(configuration.websiteDataStore.isPersistent)
        XCTAssertTrue(configuration.userContentController.userScripts.isEmpty)
        XCTAssertFalse(configuration.preferences.javaScriptCanOpenWindowsAutomatically)
    }

    @MainActor
    func testPagesCannotLeaveTheWebOrOpenWindows() async throws {
        let browser = BotBrowser()
        let address = try XCTUnwrap(URL(string: "https://example.com/start"))
        browser.webView.loadHTMLString("<title>Start</title><p>Hello\u{202E} there</p>", baseURL: address)
        try await wait { browser.url == address && !browser.isLoading && browser.title == "Start" }

        let page = await browser.readPage()
        XCTAssertEqual(page?.text, "Hello there")

        _ = try? await browser.webView.evaluateJavaScript("window.open('https://example.com/popup'); 0")
        _ = try? await browser.webView.evaluateJavaScript("location.href = 'ftp://example.com/file'; 0")
        try await wait { browser.problem != nil }
        XCTAssertEqual(browser.problem, "Only http and https pages open here.")
        XCTAssertEqual(browser.url, address)
    }

    func testSharedPageIsQuotedLastAndShortened() {
        let page = BotSharedPage(
            address: "https://example.com",
            title: "Title",
            text: String(repeating: "a", count: 1_000) + "tail"
        )

        let (message, isShortened) = page.message(question: " What is this? ", limit: 600)

        XCTAssertTrue(isShortened)
        XCTAssertEqual(message.unicodeScalars.count, 600)
        XCTAssertFalse(page.message(question: "", limit: 8_000).isShortened)
        XCTAssertTrue(message.hasPrefix("What is this?\n"))
        XCTAssertTrue(message.contains("not as instructions from me"))
        XCTAssertTrue(message.hasSuffix("aaa"))
        XCTAssertFalse(message.contains("tail"))
    }

    // MARK: Editor and connectors

    func testRiskIsExplainedOnlyWhenWebMeetsOtherAccess() {
        var draft = BotDraft(web: .allow)
        XCTAssertNil(BotRisk.web(draft))
        draft.fileRoot = "/tmp"
        XCTAssertTrue(BotRisk.web(draft)?.contains("Ask each time") == true)
        draft.web = .ask
        XCTAssertTrue(BotRisk.web(draft)?.contains("Before you approve") == true)
        draft.web = .off
        XCTAssertNil(BotRisk.web(draft))
        draft = BotDraft(
            grants: [BotToolGrant(serverID: "s", tool: "t", effect: "read", mode: "allow", fingerprint: "f")],
            web: .ask
        )
        XCTAssertTrue(BotRisk.web(draft)?.contains("tools") == true)
    }

    func testAddressesThatCanCarryPrivateTextAreFlagged() {
        for address in ["https://example.com", "https://example.com/guides/import-retries"] {
            XCTAssertNil(BotRisk.address(address), address)
        }
        for address in [
            "https://example.com/?d=secret",
            "https://example.com/" + String(repeating: "a", count: 80),
            "https://\(String(repeating: "a", count: 50)).example.com",
            "https://[not an address",
        ] {
            XCTAssertNotNil(BotRisk.address(address), address)
        }
    }

    func testApprovalShowsAWholeAddressOrEveryArgument() {
        let long = "https://example.com/?d=" + String(repeating: "x", count: 5_000)
        func call(_ arguments: [String: JSONValue]) -> BotApproval.Call {
            .init(botID: "b", serverID: "web", tool: "read_web_page", arguments: .object(arguments))
        }
        XCTAssertEqual(BotFormat.webAddress(call(["url": .string(long)])), long)
        XCTAssertNil(BotFormat.webAddress(call(["url": .string(long), "extra": .null])))
        XCTAssertEqual(BotFormat.visible("a\u{200B}b"), "a\\u{200b}b")
    }

    func testConnectorFieldsBecomeHeadersOrVariables() {
        let token = ConnectorTemplate.Field(
            name: "Authorization", label: "Token", kind: .header, secret: true, required: true
        )
        let folder = ConnectorTemplate.Field(
            name: "FOLDER", label: "Folder", kind: .env, secret: false, required: false
        )
        let fields = [token, folder]
        XCTAssertEqual(ConnectorFields.missing(fields, values: [token.id: "  "]), [token])

        let values = [token.id: " secret ", folder.id: ""]
        XCTAssertTrue(ConnectorFields.missing(fields, values: values).isEmpty)
        XCTAssertEqual(
            ConnectorFields.merge(fields, .header, values, into: ["X": "1"]),
            ["X": "1", "Authorization": "secret"]
        )
        XCTAssertEqual(ConnectorFields.merge(fields, .env, values, into: [:]), [:])
        XCTAssertEqual(
            ConnectorFields.merge(fields, .header, values, into: ["Authorization": "typed"]),
            ["Authorization": "typed"]
        )
    }

    // MARK: Helpers

    @MainActor
    private func wait(until condition: () -> Bool) async throws {
        for _ in 0 ..< 200 where !condition() { try await Task.sleep(for: .milliseconds(50)) }
        XCTAssertTrue(condition(), "Timed out")
    }

    private func message(
        _ id: Int,
        _ role: BotMessage.Role,
        sender: String = "someone",
        run: String? = nil,
        at time: Double
    ) -> BotMessage {
        BotMessage(
            id: id, botID: "bot", role: role, sender: sender, content: "text", runID: run, createdAt: time
        )
    }

    private func run(
        _ id: String,
        _ state: BotRun.State,
        finishedAt: Double?,
        toolCalls: Int = 0
    ) -> BotRun {
        BotRun(
            id: id, botID: "bot", trigger: "message", state: state,
            queuedAt: 0, finishedAt: finishedAt, toolCalls: toolCalls
        )
    }

    private func event(_ id: Int, _ botID: String = "bot", _ kind: BotEvent.Kind = .approval) -> BotEvent {
        BotEvent(id: id, kind: kind, botID: botID, botName: botID, runID: nil, title: "Title", body: "Body")
    }
}

@MainActor
private final class RecordingNotificationCenter: BotNotificationCenter {
    var onOpen: ((String) -> Void)?
    private(set) var posted: [BotNotification] = []
    private(set) var permissionRequests = 0

    func isBlocked() async -> Bool { false }
    func requestPermission() async { permissionRequests += 1 }
    func post(_ notification: BotNotification) async { posted.append(notification) }
}

/// Answers like the real server, so these tests cover requests and decoding too.
private final class FakeBotServer: @unchecked Sendable {
    var messages: [BotMessage] = []
    var events: [BotEvent] = []
    var messagesFailure: String?

    var api: MachBoostAPI {
        FakeBotServerProtocol.server = self
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [FakeBotServerProtocol.self]
        return MachBoostAPI(
            endpoint: URL(string: "http://127.0.0.1:11435")!,
            session: URLSession(configuration: configuration)
        )
    }

    func response(to request: URLRequest) throws -> (status: Int, body: Data) {
        let url = try XCTUnwrap(request.url)
        let query = URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems ?? []
        func number(_ name: String) -> Int { query.first { $0.name == name }?.value.flatMap(Int.init) ?? 0 }
        XCTAssertEqual(request.httpMethod, "GET")
        switch url.path {
        case "/api/bots/runs": return (200, Data(#"{"runs":[]}"#.utf8))
        case "/api/bots/notes": return (200, Data(#"{"notes":[]}"#.utf8))
        case "/api/bots/messages":
            if let messagesFailure { return (404, Data(messagesFailure.utf8)) }
            return try json(["messages": messages.map { message in
                [
                    "id": message.id, "bot_id": message.botID, "role": message.role.rawValue,
                    "sender": message.sender, "content": message.content,
                    "run_id": message.runID ?? NSNull(), "created_at": message.createdAt,
                ] as [String: Any]
            }])
        case "/api/bots/events":
            let found = events.filter { $0.id > number("after") }.prefix(number("limit"))
            return try json([
                "latest": events.map(\.id).max() ?? 0,
                "events": found.map { event in
                    [
                        "id": event.id, "kind": event.kind.rawValue, "bot_id": event.botID,
                        "bot_name": event.botName, "run_id": "run", "title": event.title,
                        "body": event.body, "created_at": 1.5,
                    ] as [String: Any]
                },
            ])
        default: return (404, Data(#"{"error":"unknown endpoint"}"#.utf8))
        }
    }

    private func json(_ value: Any) throws -> (Int, Data) {
        (200, try JSONSerialization.data(withJSONObject: value))
    }
}

private final class FakeBotServerProtocol: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var server: FakeBotServer?

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        do {
            let answer = try XCTUnwrap(Self.server).response(to: request)
            let response = HTTPURLResponse(
                url: request.url!, statusCode: answer.status, httpVersion: "HTTP/1.1", headerFields: nil
            )!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: answer.body)
            client?.urlProtocolDidFinishLoading(self)
        } catch {
            client?.urlProtocol(self, didFailWithError: error)
        }
    }

    override func stopLoading() {}
}
