import Foundation
import MachBoostDaemonClient
import XCTest
@testable import MachBoost

final class BotMemoryTests: XCTestCase {
    func testMemoriesDecodeAndSayWhereTheyCameFrom() throws {
        let list = try JSONDecoder().decode(BotMemoryList.self, from: Data("""
        {"schema":"machboost.bot-memories.v1","enabled":false,"waiting":2,"memories":[
         {"id":"m1","bot_id":"b","content":"We adopted a beagle","kind":"fact","words":"dog pet","source":"heard",
          "message_id":4,"run_id":null,"said_at":1700000000.0,"created_at":1.0,"updated_at":1.0,
          "replaced_by":"m2","replaced_at":1700100000.0,"shared":false,"current":false},
         {"id":"m2","bot_id":"b","content":"Seen it","kind":"fact","words":"","source":"noted","said_at":1700000000.0,
          "replaced_at":null,"shared":true,"current":true}]}
        """.utf8))

        XCTAssertEqual(list.waiting, 2)
        XCTAssertFalse(list.enabled)
        let origins = list.memories.map(BotMemoryText.origin)
        XCTAssertTrue(origins[0].hasPrefix("You said this on "))
        XCTAssertTrue(origins[0].contains("changed on"))
        XCTAssertTrue(origins[1].hasPrefix("Noted in a run on "))
        XCTAssertFalse(origins[1].contains("changed"))
    }

    func testSearchNeedsEveryWordAndUsesTheHiddenOnes() {
        let memory = BotMemory(id: "m", content: "We adopted a beagle called Bíscuit", words: "dog pet")

        for search in ["", "BEAGLE", "biscuit dog", "  pet "] { XCTAssertTrue(memory.matches(search), search) }
        XCTAssertFalse(memory.matches("beagle cat"))
    }

    func testEveryChangeIsAPostWithOnlyWhatChanged() async throws {
        let server = RecordingServer()
        let api = server.api

        try await api.addBotMemory(botID: "b", content: "I like tea")
        try await api.changeBotMemory(id: "m", .content("I like coffee"))
        try await api.changeBotMemory(id: "m", .shared(true))
        try await api.changeBotMemory(id: "m", .current(false))
        try await api.changeBotMemory(id: "m", .keep)
        try await api.deleteBotMemory(id: "m")
        try await api.forgetBotMemory(botID: "b")
        try await api.setBotMemory(botID: "b", enabled: false)
        try await api.clearBotMessagesAndMemory(botID: "b")

        XCTAssertEqual(server.requests, [
            "POST /api/bots/memory bot_id=b content=I like tea",
            "POST /api/bots/memory content=I like coffee memory_id=m",
            "POST /api/bots/memory memory_id=m shared=1",
            "POST /api/bots/memory current=0 memory_id=m",
            "POST /api/bots/memory keep=1 memory_id=m",
            "POST /api/bots/memory/delete memory_id=m",
            "POST /api/bots/memory/forget bot_id=b",
            "POST /api/bots id=b memory=0",
            "POST /api/bots/messages/clear bot_id=b forget=1",
        ])
    }

    func testChatsUseMemoryOnlyWhenItIsOn() async {
        let server = RecordingServer()
        server.postAnswer = #"{"schema":"ok","reminder":"You like tea."}"#
        let api = server.api
        let messages = [
            APIChatMessage(role: "system", content: "Be kind."),
            APIChatMessage(role: "user", content: "What do I like?", images: ["a.png"]),
        ]
        let key = ChatMemory.enabledKey
        let before = UserDefaults.standard.object(forKey: key)
        defer { UserDefaults.standard.set(before, forKey: key) }

        UserDefaults.standard.set(false, forKey: key)
        let untouched = await ChatMemory.reminded(messages, about: "What do I like?", using: api)
        await ChatMemory.remember("I like tea", model: "m", using: api)
        XCTAssertEqual(untouched.map(\.content), messages.map(\.content))
        XCTAssertEqual(server.requests, [])

        UserDefaults.standard.set(true, forKey: key)
        let reminded = await ChatMemory.reminded(messages, about: "What do I like?", using: api)
        await ChatMemory.remember("I like tea", model: "m", using: api)
        XCTAssertEqual(reminded.map(\.content), ["Be kind.", "You like tea.\n\nWhat do I like?"])
        XCTAssertEqual(reminded.last?.images, ["a.png"])
        XCTAssertEqual(server.requests, [
            "POST /api/bots/memory/recall content=What do I like?",
            "POST /api/bots/memory/heard content=I like tea model=m",
        ])
    }

    @MainActor
    func testOlderServersStillShowTheirNotes() async {
        let server = RecordingServer()
        server.answers = ["/api/bots/notes": #"{"notes":[{"id":"n","content":"Friday"}]}"#]
        let model = BotsModel()

        await model.refreshMemory(botID: "b", using: server.api)
        XCTAssertNil(model.memories["b"])
        XCTAssertEqual(model.notes["b"]?.map(\.content), ["Friday"])

        server.answers = ["/api/bots/memory": #"{"memories":[],"waiting":1,"enabled":true}"#]
        await model.refreshMemory(botID: "b", using: server.api)
        XCTAssertEqual(model.memories["b"], BotMemoryList(memories: [], waiting: 1))
    }
}

/// Answers posts with success, and other requests only as told.
private final class RecordingServer: @unchecked Sendable {
    var answers: [String: String] = [:]
    var postAnswer = #"{"schema":"ok"}"#
    private(set) var requests: [String] = []

    var api: MachBoostAPI {
        RecordingProtocol.server = self
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [RecordingProtocol.self]
        return MachBoostAPI(endpoint: URL(string: "http://127.0.0.1:11435")!, session: URLSession(configuration: configuration))
    }

    func answer(_ request: URLRequest) -> (Int, String) {
        let path = request.url?.path ?? ""
        guard request.httpMethod == "POST" else {
            return answers[path].map { (200, $0) } ?? (404, #"{"error":"unknown endpoint"}"#)
        }
        let body = (try? JSONSerialization.jsonObject(with: request.botTestBody)) as? [String: Any] ?? [:]
        let fields = body.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }
        requests.append((["POST", path] + fields).joined(separator: " "))
        return (200, postAnswer)
    }
}

private final class RecordingProtocol: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var server: RecordingServer?

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}

    override func startLoading() {
        guard let (status, body) = Self.server?.answer(request), let url = request.url,
              let response = HTTPURLResponse(url: url, statusCode: status, httpVersion: nil, headerFields: nil)
        else { return }
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Data(body.utf8))
        client?.urlProtocolDidFinishLoading(self)
    }
}
