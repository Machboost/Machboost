import Foundation

/// Bot calls, kept apart so that clients without bots need not implement them.
public protocol MachBoostBotAPI: Sendable {
    func bots() async throws -> BotsOverview
    /// Returns the saved bot's ID.
    @discardableResult
    func saveBot(_ draft: BotDraft) async throws -> String?
    func setBotEnabled(id: String, enabled: Bool) async throws
    func deleteBot(id: String) async throws
    func runBot(id: String) async throws
    func cancelBotRun(id: String) async throws
    func botRuns(botID: String) async throws -> [BotRun]
    func botRun(id: String) async throws -> BotRunDetail
    func botApprovals() async throws -> [BotApproval]
    func resolveBotApproval(_ approval: BotApproval, approve: Bool) async throws
    func botNotes(botID: String) async throws -> [BotNote]
    func deleteBotNote(id: String) async throws
    func botTools() async throws -> BotToolsResponse
    func setBotsPaused(_ paused: Bool) async throws
    func setBotInferencePolicy(_ policy: BotSettings.InferencePolicy) async throws
    func botMessages(botID: String, limit: Int) async throws -> [BotMessage]
    func sendBotMessage(botID: String, content: String) async throws -> BotMessageReceipt
    func clearBotMessages(botID: String) async throws
    func botEvents(after id: Int, limit: Int) async throws -> BotEventsResponse
}

extension MachBoostAPI: MachBoostBotAPI {
    private struct Accepted: Decodable {
        let schema: String
    }

    public func bots() async throws -> BotsOverview {
        try await get("/api/bots")
    }

    @discardableResult
    public func saveBot(_ draft: BotDraft) async throws -> String? {
        struct Saved: Decodable {
            struct Bot: Decodable { let id: String? }
            let bot: Bot
        }
        let saved: Saved = try await post("/api/bots", body: draft)
        return saved.bot.id
    }

    public func setBotEnabled(id: String, enabled: Bool) async throws {
        let _: Accepted = try await post("/api/bots", jsonObject: ["id": id, "enabled": enabled])
    }

    public func deleteBot(id: String) async throws {
        let _: Accepted = try await post("/api/bots/delete", jsonObject: ["bot_id": id])
    }

    public func runBot(id: String) async throws {
        let _: Accepted = try await post("/api/bots/run", jsonObject: ["bot_id": id])
    }

    public func cancelBotRun(id: String) async throws {
        let _: Accepted = try await post("/api/bots/cancel", jsonObject: ["run_id": id])
    }

    public func botRuns(botID: String) async throws -> [BotRun] {
        struct Response: Decodable { let runs: [BotRun] }
        let response: Response = try await get("/api/bots/runs?bot_id=\(Self.escaped(botID))")
        return response.runs
    }

    public func botRun(id: String) async throws -> BotRunDetail {
        try await get("/api/bots/runs/\(Self.escaped(id))")
    }

    public func botApprovals() async throws -> [BotApproval] {
        struct Response: Decodable { let approvals: [BotApproval] }
        let response: Response = try await get("/api/bots/approvals")
        return response.approvals
    }

    public func resolveBotApproval(_ approval: BotApproval, approve: Bool) async throws {
        let _: Accepted = try await post(
            "/api/bots/approvals/resolve",
            jsonObject: [
                "approval_id": approval.id,
                "call_hash": approval.callHash,
                "decision": approve ? "approve" : "deny",
            ]
        )
    }

    public func botNotes(botID: String) async throws -> [BotNote] {
        struct Response: Decodable { let notes: [BotNote] }
        let response: Response = try await get("/api/bots/notes?bot_id=\(Self.escaped(botID))")
        return response.notes
    }

    public func deleteBotNote(id: String) async throws {
        let _: Accepted = try await post("/api/bots/notes/delete", jsonObject: ["note_id": id])
    }

    public func botTools() async throws -> BotToolsResponse {
        try await post("/api/bots/tools", jsonObject: [:])
    }

    public func setBotsPaused(_ paused: Bool) async throws {
        let _: Accepted = try await post("/api/bots/pause", jsonObject: ["paused": paused])
    }

    public func setBotInferencePolicy(_ policy: BotSettings.InferencePolicy) async throws {
        let _: Accepted = try await post(
            "/api/bots/settings",
            jsonObject: ["inference_policy": policy.rawValue]
        )
    }

    public func botMessages(botID: String, limit: Int) async throws -> [BotMessage] {
        struct Response: Decodable { let messages: [BotMessage] }
        let response: Response = try await get(
            "/api/bots/messages?bot_id=\(Self.escaped(botID))&limit=\(limit)"
        )
        return response.messages
    }

    public func sendBotMessage(botID: String, content: String) async throws -> BotMessageReceipt {
        try await post("/api/bots/message", jsonObject: ["bot_id": botID, "content": content])
    }

    public func clearBotMessages(botID: String) async throws {
        struct Cleared: Decodable { let status: String }
        let _: Cleared = try await post("/api/bots/messages/clear", jsonObject: ["bot_id": botID])
    }

    public func botEvents(after id: Int, limit: Int) async throws -> BotEventsResponse {
        try await get("/api/bots/events?after=\(id)&limit=\(limit)")
    }

    private func post<Response: Decodable>(
        _ path: String,
        body: some Encodable
    ) async throws -> Response {
        let object = try JSONSerialization.jsonObject(with: JSONEncoder().encode(body))
        guard let object = object as? [String: Any] else {
            throw MachBoostAPIError.invalidResponse
        }
        return try await post(path, jsonObject: object)
    }

    /// Leaves the characters that never need escaping alone: the server matches run
    /// IDs, which contain underscores, against the path as it was sent.
    private static func escaped(_ value: String) -> String {
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-._~"))
        return value.addingPercentEncoding(withAllowedCharacters: allowed) ?? ""
    }
}
