import Foundation

/// Bot calls, kept apart so that clients without bots need not implement them.
public protocol MachBoostBotAPI: Sendable {
    func bots() async throws -> BotsOverview
    func saveBot(_ draft: BotDraft) async throws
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
}

extension MachBoostAPI: MachBoostBotAPI {
    private struct Accepted: Decodable {
        let schema: String
    }

    public func bots() async throws -> BotsOverview {
        try await get("/api/bots")
    }

    public func saveBot(_ draft: BotDraft) async throws {
        let _: Accepted = try await post("/api/bots", body: draft)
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

    private static func escaped(_ value: String) -> String {
        value.addingPercentEncoding(withAllowedCharacters: .alphanumerics) ?? ""
    }
}
