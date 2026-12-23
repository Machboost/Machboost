import Foundation

/// What a bot may do in its folder.
public enum BotFileAccess: String, Codable, CaseIterable, Sendable {
    case read
    case edit
    /// Edit, and run commands in the sandbox.
    case run
}

/// Files bots changed. Kept apart from `MachBoostBotAPI`, because older servers answer none of it.
public protocol MachBoostBotFilesAPI: Sendable {
    /// What a bot did to files in its folder, newest first.
    func botFileChanges(botID: String) async throws -> [BotFileChange]
    /// Fails when the file changed since, so newer work is never lost.
    func undoBotFileChange(id: String) async throws
}

public struct BotFileChange: Decodable, Equatable, Identifiable, Sendable {
    public let id: String
    public let runID: String
    public let folder: String
    public let path: String
    public let patch: String
    public let canUndo: Bool

    public init(id: String, runID: String, folder: String, path: String, patch: String, canUndo: Bool = true) {
        self.id = id
        self.runID = runID
        self.folder = folder
        self.path = path
        self.patch = patch
        self.canUndo = canUndo
    }

    enum CodingKeys: String, CodingKey {
        case id, folder, path, patch
        case runID = "run_id"
        case canUndo = "can_undo"
    }
}

extension MachBoostAPI: MachBoostBotFilesAPI {
    public func botFileChanges(botID: String) async throws -> [BotFileChange] {
        struct Response: Decodable { let changes: [BotFileChange] }
        let response: Response = try await get("/api/bots/file-changes?bot_id=\(Self.escaped(botID))")
        return response.changes
    }

    public func undoBotFileChange(id: String) async throws {
        struct Accepted: Decodable { let schema: String }
        let _: Accepted = try await post("/api/bots/file-changes/undo", jsonObject: ["change_id": id])
    }
}
