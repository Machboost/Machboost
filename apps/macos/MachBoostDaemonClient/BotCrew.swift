import Foundation

/// The main bot, what it changed, and the pages bots make. Kept apart from
/// `MachBoostBotAPI`, because older servers answer none of it.
public protocol MachBoostBotCrewAPI: Sendable {
    /// Returns the main bot's ID, creating the built-in one the first time.
    func mainBot(model: String) async throws -> String
    /// Turns on every tool that is off for the main bot. What could do harm still asks.
    func openEverything() async throws
    /// Makes an existing bot the main one, or leaves none with nil.
    func setMainBot(id: String?) async throws
    /// What the main bot did to other bots, newest first.
    func botChanges(runID: String?) async throws -> [BotChange]
    func undoBotChange(id: String) async throws
    /// Pages of one bot, or of all of them, newest first.
    func botPages(botID: String?) async throws -> [BotPage]
    func botPage(id: String) async throws -> BotPageDocument
    /// Turns the page's link on or off. A link that was off gets a new address.
    func shareBotPage(id: String, shared: Bool) async throws -> BotPage
    func deleteBotPage(id: String) async throws
}

public struct BotPage: Decodable, Equatable, Identifiable, Sendable {
    public let id: String
    public let botID: String
    /// The run that made this version.
    public let runID: String?
    public let title: String
    /// Grows each time the bot replaces the page.
    public let version: Int
    /// Where the page is served without a key, or nil while it is not shared.
    public let sharePath: String?
    public let createdAt: Double
    public let updatedAt: Double

    public init(
        id: String,
        botID: String,
        runID: String? = nil,
        title: String,
        version: Int = 1,
        sharePath: String? = nil,
        createdAt: Double = 0,
        updatedAt: Double = 0
    ) {
        self.id = id
        self.botID = botID
        self.runID = runID
        self.title = title
        self.version = version
        self.sharePath = sharePath
        self.createdAt = createdAt
        self.updatedAt = updatedAt
    }

    /// The link on a server at this address. It works only for people who can reach it.
    public func shareURL(endpoint: URL) -> URL? {
        sharePath.flatMap { URL(string: $0, relativeTo: endpoint)?.absoluteURL }
    }

    enum CodingKeys: String, CodingKey {
        case id, title, version
        case botID = "bot_id"
        case runID = "run_id"
        case sharePath = "share_path"
        case createdAt = "created_at"
        case updatedAt = "updated_at"
    }
}

/// A page with everything needed to show or export it, in one HTML file.
public struct BotPageDocument: Decodable, Equatable, Sendable {
    public let page: BotPage
    public let document: String

    public init(page: BotPage, document: String) {
        self.page = page
        self.document = document
    }
}

/// One thing the main bot did to another bot.
public struct BotChange: Decodable, Equatable, Identifiable, Sendable {
    /// "created", "changed", "access", or "deleted".
    public let action: String
    public let id: String
    public let runID: String
    public let botID: String
    public let botName: String
    public let canUndo: Bool
    public let createdAt: Double

    public init(
        id: String,
        runID: String,
        botID: String,
        botName: String,
        action: String,
        canUndo: Bool = true,
        createdAt: Double = 0
    ) {
        self.id = id
        self.runID = runID
        self.botID = botID
        self.botName = botName
        self.action = action
        self.canUndo = canUndo
        self.createdAt = createdAt
    }

    enum CodingKeys: String, CodingKey {
        case id, action
        case runID = "run_id"
        case botID = "bot_id"
        case botName = "bot_name"
        case canUndo = "can_undo"
        case createdAt = "created_at"
    }
}

extension MachBoostAPI: MachBoostBotCrewAPI {
    private struct Accepted: Decodable {
        let schema: String
    }

    public func mainBot(model: String) async throws -> String {
        struct Response: Decodable {
            struct Bot: Decodable { let id: String }
            let bot: Bot
        }
        let response: Response = try await post("/api/bots/lead", jsonObject: ["model": model])
        return response.bot.id
    }

    public func openEverything() async throws {
        let _: Accepted = try await post("/api/bots/lead", jsonObject: ["everything": true])
    }

    public func setMainBot(id: String?) async throws {
        let _: Accepted = try await post("/api/bots/lead", jsonObject: ["bot_id": id ?? NSNull()])
    }

    public func botChanges(runID: String?) async throws -> [BotChange] {
        struct Response: Decodable { let changes: [BotChange] }
        let query = runID.map { "?run_id=\(Self.escaped($0))" } ?? ""
        let response: Response = try await get("/api/bots/changes\(query)")
        return response.changes
    }

    public func undoBotChange(id: String) async throws {
        let _: Accepted = try await post("/api/bots/changes/undo", jsonObject: ["change_id": id])
    }

    public func botPages(botID: String?) async throws -> [BotPage] {
        struct Response: Decodable { let pages: [BotPage] }
        let query = botID.map { "?bot_id=\(Self.escaped($0))" } ?? ""
        let response: Response = try await get("/api/bots/pages\(query)")
        return response.pages
    }

    public func botPage(id: String) async throws -> BotPageDocument {
        try await get("/api/bots/pages/\(Self.escaped(id))")
    }

    public func shareBotPage(id: String, shared: Bool) async throws -> BotPage {
        struct Response: Decodable { let page: BotPage }
        let response: Response = try await post(
            "/api/bots/pages/share",
            jsonObject: ["page_id": id, "shared": shared]
        )
        return response.page
    }

    public func deleteBotPage(id: String) async throws {
        let _: Accepted = try await post("/api/bots/pages/delete", jsonObject: ["page_id": id])
    }
}
