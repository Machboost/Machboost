import Foundation

/// What bots remember about their owner. Kept apart from `MachBoostBotAPI`, because
/// older servers have only notes.
public protocol MachBoostBotMemoryAPI: Sendable {
    func botMemory(botID: String) async throws -> BotMemoryList
    func addBotMemory(botID: String, content: String) async throws
    func changeBotMemory(id: String, _ change: BotMemoryChange) async throws
    func deleteBotMemory(id: String) async throws
    /// Deletes all of it, including what was heard but not sorted yet.
    func forgetBotMemory(botID: String) async throws
    func setBotMemory(botID: String, enabled: Bool) async throws
    /// Deletes the conversation and everything the bot remembers.
    func clearBotMessagesAndMemory(botID: String) async throws
    /// What to remind a model of before it answers this in a chat, or nothing.
    func chatReminder(for text: String) async throws -> String
    /// Lets the chats' memory keep what the owner wrote, if it is worth keeping.
    func rememberFromChat(_ text: String, model: String) async throws
}

public enum BotMemoryChange: Equatable, Sendable {
    case content(String)
    case shared(Bool)
    /// Whether it is still true, for when a bot got that wrong.
    case current(Bool)
    /// Lets the bot use a note that may repeat what it read somewhere.
    case keep
}

/// The owner's own chats have one memory, which the server keeps under this name.
public let chatsMemoryID = "chats"

public struct BotMemory: Decodable, Equatable, Identifiable, Sendable {
    public enum Source: String, Decodable, Sendable {
        /// The owner said it in the conversation, or typed it into Memory.
        case heard, typed
        /// The bot wrote it down during a run.
        case noted
        /// A note from before there was Memory.
        case earlier
    }

    public let id: String
    public let content: String
    /// More words to find it by.
    public let words: String
    public let source: Source
    public let saidAt: Double
    /// When something newer took its place.
    public let replacedAt: Double?
    /// Whether every bot may use it.
    public let shared: Bool
    /// True while the bot may not use it, because its owner has not looked at it yet.
    public let held: Bool?

    public init(
        id: String,
        content: String,
        words: String = "",
        source: Source = .heard,
        saidAt: Double = 0,
        replacedAt: Double? = nil,
        shared: Bool = false,
        held: Bool? = nil
    ) {
        self.id = id
        self.content = content
        self.held = held
        self.words = words
        self.source = source
        self.saidAt = saidAt
        self.replacedAt = replacedAt
        self.shared = shared
    }

    /// Whether it has every word someone is looking for.
    public func matches(_ search: String) -> Bool {
        let text = "\(content) \(words)"
        return search.split(whereSeparator: \.isWhitespace).allSatisfy { text.localizedStandardContains($0) }
    }

    enum CodingKeys: String, CodingKey {
        case id, content, words, source, shared, held
        case saidAt = "said_at"
        case replacedAt = "replaced_at"
    }
}

public struct BotMemoryList: Decodable, Equatable, Sendable {
    public let memories: [BotMemory]
    /// Lines the bot has yet to sort.
    public let waiting: Int
    public let enabled: Bool

    public init(memories: [BotMemory], waiting: Int = 0, enabled: Bool = true) {
        self.memories = memories
        self.waiting = waiting
        self.enabled = enabled
    }
}

extension MachBoostAPI: MachBoostBotMemoryAPI {
    private struct Accepted: Decodable {
        let schema: String
    }

    public func botMemory(botID: String) async throws -> BotMemoryList {
        try await get("/api/bots/memory?bot_id=\(Self.escaped(botID))")
    }

    public func addBotMemory(botID: String, content: String) async throws {
        let _: Accepted = try await post("/api/bots/memory", jsonObject: ["bot_id": botID, "content": content])
    }

    public func changeBotMemory(id: String, _ change: BotMemoryChange) async throws {
        var body: [String: Any] = ["memory_id": id]
        switch change {
        case .content(let text): body["content"] = text
        case .shared(let shared): body["shared"] = shared
        case .current(let current): body["current"] = current
        case .keep: body["keep"] = true
        }
        let _: Accepted = try await post("/api/bots/memory", jsonObject: body)
    }

    public func deleteBotMemory(id: String) async throws {
        let _: Accepted = try await post("/api/bots/memory/delete", jsonObject: ["memory_id": id])
    }

    public func forgetBotMemory(botID: String) async throws {
        let _: Accepted = try await post("/api/bots/memory/forget", jsonObject: ["bot_id": botID])
    }

    public func setBotMemory(botID: String, enabled: Bool) async throws {
        let _: Accepted = try await post("/api/bots", jsonObject: ["id": botID, "memory": enabled])
    }

    public func clearBotMessagesAndMemory(botID: String) async throws {
        let _: Accepted = try await post("/api/bots/messages/clear", jsonObject: ["bot_id": botID, "forget": true])
    }

    public func chatReminder(for text: String) async throws -> String {
        struct Response: Decodable { let reminder: String }
        let response: Response = try await post("/api/bots/memory/recall", jsonObject: ["content": text])
        return response.reminder
    }

    public func rememberFromChat(_ text: String, model: String) async throws {
        let _: Accepted = try await post("/api/bots/memory/heard", jsonObject: ["content": text, "model": model])
    }
}
