import Foundation

/// Calls that let the app work other Mac apps for a bot.
public protocol MachBoostBotMacAPI: Sendable {
    /// Waits for something to do. Returns early when there is an action.
    func nextBotMacAction(_ request: BotActionPoll) async throws -> BotActionAssignment<BotMacAction>
    /// Reports what happened. Returns false when nobody is waiting for it any more.
    func reportBotMacAction(_ report: BotActionReport<BotMacScreen>) async throws -> Bool
}

/// `ask` looks around its apps by itself, and asks before anything else.
public typealias BotMacAccess = BotBrowserAccess

/// An app that a bot may use, as its owner and as macOS know it.
public struct BotMacApp: Codable, Hashable, Identifiable, Sendable {
    /// The bundle ID, such as `com.apple.Notes`.
    public let id: String
    public let name: String

    public init(id: String, name: String) {
        self.id = id
        self.name = name
    }
}

public struct BotMacAction: BotAction, Equatable {
    public enum Kind: String, Decodable, Sendable {
        case apps, open, read, press, type, menu, keys, scroll, wait
    }

    /// What must still be in the window, exactly as it was agreed to.
    public struct Expectation: Codable, Equatable, Sendable {
        public let window: String
        public let role: String
        public let name: String

        public init(window: String, role: String, name: String) {
            self.window = window
            self.role = role
            self.name = name
        }
    }

    public let id: String
    public let botID: String
    public let kind: Kind
    /// The bundle ID of the app this is for. Only `apps` has none.
    public let app: String?
    /// The title of a window to open, or the one a menu or shortcut was agreed to for.
    public let window: String?
    public let ref: Int?
    public let expect: Expectation?
    public let text: String?
    /// Replaces what a field holds, rather than adding to its end.
    public let replace: Bool?
    public let path: [String]?
    public let key: String?
    public let modifiers: [String]?
    public let direction: String?
    public let seconds: Int?

    public init(
        id: String,
        botID: String,
        kind: Kind,
        app: String? = nil,
        window: String? = nil,
        ref: Int? = nil,
        expect: Expectation? = nil,
        text: String? = nil,
        replace: Bool? = nil,
        path: [String]? = nil,
        key: String? = nil,
        modifiers: [String]? = nil,
        direction: String? = nil,
        seconds: Int? = nil
    ) {
        self.id = id
        self.botID = botID
        self.kind = kind
        self.app = app
        self.window = window
        self.ref = ref
        self.expect = expect
        self.text = text
        self.replace = replace
        self.path = path
        self.key = key
        self.modifiers = modifiers
        self.direction = direction
        self.seconds = seconds
    }

    enum CodingKeys: String, CodingKey {
        case id, kind, app, window, ref, expect, text, replace, path, key, modifiers, direction, seconds
        case botID = "bot_id"
    }
}

/// A button, field, or row that a bot can use by its number.
public struct BotMacElement: Encodable, Equatable, Sendable {
    public let role: String
    public let name: String
    public let kind: String
    /// Meant for the owner only, such as a password.
    public let isProtected: Bool
    /// Drawn by a web page, whose author chose its name.
    public let isWeb: Bool

    public init(role: String, name: String, kind: String, isProtected: Bool = false, isWeb: Bool = false) {
        self.role = role
        self.name = name
        self.kind = kind
        self.isProtected = isProtected
        self.isWeb = isWeb
    }

    enum CodingKeys: String, CodingKey {
        case role, name, kind
        case isProtected = "protected"
        case isWeb = "web"
    }
}

/// A window as a bot sees it, or the apps on this Mac.
public struct BotMacScreen: Encodable, Equatable, Sendable {
    public struct ListedApp: Encodable, Equatable, Sendable {
        public let id: String
        public let name: String
        public let open: Bool

        public init(id: String, name: String, open: Bool) {
            self.id = id
            self.name = name
            self.open = open
        }
    }

    public let app: String
    public let name: String
    public let window: String
    public let text: String
    public let elements: [String: BotMacElement]
    public let apps: [ListedApp]

    public init(
        app: String = "", name: String = "", window: String = "", text: String = "",
        elements: [String: BotMacElement] = [:], apps: [ListedApp] = []
    ) {
        self.app = app
        self.name = name
        self.window = window
        self.text = text
        self.elements = elements
        self.apps = apps
    }
}

extension MachBoostAPI: MachBoostBotMacAPI {
    public func nextBotMacAction(_ request: BotActionPoll) async throws -> BotActionAssignment<BotMacAction> {
        try await post("/api/bots/mac/next", body: request)
    }

    public func reportBotMacAction(_ report: BotActionReport<BotMacScreen>) async throws -> Bool {
        struct Response: Decodable { let accepted: Bool }
        let response: Response = try await post("/api/bots/mac/result", body: report)
        return response.accepted
    }
}
