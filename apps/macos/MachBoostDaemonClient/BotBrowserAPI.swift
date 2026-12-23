import Foundation

/// Calls that let the app work its built-in browser for a bot.
public protocol MachBoostBotBrowserAPI: Sendable {
    /// Waits for something to do. Returns early when there is an action.
    func nextBotBrowserAction(_ request: BotBrowserPoll) async throws -> BotBrowserAssignment
    /// Reports what happened. Returns false when nobody is waiting for it any more.
    func reportBotBrowserAction(_ report: BotBrowserReport) async throws -> Bool
}

public struct BotBrowserPoll: Encodable, Equatable, Sendable {
    /// Identifies one running copy of the app. Only one copy drives the browser.
    public let clientID: String
    /// Actions this copy already has, so that they are not sent again.
    public let holding: [String]
    /// Bots whose owner has the browser, so nothing is sent for them.
    public let heldBots: [String]
    public let waitSeconds: Double

    public init(clientID: String, holding: [String], heldBots: [String], waitSeconds: Double) {
        self.clientID = clientID
        self.holding = holding
        self.heldBots = heldBots
        self.waitSeconds = waitSeconds
    }

    enum CodingKeys: String, CodingKey {
        case holding
        case clientID = "client_id"
        case heldBots = "held_bots"
        case waitSeconds = "wait_seconds"
    }
}

public struct BotBrowserAssignment: Decodable, Equatable, Sendable {
    /// False while another copy of the app drives the browser.
    public let active: Bool
    public let action: BotBrowserAction?

    public init(active: Bool, action: BotBrowserAction?) {
        self.active = active
        self.action = action
    }
}

public struct BotBrowserAction: Decodable, Equatable, Identifiable, Sendable {
    public enum Kind: String, Decodable, Sendable {
        case open, follow, read, click, fill, scroll, back, wait
    }

    /// What must still be on the page, exactly as it was agreed to.
    public struct Expectation: Codable, Equatable, Sendable {
        public let site: String
        public let role: String
        public let name: String
        public let sendsTo: String

        public init(site: String, role: String, name: String, sendsTo: String = "") {
            self.site = site
            self.role = role
            self.name = name
            self.sendsTo = sendsTo
        }

        enum CodingKeys: String, CodingKey {
            case site, role, name
            case sendsTo = "sends_to"
        }
    }

    public struct Field: Codable, Equatable, Sendable {
        public let ref: Int
        public let text: String
        public let expect: Expectation

        public init(ref: Int, text: String, expect: Expectation) {
            self.ref = ref
            self.text = text
            self.expect = expect
        }
    }

    public let id: String
    public let botID: String
    public let kind: Kind
    public let url: String?
    /// The owner agreed to an address on this Mac or its network.
    public let allowsPrivateAddress: Bool?
    public let ref: Int?
    public let expect: Expectation?
    public let fields: [Field]?
    public let submit: Bool?
    public let direction: String?
    public let seconds: Int?

    public init(
        id: String,
        botID: String,
        kind: Kind,
        url: String? = nil,
        allowsPrivateAddress: Bool? = nil,
        ref: Int? = nil,
        expect: Expectation? = nil,
        fields: [Field]? = nil,
        submit: Bool? = nil,
        direction: String? = nil,
        seconds: Int? = nil
    ) {
        self.id = id
        self.botID = botID
        self.kind = kind
        self.url = url
        self.allowsPrivateAddress = allowsPrivateAddress
        self.ref = ref
        self.expect = expect
        self.fields = fields
        self.submit = submit
        self.direction = direction
        self.seconds = seconds
    }

    enum CodingKeys: String, CodingKey {
        case id, kind, url, ref, expect, fields, submit, direction, seconds
        case botID = "bot_id"
        case allowsPrivateAddress = "private"
    }
}

/// A link, button, or field that a bot can use by its number.
public struct BotBrowserElement: Codable, Equatable, Sendable {
    public let role: String
    public let name: String
    public let kind: String
    public let href: String?
    public let isProtected: Bool
    public let sendsTo: String

    enum CodingKeys: String, CodingKey {
        case role, name, kind, href
        case isProtected = "protected"
        case sendsTo = "sends_to"
    }
}

/// A page as a bot sees it.
public struct BotBrowserPage: Encodable, Equatable, Sendable {
    public let address: String
    public let title: String
    public let text: String
    public let elements: [String: BotBrowserElement]

    public init(address: String, title: String, text: String, elements: [String: BotBrowserElement]) {
        self.address = address
        self.title = title
        self.text = text
        self.elements = elements
    }
}

public struct BotBrowserOutcome: Equatable, Sendable {
    public enum Status: String, Encodable, Sendable {
        /// `held` means the owner has the browser and nothing was done yet.
        case done, error, held
    }

    public let status: Status
    public let message: String
    public let page: BotBrowserPage?

    public init(_ status: Status, message: String = "", page: BotBrowserPage? = nil) {
        self.status = status
        self.message = message
        self.page = page
    }
}

public struct BotBrowserReport: Encodable, Sendable {
    public let clientID: String
    public let actionID: String
    public let outcome: BotBrowserOutcome

    public init(clientID: String, actionID: String, outcome: BotBrowserOutcome) {
        self.clientID = clientID
        self.actionID = actionID
        self.outcome = outcome
    }

    enum CodingKeys: String, CodingKey {
        case status, message, page
        case clientID = "client_id"
        case actionID = "action_id"
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(clientID, forKey: .clientID)
        try container.encode(actionID, forKey: .actionID)
        try container.encode(outcome.status, forKey: .status)
        try container.encode(outcome.message, forKey: .message)
        try container.encodeIfPresent(outcome.page, forKey: .page)
    }
}

extension MachBoostAPI: MachBoostBotBrowserAPI {
    public func nextBotBrowserAction(_ request: BotBrowserPoll) async throws -> BotBrowserAssignment {
        try await post("/api/bots/browser/next", body: request)
    }

    public func reportBotBrowserAction(_ report: BotBrowserReport) async throws -> Bool {
        struct Response: Decodable { let accepted: Bool }
        let response: Response = try await post("/api/bots/browser/result", body: report)
        return response.accepted
    }
}
