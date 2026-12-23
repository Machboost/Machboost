import Foundation

/// Something a bot asks the app to do, such as in its browser or in a Mac app.
public protocol BotAction: Decodable, Identifiable, Sendable where ID == String {
    var botID: String { get }
}

public struct BotActionPoll: Encodable, Equatable, Sendable {
    /// Identifies one running copy of the app. Only one copy does the work.
    public let clientID: String
    /// Actions this copy already has, so that they are not sent again.
    public let holding: [String]
    /// Bots whose owner has taken over, so nothing is sent for them.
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

public struct BotActionAssignment<Action: BotAction>: Decodable, Sendable {
    /// False while another copy of the app does the work.
    public let active: Bool
    public let action: Action?

    public init(active: Bool, action: Action?) {
        self.active = active
        self.action = action
    }
}

public struct BotActionOutcome<Page: Encodable & Equatable & Sendable>: Equatable, Sendable {
    public enum Status: String, Encodable, Sendable {
        /// `held` means the owner has taken over and nothing was done yet.
        case done, error, held
    }

    public let status: Status
    public let message: String
    public let page: Page?

    public init(_ status: Status, message: String = "", page: Page? = nil) {
        self.status = status
        self.message = message
        self.page = page
    }
}

public struct BotActionReport<Page: Encodable & Equatable & Sendable>: Encodable, Sendable {
    public let clientID: String
    public let actionID: String
    public let outcome: BotActionOutcome<Page>

    public init(clientID: String, actionID: String, outcome: BotActionOutcome<Page>) {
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
