import Foundation

public struct BotSchedule: Codable, Equatable, Sendable {
    public enum Kind: String, Codable, CaseIterable, Sendable {
        case manual, interval, daily
    }

    public var kind: Kind
    public var everySeconds: Int?
    public var at: String?
    /// Monday is 0.
    public var weekdays: [Int]
    public var timezone: String?

    public init(
        kind: Kind = .manual,
        everySeconds: Int? = nil,
        at: String? = nil,
        weekdays: [Int] = Array(0 ... 6),
        timezone: String? = nil
    ) {
        self.kind = kind
        self.everySeconds = everySeconds
        self.at = at
        self.weekdays = weekdays
        self.timezone = timezone
    }

    enum CodingKeys: String, CodingKey {
        case kind, at, weekdays, timezone
        case everySeconds = "every_seconds"
    }
}

public struct BotToolGrant: Codable, Equatable, Sendable {
    public let serverID: String
    public let tool: String
    public let effect: String
    public let mode: String
    public let fingerprint: String

    public init(serverID: String, tool: String, effect: String, mode: String, fingerprint: String) {
        self.serverID = serverID
        self.tool = tool
        self.effect = effect
        self.mode = mode
        self.fingerprint = fingerprint
    }

    enum CodingKeys: String, CodingKey {
        case tool, effect, mode, fingerprint
        case serverID = "server_id"
    }
}

public struct BotBudget: Codable, Equatable, Sendable {
    public var maxSteps: Int
    public var maxToolCalls: Int
    public var maxTokensPerStep: Int
    public var maxTokensPerRun: Int
    public var maxTokensPerDay: Int
    public var maxActiveSeconds: Int

    public init(
        maxSteps: Int,
        maxToolCalls: Int,
        maxTokensPerStep: Int,
        maxTokensPerRun: Int,
        maxTokensPerDay: Int,
        maxActiveSeconds: Int
    ) {
        self.maxSteps = maxSteps
        self.maxToolCalls = maxToolCalls
        self.maxTokensPerStep = maxTokensPerStep
        self.maxTokensPerRun = maxTokensPerRun
        self.maxTokensPerDay = maxTokensPerDay
        self.maxActiveSeconds = maxActiveSeconds
    }

    enum CodingKeys: String, CodingKey {
        case maxSteps = "max_steps"
        case maxToolCalls = "max_tool_calls"
        case maxTokensPerStep = "max_tokens_per_step"
        case maxTokensPerRun = "max_tokens_per_run"
        case maxTokensPerDay = "max_tokens_per_day"
        case maxActiveSeconds = "max_active_seconds"
    }
}

/// Whether a bot may read public web pages.
public enum BotWebAccess: String, Codable, CaseIterable, Sendable {
    /// `known` searches freely and opens what its owner or a search named. It asks about any other address.
    case off, ask, known, allow
}

/// Whether a bot may use the built-in browser.
public enum BotBrowserAccess: String, Codable, CaseIterable, Sendable {
    /// `ask` reads pages and follows links by itself, and asks before anything else.
    case off, ask, act
}

/// How long a model reasons before it answers.
public enum BotThinking: String, Codable, CaseIterable, Sendable {
    case off, low, medium, high
}

/// What the editor sends. A missing budget leaves the server's limits alone.
/// Teammates, web, notify, browser, files, mac, thinking, and images stay nil for servers that would reject them.
public struct BotDraft: Encodable, Equatable, Sendable {
    public var id: String?
    public var name: String
    public var instructions: String
    public var model: String
    public var enabled: Bool
    public var schedule: BotSchedule
    public var grants: [BotToolGrant]
    public var fileRoot: String?
    /// Left out along with a new folder, which starts read only on the server.
    public var files: BotFileAccess?
    public var filesAsk: Bool?
    public var budget: BotBudget?
    public var teammates: [String]?
    public var web: BotWebAccess?
    public var notify: Bool?
    public var browser: BotBrowserAccess?
    public var mac: BotMacAccess?
    /// The only apps `mac` covers.
    public var macApps: [BotMacApp]?
    public var thinking: BotThinking?
    public var images: Bool?

    public init(
        id: String? = nil,
        name: String = "",
        instructions: String = "",
        model: String = "",
        enabled: Bool = true,
        schedule: BotSchedule = BotSchedule(),
        grants: [BotToolGrant] = [],
        fileRoot: String? = nil,
        files: BotFileAccess? = nil,
        filesAsk: Bool? = nil,
        budget: BotBudget? = nil,
        teammates: [String]? = nil,
        web: BotWebAccess? = nil,
        notify: Bool? = nil,
        browser: BotBrowserAccess? = nil,
        mac: BotMacAccess? = nil,
        macApps: [BotMacApp]? = nil,
        thinking: BotThinking? = nil,
        images: Bool? = nil
    ) {
        self.id = id
        self.name = name
        self.instructions = instructions
        self.model = model
        self.enabled = enabled
        self.schedule = schedule
        self.grants = grants
        self.fileRoot = fileRoot
        self.files = files
        self.filesAsk = filesAsk
        self.budget = budget
        self.teammates = teammates
        self.web = web
        self.notify = notify
        self.browser = browser
        self.mac = mac
        self.macApps = macApps
        self.thinking = thinking
        self.images = images
    }

    enum CodingKeys: String, CodingKey {
        case id, name, instructions, model, enabled, schedule, grants, budget
        case teammates, web, notify, browser, files, mac, thinking, images
        case macApps = "mac_apps"
        case fileRoot = "file_root"
        case filesAsk = "files_ask"
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encodeIfPresent(id, forKey: .id)
        try container.encode(name, forKey: .name)
        try container.encode(instructions, forKey: .instructions)
        try container.encode(model, forKey: .model)
        try container.encode(enabled, forKey: .enabled)
        try container.encode(schedule, forKey: .schedule)
        try container.encode(grants, forKey: .grants)
        // An omitted key would keep the bot's access to its previous folder.
        try container.encode(fileRoot, forKey: .fileRoot)
        try container.encodeIfPresent(files, forKey: .files)
        try container.encodeIfPresent(filesAsk, forKey: .filesAsk)
        try container.encodeIfPresent(budget, forKey: .budget)
        try container.encodeIfPresent(teammates, forKey: .teammates)
        try container.encodeIfPresent(web, forKey: .web)
        try container.encodeIfPresent(notify, forKey: .notify)
        try container.encodeIfPresent(browser, forKey: .browser)
        try container.encodeIfPresent(mac, forKey: .mac)
        try container.encodeIfPresent(macApps, forKey: .macApps)
        try container.encodeIfPresent(thinking, forKey: .thinking)
        try container.encodeIfPresent(images, forKey: .images)
    }
}

public struct BotRun: Codable, Equatable, Identifiable, Sendable {
    public enum State: String, Codable, Sendable {
        case queued, running, succeeded, failed, cancelled, interrupted
        case waitingApproval = "waiting_approval"
        case waitingBot = "waiting_bot"
        case budgetExceeded = "budget_exceeded"

        public var isActive: Bool {
            switch self {
            case .queued, .running, .waitingApproval, .waitingBot: true
            case .succeeded, .failed, .cancelled, .interrupted, .budgetExceeded: false
            }
        }
    }

    public let id: String
    public let botID: String
    public let trigger: String
    public let state: State
    public let queuedAt: Double
    public let startedAt: Double?
    public let finishedAt: Double?
    public let steps: Int
    public let toolCalls: Int
    public let tokens: Int
    public let result: String?
    public let error: String?

    public init(
        id: String,
        botID: String,
        trigger: String,
        state: State,
        queuedAt: Double,
        startedAt: Double? = nil,
        finishedAt: Double? = nil,
        steps: Int = 0,
        toolCalls: Int = 0,
        tokens: Int = 0,
        result: String? = nil,
        error: String? = nil
    ) {
        self.id = id
        self.botID = botID
        self.trigger = trigger
        self.state = state
        self.queuedAt = queuedAt
        self.startedAt = startedAt
        self.finishedAt = finishedAt
        self.steps = steps
        self.toolCalls = toolCalls
        self.tokens = tokens
        self.result = result
        self.error = error
    }

    enum CodingKeys: String, CodingKey {
        case id, trigger, state, steps, tokens, result, error
        case botID = "bot_id"
        case queuedAt = "queued_at"
        case startedAt = "started_at"
        case finishedAt = "finished_at"
        case toolCalls = "tool_calls"
    }
}

public struct BotStatus: Codable, Equatable, Sendable {
    public let nextRunAt: Double?
    public let failures: Int
    public let disabledReason: String?
    public let lastRun: BotRun?

    public init(
        nextRunAt: Double? = nil,
        failures: Int = 0,
        disabledReason: String? = nil,
        lastRun: BotRun? = nil
    ) {
        self.nextRunAt = nextRunAt
        self.failures = failures
        self.disabledReason = disabledReason
        self.lastRun = lastRun
    }

    enum CodingKeys: String, CodingKey {
        case failures
        case nextRunAt = "next_run_at"
        case disabledReason = "disabled_reason"
        case lastRun = "last_run"
    }
}

public struct BotSummary: Decodable, Equatable, Identifiable, Sendable {
    public let id: String
    public let name: String
    public let instructions: String
    public let model: String
    public let enabled: Bool
    public let schedule: BotSchedule
    public let grants: [BotToolGrant]
    public let fileRoot: String?
    /// These two are nil when the server's bots can only read.
    public let files: BotFileAccess?
    public let filesAsk: Bool?
    public let budget: BotBudget
    public let status: BotStatus
    /// The next eight are nil when the server predates them.
    public let teammates: [String]?
    public let web: BotWebAccess?
    public let notify: Bool?
    public let browser: BotBrowserAccess?
    public let mac: BotMacAccess?
    public let macApps: [BotMacApp]?
    public let thinking: BotThinking?
    public let images: Bool?
    /// Risky combinations of access, in the server's words.
    public let warnings: [String]?
    /// Whether this is the main bot, which manages the others.
    public let lead: Bool?

    public init(
        id: String,
        name: String,
        instructions: String,
        model: String,
        enabled: Bool,
        schedule: BotSchedule,
        grants: [BotToolGrant],
        fileRoot: String?,
        files: BotFileAccess? = nil,
        filesAsk: Bool? = nil,
        budget: BotBudget,
        status: BotStatus,
        teammates: [String]? = nil,
        web: BotWebAccess? = nil,
        notify: Bool? = nil,
        browser: BotBrowserAccess? = nil,
        mac: BotMacAccess? = nil,
        macApps: [BotMacApp]? = nil,
        thinking: BotThinking? = nil,
        images: Bool? = nil,
        warnings: [String]? = nil,
        lead: Bool? = nil
    ) {
        self.id = id
        self.name = name
        self.instructions = instructions
        self.model = model
        self.enabled = enabled
        self.schedule = schedule
        self.grants = grants
        self.fileRoot = fileRoot
        self.files = files
        self.filesAsk = filesAsk
        self.budget = budget
        self.status = status
        self.teammates = teammates
        self.web = web
        self.notify = notify
        self.browser = browser
        self.mac = mac
        self.macApps = macApps
        self.thinking = thinking
        self.images = images
        self.warnings = warnings
        self.lead = lead
    }

    public var draft: BotDraft {
        BotDraft(
            id: id,
            name: name,
            instructions: instructions,
            model: model,
            enabled: enabled,
            schedule: schedule,
            grants: grants,
            fileRoot: fileRoot,
            files: files,
            filesAsk: filesAsk,
            budget: budget,
            teammates: teammates,
            web: web,
            notify: notify,
            browser: browser,
            mac: mac,
            macApps: macApps,
            thinking: thinking,
            images: images
        )
    }

    enum CodingKeys: String, CodingKey {
        case id, name, instructions, model, enabled, schedule, grants, budget, status
        case teammates, web, notify, browser, files, mac, thinking, images, warnings, lead
        case macApps = "mac_apps"
        case fileRoot = "file_root"
        case filesAsk = "files_ask"
    }
}

public struct BotSettings: Decodable, Equatable, Sendable {
    public enum InferencePolicy: String, Codable, Sendable {
        case idle, shared
    }

    public let inferencePolicy: InferencePolicy
    /// The longest message a bot accepts, if the server says.
    public let maxMessageChars: Int?
    /// Missing when the server predates bots that browse and think.
    public let browserActionSeconds: Double?
    /// Missing when the server predates bots that use Mac apps.
    public let macActionSeconds: Double?

    public init(
        inferencePolicy: InferencePolicy = .idle,
        maxMessageChars: Int? = nil,
        browserActionSeconds: Double? = nil,
        macActionSeconds: Double? = nil
    ) {
        self.inferencePolicy = inferencePolicy
        self.maxMessageChars = maxMessageChars
        self.browserActionSeconds = browserActionSeconds
        self.macActionSeconds = macActionSeconds
    }

    /// Whether a new bot may be sent with `browser` and `thinking`.
    public var supportsBrowser: Bool { browserActionSeconds != nil }
    /// Whether a new bot may be sent with `mac` and `macApps`.
    public var supportsMac: Bool { macActionSeconds != nil }

    enum CodingKeys: String, CodingKey {
        case inferencePolicy = "inference_policy"
        case maxMessageChars = "max_message_chars"
        case browserActionSeconds = "browser_action_seconds"
        case macActionSeconds = "mac_action_seconds"
    }
}

public struct BotsOverview: Decodable, Equatable, Sendable {
    public let bots: [BotSummary]
    public let running: Bool
    public let paused: Bool
    public let pendingApprovals: Int
    public let settings: BotSettings

    public init(
        bots: [BotSummary] = [],
        running: Bool = false,
        paused: Bool = false,
        pendingApprovals: Int = 0,
        settings: BotSettings = BotSettings()
    ) {
        self.bots = bots
        self.running = running
        self.paused = paused
        self.pendingApprovals = pendingApprovals
        self.settings = settings
    }

    enum CodingKeys: String, CodingKey {
        case bots, running, paused, settings
        case pendingApprovals = "pending_approvals"
    }
}

public struct BotApproval: Decodable, Equatable, Identifiable, Sendable {
    public struct Call: Decodable, Equatable, Sendable {
        public let botID: String
        /// Missing for tools that are built in rather than offered by a connector.
        public let serverID: String?
        public let tool: String
        public let arguments: JSONValue
        /// What the call does in the server's words, for the main bot's own tools.
        public let summary: String?

        public init(
            botID: String, serverID: String?, tool: String, arguments: JSONValue, summary: String? = nil
        ) {
            self.botID = botID
            self.serverID = serverID
            self.tool = tool
            self.arguments = arguments
            self.summary = summary
        }

        enum CodingKeys: String, CodingKey {
            case tool, arguments, summary
            case botID = "bot_id"
            case serverID = "server_id"
        }
    }

    public let id: String
    public let runID: String
    public let callHash: String
    public let expiresAt: Double
    public let call: Call

    public init(id: String, runID: String, callHash: String, expiresAt: Double, call: Call) {
        self.id = id
        self.runID = runID
        self.callHash = callHash
        self.expiresAt = expiresAt
        self.call = call
    }

    enum CodingKeys: String, CodingKey {
        case id, call
        case runID = "run_id"
        case callHash = "call_hash"
        case expiresAt = "expires_at"
    }
}

public struct BotStep: Decodable, Equatable, Identifiable, Sendable {
    public struct Message: Decodable, Equatable, Sendable {
        public let role: String
        public let content: String
        public let name: String?
        public let toolCalls: [APIToolCall]?

        public init(
            role: String,
            content: String,
            name: String? = nil,
            toolCalls: [APIToolCall]? = nil
        ) {
            self.role = role
            self.content = content
            self.name = name
            self.toolCalls = toolCalls
        }

        enum CodingKeys: String, CodingKey {
            case role, content, name
            case toolCalls = "tool_calls"
        }
    }

    public let seq: Int
    public let state: String
    public let message: Message
    public var id: Int { seq }

    public init(seq: Int, state: String, message: Message) {
        self.seq = seq
        self.state = state
        self.message = message
    }
}

public struct BotRunDetail: Decodable, Equatable, Sendable {
    public let run: BotRun
    public let steps: [BotStep]
    /// What the model has written so far in its current step. Older servers leave it out.
    public let partial: String?

    public init(run: BotRun, steps: [BotStep], partial: String? = nil) {
        self.run = run
        self.steps = steps
        self.partial = partial
    }
}

public struct BotNote: Decodable, Equatable, Identifiable, Sendable {
    public let id: String
    public let content: String

    public init(id: String, content: String) {
        self.id = id
        self.content = content
    }
}

public struct BotTool: Decodable, Equatable, Identifiable, Sendable {
    public let serverID: String
    public let serverName: String
    public let tool: String
    public let description: String?
    public let fingerprint: String
    /// Whether it seems to only look things up. Nil on servers that do not say.
    public let readOnly: Bool?
    public var id: String { "\(serverID)/\(tool)" }

    public init(
        serverID: String,
        serverName: String,
        tool: String,
        description: String?,
        fingerprint: String,
        readOnly: Bool? = nil
    ) {
        self.serverID = serverID
        self.serverName = serverName
        self.tool = tool
        self.description = description
        self.fingerprint = fingerprint
        self.readOnly = readOnly
    }

    enum CodingKeys: String, CodingKey {
        case tool, description, fingerprint
        case serverID = "server_id"
        case serverName = "server_name"
        case readOnly = "read_only"
    }
}

public struct BotToolsResponse: Decodable, Equatable, Sendable {
    public let tools: [BotTool]
    public let errors: [String: String]

    public init(tools: [BotTool] = [], errors: [String: String] = [:]) {
        self.tools = tools
        self.errors = errors
    }
}

/// One entry in the conversation between a bot, its owner, and its teammates.
public struct BotMessage: Decodable, Equatable, Identifiable, Sendable {
    public enum Role: String, Decodable, Sendable {
        case user, bot, peer
    }

    public let id: Int
    public let botID: String
    public let role: Role
    public let sender: String
    public let content: String
    public let runID: String?
    public let createdAt: Double

    public init(
        id: Int,
        botID: String,
        role: Role,
        sender: String,
        content: String,
        runID: String? = nil,
        createdAt: Double
    ) {
        self.id = id
        self.botID = botID
        self.role = role
        self.sender = sender
        self.content = content
        self.runID = runID
        self.createdAt = createdAt
    }

    enum CodingKeys: String, CodingKey {
        case id, role, sender, content
        case botID = "bot_id"
        case runID = "run_id"
        case createdAt = "created_at"
    }
}

/// The stored message and the run that will answer it.
public struct BotMessageReceipt: Decodable, Equatable, Sendable {
    public let message: BotMessage
    public let run: BotRun?

    public init(message: BotMessage, run: BotRun?) {
        self.message = message
        self.run = run
    }
}

public struct BotEvent: Decodable, Equatable, Identifiable, Sendable {
    public enum Kind: String, Decodable, Sendable {
        case approval, finished, failed
    }

    public let id: Int
    public let kind: Kind
    public let botID: String
    public let botName: String
    public let runID: String?
    public let title: String
    public let body: String

    public init(
        id: Int,
        kind: Kind,
        botID: String,
        botName: String,
        runID: String?,
        title: String,
        body: String
    ) {
        self.id = id
        self.kind = kind
        self.botID = botID
        self.botName = botName
        self.runID = runID
        self.title = title
        self.body = body
    }

    enum CodingKeys: String, CodingKey {
        case id, kind, title, body
        case botID = "bot_id"
        case botName = "bot_name"
        case runID = "run_id"
    }
}

public struct BotEventsResponse: Decodable, Equatable, Sendable {
    public let events: [BotEvent]
    public let latest: Int

    public init(events: [BotEvent] = [], latest: Int = 0) {
        self.events = events
        self.latest = latest
    }
}
