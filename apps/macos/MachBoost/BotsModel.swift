import AppKit
import MachBoostDaemonClient
import Observation

typealias BotSummary = MachBoostDaemonClient.BotSummary
typealias BotDraft = MachBoostDaemonClient.BotDraft
typealias BotRun = MachBoostDaemonClient.BotRun
typealias BotApproval = MachBoostDaemonClient.BotApproval
typealias BotMessage = MachBoostDaemonClient.BotMessage

@MainActor
@Observable
final class BotsModel {
    /// How much of a conversation the app loads.
    private static let messageLimit = 200
    /// Enough recent messages to find a bot's latest reply among other entries.
    private static let latestMessageLimit = 20

    private(set) var overview: BotsOverview?
    private(set) var approvals: [BotApproval] = []
    private(set) var runs: [String: [BotRun]] = [:]
    private(set) var details: [String: BotRunDetail] = [:]
    /// Only from servers that have no memory yet.
    private(set) var notes: [String: [BotNote]] = [:]
    private(set) var memories: [String: BotMemoryList] = [:]
    private(set) var messages: [String: [BotMessage]] = [:]
    private(set) var pages: [String: [BotPage]] = [:]
    private(set) var images: [String: BotImageList] = [:]
    /// What the main bot did to other bots, newest first.
    private(set) var changes: [BotChange] = []
    private(set) var fileChanges: [String: [BotFileChange]] = [:]
    /// What the connectors offer, as last heard. Asking them again takes a moment.
    private(set) var connectors: [BotConnector] = []
    private(set) var isUnavailable = false
    /// Older servers run bots but have nowhere to write to them.
    private(set) var hasConversations = true
    /// The bot whose conversation is on screen.
    var openBotID: String?
    let notifier: BotNotifier
    let browsers: BotBrowsers
    let mac: MacControl
    private var latestReplies: [String: BotMessage] = [:]
    private var readMessages: [String: Int]
    private let store: any BotStateStore

    init(
        notificationCenter: any BotNotificationCenter = SilentBotNotificationCenter(),
        store: any BotStateStore = InMemoryBotStateStore(),
        browsers: BotBrowsers? = nil,
        mac: MacControl? = nil
    ) {
        self.browsers = browsers ?? BotBrowsers()
        self.mac = mac ?? MacControl(
            driver: AccessibilityMacDriver(), permission: AccessibilityPermission(),
            watch: SystemMacWatch(), stage: MacOverlay()
        )
        self.store = store
        readMessages = store.readMessages
        notifier = BotNotifier(center: notificationCenter, store: store)
    }

    /// Refresh until the surrounding task ends. Failures wait for the next pass,
    /// because a background poll should never interrupt with an alert.
    func poll(
        every interval: Duration,
        api: @MainActor () -> (any MachBoostAPIProtocol)?
    ) async {
        while !Task.isCancelled {
            if let api = api() {
                try? await refresh(using: api)
            }
            try? await Task.sleep(for: interval)
        }
    }

    /// Keeps the sidebar and notifications current for as long as the app runs.
    func pollInBackground(
        every interval: Duration,
        api: @MainActor () -> (any MachBoostAPIProtocol)?
    ) async {
        while !Task.isCancelled {
            if let api = api() {
                try? await refresh(using: api)
                try? await refreshLatestReplies(using: api)
                try? await notifier.check(using: service(api), isWatching: isWatching)
            }
            try? await Task.sleep(for: interval)
        }
    }

    func refresh(using api: any MachBoostAPIProtocol) async throws {
        let bots = try service(api)
        do {
            let overview = try await bots.bots()
            // Republishing equal values would redraw open editors on every poll.
            if self.overview != overview { self.overview = overview }
            isUnavailable = false
            let approvals = overview.pendingApprovals == 0 ? [] : try await bots.botApprovals()
            if self.approvals != approvals { self.approvals = approvals }
            browsers.update(bots: overview.bots, approvals: approvals)
            mac.update(bots: overview.bots, approvals: approvals)
        } catch MachBoostAPIError.server(status: 404, message: _, code: _) {
            isUnavailable = true
        }
    }

    func refresh(botID: String, using api: any MachBoostAPIProtocol) async throws {
        let bots = try service(api)
        let runs = try await bots.botRuns(botID: botID)
        if self.runs[botID] != runs { self.runs[botID] = runs }
        await refreshMemory(botID: botID, using: api)
    }

    /// Everything the conversation shows, including the steps of a run in progress.
    func refreshConversation(botID: String, using api: any MachBoostAPIProtocol) async throws {
        // Runs first: a run that has just finished has already posted its reply. Both are
        // shown together, or the reply would blink out between the run and the message.
        let runs = try await service(api).botRuns(botID: botID)
        let messages = try await loadMessages(botID: botID, limit: Self.messageLimit, using: api)
        if self.runs[botID] != runs { self.runs[botID] = runs }
        if let messages, self.messages[botID] != messages { self.messages[botID] = messages }
        await refreshMemory(botID: botID, using: api)
        for run in runs
        where run.state.isActive || details[run.id]?.run.state.isActive == true {
            // The second case picks up the last steps of a run that has just ended.
            try await loadDetail(runID: run.id, using: api)
        }
    }

    /// What a bot remembers, or its notes when the server is older.
    func refreshMemory(botID: String, using api: any MachBoostAPIProtocol) async {
        if let memory = api as? any MachBoostBotMemoryAPI, let list = try? await memory.botMemory(botID: botID) {
            if memories[botID] != list { memories[botID] = list }
        } else if memories[botID] == nil, let notes = try? await service(api).botNotes(botID: botID) {
            if self.notes[botID] != notes { self.notes[botID] = notes }
        }
    }

    func setMemory(_ isOn: Bool, botID: String, using api: any MachBoostAPIProtocol) async throws {
        try await (api as? any MachBoostBotMemoryAPI)?.setBotMemory(botID: botID, enabled: isOn)
        await refreshMemory(botID: botID, using: api)
    }

    /// The pictures a bot made, and how far the one it is making has come.
    func refreshImages(botID: String, using api: any MachBoostAPIProtocol) async {
        guard bot(id: botID)?.images != nil, let service = api as? any MachBoostImageAPI,
              let images = try? await service.botImages(botID: botID), self.images[botID] != images
        else { return }
        self.images[botID] = images
    }

    /// The pages and pictures a bot made, files it changed and, for the main bot, what it did to others.
    func refreshWork(botID: String, using api: any MachBoostAPIProtocol) async {
        await refreshImages(botID: botID, using: api)
        if bot(id: botID)?.files != nil, let files = api as? any MachBoostBotFilesAPI,
           let changes = try? await files.botFileChanges(botID: botID), fileChanges[botID] != changes {
            fileChanges[botID] = changes
        }
        guard let crew = api as? any MachBoostBotCrewAPI else { return }
        if let pages = try? await crew.botPages(botID: botID), self.pages[botID] != pages {
            self.pages[botID] = pages
        }
        guard bot(id: botID)?.lead == true else { return }
        if let changes = try? await crew.botChanges(runID: nil), self.changes != changes {
            self.changes = changes
        }
    }

    /// The bot that runs the others, if there is one yet.
    /// The main bot of an earlier version, which had almost no tools.
    var mainBotLacksTools: Bool {
        guard let bot = mainBot else { return false }
        return (bot.web ?? .off) == .off && bot.mac == .off && bot.grants.isEmpty
    }

    var mainBot: BotSummary? { overview?.bots.first { $0.lead == true } }

    /// Older servers have no main bot.
    var supportsMainBot: Bool { overview?.settings.supportsBrowser == true && hasConversations }

    func loadDetail(runID: String, using api: any MachBoostAPIProtocol) async throws {
        let detail = try await service(api).botRun(id: runID)
        if details[runID] != detail { details[runID] = detail }
    }

    /// What a bot is writing, or has just written if its message is not here yet.
    func liveText(runID: String) -> String {
        guard let detail = details[runID] else { return "" }
        if let partial = detail.partial, !partial.isEmpty { return partial }
        guard let last = detail.steps.last?.message, last.role == "assistant",
              last.toolCalls?.isEmpty != false
        else { return "" }
        return last.content
    }

    func send(_ content: String, to botID: String, using api: any MachBoostAPIProtocol) async throws {
        mac.invite(botID)
        let receipt = try await service(api).sendBotMessage(botID: botID, content: content)
        if messages[botID]?.contains(where: { $0.id == receipt.message.id }) != true {
            messages[botID, default: []].append(receipt.message)
        }
        try? await refresh(using: api)
        try? await refreshConversation(botID: botID, using: api)
    }

    func clearMessages(botID: String, forgetting: Bool = false, using api: any MachBoostAPIProtocol) async throws {
        if forgetting, let memory = api as? any MachBoostBotMemoryAPI {
            try await memory.clearBotMessagesAndMemory(botID: botID)
        } else {
            try await service(api).clearBotMessages(botID: botID)
        }
        // The server keeps messages that are still waiting for an answer.
        try await refreshConversation(botID: botID, using: api)
    }

    func perform(
        using api: any MachBoostAPIProtocol,
        _ action: @MainActor (any MachBoostBotAPI) async throws -> Void
    ) async throws {
        try await action(service(api))
        try await refresh(using: api)
    }

    func tools(using api: any MachBoostAPIProtocol) async throws -> BotToolsResponse {
        let found = try await service(api).botTools()
        connectors = BotConnector.grouped(found.tools)
        return found
    }

    func bot(id: String) -> BotSummary? {
        overview?.bots.first { $0.id == id }
    }

    /// Bots that wait for the owner come first, then those that spoke last.
    var byActivity: [BotSummary] {
        let waiting = Set(approvals.map(\.call.botID))
        return (overview?.bots ?? []).filter { $0.lead != true }.sorted { first, second in
            if waiting.contains(first.id) != waiting.contains(second.id) { return waiting.contains(first.id) }
            let times = [first, second].map { latestReplies[$0.id]?.createdAt ?? 0 }
            return times[0] == times[1] ? first.name < second.name : times[0] > times[1]
        }
    }

    // MARK: Unread replies

    func latestReply(botID: String) -> BotMessage? {
        latestReplies[botID]
    }

    func isUnread(botID: String) -> Bool {
        guard let latest = latestReplies[botID] else { return false }
        return latest.id > readMessages[botID, default: 0]
    }

    /// Record the open conversation as read, but only while someone can see it.
    func markReadIfWatching(botID: String) {
        guard isWatching(botID), isUnread(botID: botID), let latest = latestReplies[botID] else { return }
        readMessages[botID] = latest.id
        store.readMessages = readMessages
    }

    private func isWatching(_ botID: String) -> Bool {
        openBotID == botID && NSApplication.shared.isActive
    }

    private func refreshLatestReplies(using api: any MachBoostAPIProtocol) async throws {
        for bot in overview?.bots ?? [] where hasConversations {
            _ = try await loadMessages(botID: bot.id, limit: Self.latestMessageLimit, using: api)
        }
    }

    /// Nil when the server has no conversations.
    private func loadMessages(
        botID: String,
        limit: Int,
        using api: any MachBoostAPIProtocol
    ) async throws -> [BotMessage]? {
        do {
            let messages = try await service(api).botMessages(botID: botID, limit: limit)
            if !hasConversations { hasConversations = true }
            let latest = messages.last { $0.role == .bot }
            if latestReplies[botID] != latest { latestReplies[botID] = latest }
            markReadIfWatching(botID: botID)
            return messages
        } catch let error as MachBoostAPIError where error.isMissingEndpoint {
            hasConversations = false
            return nil
        }
    }

    private func service(_ api: any MachBoostAPIProtocol) throws -> any MachBoostBotAPI {
        guard let bots = api as? any MachBoostBotAPI else {
            throw MachBoostAPIError.server(status: 501, message: "Bots are unavailable.")
        }
        return bots
    }
}

/// A ready-made starting point. None of these can change files or reach the network.
struct BotExample: Identifiable, Equatable {
    let title: String
    let summary: String
    let symbol: String
    let needsFolder: Bool
    let draft: BotDraft
    var id: String { title }

    static func all(timezone: String = TimeZone.current.identifier) -> [BotExample] {
        [
            BotExample(
                title: "Morning project brief",
                summary: "Reads one folder each weekday and tells you where things stand.",
                symbol: "sun.max",
                needsFolder: true,
                draft: BotDraft(
                    name: "Morning project brief",
                    instructions: """
                    Look through the notes, README, and to-do files in the folder. \
                    Compare them with your saved notes from earlier runs. Reply with what \
                    changed, what looks unfinished, and up to three things worth doing today. \
                    Then save one short note about where things stand.
                    """,
                    schedule: BotSchedule(
                        kind: .daily,
                        at: "08:30",
                        weekdays: Array(0 ... 4),
                        timezone: timezone
                    )
                )
            ),
            BotExample(
                title: "Weekly TODO sweep",
                summary: "Finds TODO and FIXME comments every Monday and picks the top five.",
                symbol: "checklist",
                needsFolder: true,
                draft: BotDraft(
                    name: "Weekly TODO sweep",
                    instructions: """
                    Search the folder for TODO and FIXME. Read enough around each one to \
                    understand it. Reply with the five most important, each with its file, \
                    line, and one sentence on why it matters.
                    """,
                    schedule: BotSchedule(
                        kind: .daily,
                        at: "09:00",
                        weekdays: [0],
                        timezone: timezone
                    )
                )
            ),
            BotExample(
                title: "Daily practice question",
                summary: "Asks you one new question a day. Needs no access to anything.",
                symbol: "graduationcap",
                needsFolder: false,
                draft: BotDraft(
                    name: "Daily practice question",
                    instructions: """
                    Write one practice question about general programming that I can answer in \
                    ten minutes, followed by a short hint. Do not repeat a topic from your \
                    saved notes. Then save a note with today's topic.
                    """,
                    schedule: BotSchedule(kind: .daily, at: "12:00", timezone: timezone)
                )
            ),
        ]
    }
}

enum BotFormat {
    static let webTool = "read_web_page"
    static let webSearchTool = "web_search"
    static let filesServerID = "files"
    private static let webServerID = "web"

    /// Built-in web reading. A connector's tool may share the name but not the source.
    static func isWebPage(_ call: BotApproval.Call) -> Bool {
        call.tool == webTool && (call.serverID ?? webServerID) == webServerID
    }

    static func isWebSearch(_ call: BotApproval.Call) -> Bool {
        call.tool == webSearchTool && (call.serverID ?? webServerID) == webServerID
    }

    static let weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    static func schedule(_ schedule: BotSchedule) -> String {
        switch schedule.kind {
        case .manual:
            return "Only when you run it"
        case .interval:
            let interval = BotInterval(seconds: schedule.everySeconds ?? 0)
            return interval.count == 1
                ? "Every \(interval.unit.singular)"
                : "Every \(interval.count) \(interval.unit.rawValue)"
        case .daily:
            let time = schedule.at ?? ""
            switch schedule.weekdays {
            case Array(0 ... 6): return "Every day at \(time)"
            case Array(0 ... 4): return "Weekdays at \(time)"
            default:
                let days = schedule.weekdays.filter(weekdays.indices.contains).map { weekdays[$0] }
                return "\(days.joined(separator: ", ")) at \(time)"
            }
        }
    }

    static func web(_ access: BotWebAccess) -> String {
        switch access {
        case .off: "Off"
        case .ask: "Asks before each search and page"
        case .known: "Searches, and asks about addresses nobody gave it"
        case .allow: "Searches and reads without asking"
        }
    }

    /// One line on what a bot can reach, for the conversation.
    static func access(_ bot: BotSummary) -> String {
        access(
            fileRoot: bot.fileRoot, web: bot.web ?? .off,
            tools: bot.grants.count, teammates: bot.teammates?.count ?? 0, browser: bot.browser ?? .off,
            mac: bot.mac ?? .off, images: bot.images == true, files: bot.files ?? .read, filesAsk: bot.filesAsk ?? true
        )
    }

    static func access(
        fileRoot: String?, web: BotWebAccess, tools: Int = 0, teammates: Int = 0, browser: BotBrowserAccess = .off,
        mac: BotMacAccess = .off, images: Bool = false, files: BotFileAccess = .read, filesAsk: Bool = true
    ) -> String {
        var parts: [String] = []
        if let fileRoot {
            parts.append("\(Self.files(files, asks: filesAsk)) \(URL(fileURLWithPath: fileRoot).lastPathComponent)")
        }
        switch web {
        case .ask: parts.append("Web, asks first")
        case .known, .allow: parts.append("Web")
        case .off: break
        }
        switch browser {
        case .ask: parts.append("Browser, asks first")
        case .act: parts.append("Browser")
        case .off: break
        }
        if mac != .off { parts.append(mac == .ask ? "Mac apps, asks first" : "Mac apps") }
        if images { parts.append("Pictures") }
        if tools > 0 { parts.append(count(tools, "tool")) }
        if teammates > 0 { parts.append(count(teammates, "teammate")) }
        return parts.isEmpty ? "Add a folder or web access" : parts.joined(separator: " · ")
    }

    static func files(_ access: BotFileAccess, asks: Bool) -> String {
        switch access {
        case .read: "Reads"
        case .edit: asks ? "Asks to edit" : "Edits"
        case .run: asks ? "Asks to edit and run in" : "Edits and runs in"
        }
    }

    /// The same in few words, for the end of a row.
    static func folderAccess(_ access: BotFileAccess, asks: Bool) -> String {
        switch access {
        case .read: "Only reads"
        case .edit: asks ? "Asks to edit" : "Edits"
        case .run: asks ? "Asks to edit and run" : "Edits and runs"
        }
    }

    static func count(_ value: Int, _ noun: String) -> String {
        "\(value) \(noun)\(value == 1 ? "" : "s")"
    }

    static func trigger(_ run: BotRun) -> String {
        switch run.trigger {
        case "schedule": "Scheduled"
        case "message": "From your chat"
        case "teammate": "Asked by a teammate"
        default: "Started by you"
        }
    }

    /// Exactly what an approval covers. Invisible characters are spelled out,
    /// because they could make the text read differently from what would be sent.
    static func arguments(_ value: JSONValue) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        guard
            let data = try? encoder.encode(value),
            let text = String(data: data, encoding: .utf8)
        else {
            return "The arguments could not be displayed."
        }
        return visible(text)
    }

    /// The whole address of a page a bot wants to read, or nil if the call holds
    /// anything else that would have to be shown too.
    static func webAddress(_ call: BotApproval.Call) -> String? {
        guard isWebPage(call), case let .object(values) = call.arguments, values.count == 1,
              case let .string(address) = values["url"]
        else { return nil }
        return address
    }

    /// One line per value, with nothing left out. Values with structure stay as JSON.
    static func lines(_ value: JSONValue) -> String? {
        guard case let .object(values) = value else { return nil }
        return values.sorted { $0.key < $1.key }.map { key, value in
            let text = if case let .string(text) = value { visible(text) } else { arguments(value) }
            return "\(visible(key)): \(text)"
        }
        .joined(separator: "\n")
    }

    static func visible(_ text: String) -> String {
        text.unicodeScalars.reduce(into: "") { result, scalar in
            if scalar.properties.generalCategory == .format {
                result += "\\u{\(String(scalar.value, radix: 16))}"
            } else {
                result.unicodeScalars.append(scalar)
            }
        }
    }

    private static let limits = [
        "max_steps": "step limit",
        "max_tool_calls": "tool call limit",
        "max_tokens_per_step": "reply length limit",
        "max_tokens_per_run": "token limit for one run",
        "max_tokens_per_day": "daily token limit",
        "max_active_seconds": "time limit",
        "max_prompt_chars": "reading limit",
    ]

    /// Server messages name limits by their setting, which means little here.
    static func problem(_ message: String) -> String {
        let text = limits.reduce(message) {
            $0.replacingOccurrences(of: "\($1.key) reached", with: "\($1.value) reached")
        }
        return text.prefix(1).uppercased() + text.dropFirst()
    }

    /// Today's messages show only the time.
    static func time(_ seconds: Double) -> String {
        let date = Date(timeIntervalSince1970: seconds)
        return Calendar.current.isDateInToday(date)
            ? date.formatted(date: .omitted, time: .shortened) : Self.date(seconds)
    }

    static func date(_ seconds: Double) -> String {
        Date(timeIntervalSince1970: seconds)
            .formatted(.dateTime.weekday(.abbreviated).day().month(.abbreviated).hour().minute())
    }
}

struct BotInterval: Equatable {
    enum Unit: String, CaseIterable, Identifiable {
        case minutes, hours, days

        var id: String { rawValue }
        var singular: String { String(rawValue.dropLast()) }

        var seconds: Int {
            switch self {
            case .minutes: 60
            case .hours: 3_600
            case .days: 86_400
            }
        }
    }

    var count: Int
    var unit: Unit

    init(count: Int, unit: Unit) {
        self.count = count
        self.unit = unit
    }

    init(seconds: Int) {
        let unit = [Unit.days, .hours].first {
            seconds >= $0.seconds && seconds.isMultiple(of: $0.seconds)
        } ?? .minutes
        self.init(count: max(1, seconds / unit.seconds), unit: unit)
    }

    var seconds: Int { count * unit.seconds }
}

/// How the editor presents a grant. Anything that can change data always asks.
enum BotToolAccess: String, CaseIterable, Identifiable {
    case off = "Off"
    case ask = "Ask me every time"
    case read = "Read without asking"

    var id: String { rawValue }

    init(grant: BotToolGrant?) {
        guard let grant else {
            self = .off
            return
        }
        self = grant.effect == "read" && grant.mode == "allow" ? .read : .ask
    }

    func grant(for tool: BotTool) -> BotToolGrant? {
        guard self != .off else { return nil }
        return BotToolGrant(
            serverID: tool.serverID,
            tool: tool.tool,
            effect: self == .read ? "read" : "write",
            mode: self == .read ? "allow" : "ask",
            fingerprint: tool.fingerprint
        )
    }
}
