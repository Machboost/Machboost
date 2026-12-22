import Foundation
import MachBoostDaemonClient
import Observation

typealias BotSummary = MachBoostDaemonClient.BotSummary
typealias BotDraft = MachBoostDaemonClient.BotDraft
typealias BotRun = MachBoostDaemonClient.BotRun
typealias BotApproval = MachBoostDaemonClient.BotApproval

@MainActor
@Observable
final class BotsModel {
    private(set) var overview: BotsOverview?
    private(set) var approvals: [BotApproval] = []
    private(set) var runs: [String: [BotRun]] = [:]
    private(set) var details: [String: BotRunDetail] = [:]
    private(set) var notes: [String: [BotNote]] = [:]
    private(set) var isUnavailable = false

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

    func refresh(using api: any MachBoostAPIProtocol) async throws {
        let bots = try service(api)
        do {
            let overview = try await bots.bots()
            // Republishing equal values would redraw open editors on every poll.
            if self.overview != overview { self.overview = overview }
            isUnavailable = false
            let approvals = overview.pendingApprovals == 0 ? [] : try await bots.botApprovals()
            if self.approvals != approvals { self.approvals = approvals }
        } catch MachBoostAPIError.server(status: 404, message: _, code: _) {
            isUnavailable = true
        }
    }

    func refresh(botID: String, using api: any MachBoostAPIProtocol) async throws {
        let bots = try service(api)
        let runs = try await bots.botRuns(botID: botID)
        if self.runs[botID] != runs { self.runs[botID] = runs }
        let notes = try await bots.botNotes(botID: botID)
        if self.notes[botID] != notes { self.notes[botID] = notes }
    }

    func loadDetail(runID: String, using api: any MachBoostAPIProtocol) async throws {
        let detail = try await service(api).botRun(id: runID)
        if details[runID] != detail { details[runID] = detail }
    }

    func perform(
        using api: any MachBoostAPIProtocol,
        _ action: @MainActor (any MachBoostBotAPI) async throws -> Void
    ) async throws {
        try await action(service(api))
        try await refresh(using: api)
    }

    func tools(using api: any MachBoostAPIProtocol) async throws -> BotToolsResponse {
        try await service(api).botTools()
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
        return text.unicodeScalars.reduce(into: "") { result, scalar in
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
