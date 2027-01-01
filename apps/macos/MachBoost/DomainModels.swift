import Foundation
import MachBoostDaemonClient
import MachBoostPersistence

enum SidebarDestination: Hashable {
    case conversation(UUID)
    case apps
    case bots
    case bot(String)
    case newBot
    case connections
    case extensions
    case models
    case server
    case settings
}

/// The bot that comes with the app. The server uses the same name when it makes it.
enum MainBot {
    static let name = "Mach"
}

/// Which kind of conversation the sidebar lists.
enum SidebarMode: Hashable {
    case chats
    case bots

    /// The list a page belongs to, or nil for pages that belong to neither.
    init?(_ destination: SidebarDestination?) {
        switch destination {
        case .conversation: self = .chats
        case .bots, .bot, .newBot: self = .bots
        default: return nil
        }
    }
}

enum ChatGrouping: String {
    case date
    case folder
}

/// Chats under headings such as "Today", so a long list stays easy to scan.
struct ChatGroup: Identifiable {
    let title: String
    let conversations: [Conversation]
    var id: String { title }

    static func groups(
        _ conversations: [Conversation], now: Date = .now, calendar: Calendar = .current
    ) -> [ChatGroup] {
        let titles = ["Today", "Yesterday", "Previous 7 days", "Previous 30 days", "Older"]
        let grouped = Dictionary(grouping: conversations) { conversation in
            let days = calendar.dateComponents(
                [.day],
                from: calendar.startOfDay(for: conversation.updatedAt),
                to: calendar.startOfDay(for: now)
            ).day ?? 0
            switch days {
            case ...0: return titles[0]
            case 1: return titles[1]
            case ...7: return titles[2]
            case ...30: return titles[3]
            default: return titles[4]
            }
        }
        return titles.compactMap { title in
            grouped[title].map { ChatGroup(title: title, conversations: $0) }
        }
    }

    /// Chats under the folder they work in, the most recently used folder first. Chats
    /// without one, or whose folder was removed, come last.
    static func folders(_ conversations: [Conversation], names: [String: String]) -> [ChatGroup] {
        var order: [String] = []
        var grouped: [String: [Conversation]] = [:]
        var others: [Conversation] = []
        for conversation in conversations {
            guard let name = conversation.workspaceID.flatMap({ names[$0] }) else {
                others.append(conversation)
                continue
            }
            if grouped[name] == nil { order.append(name) }
            grouped[name, default: []].append(conversation)
        }
        let folders = order.map { ChatGroup(title: $0, conversations: grouped[$0] ?? []) }
        return others.isEmpty ? folders : folders + [ChatGroup(title: "No folder", conversations: others)]
    }
}

enum InferenceMode: String, Codable, CaseIterable, Sendable {
    case local
    case team
}

struct InferenceHostOption: Identifiable, Equatable, Sendable {
    static let automaticID = "automatic"
    static let localID = "local"

    let id: String
    let name: String
    let detail: String
    let isOnline: Bool
    let isLoaded: Bool
}

struct TeamHostProfile: Codable, Identifiable, Equatable, Sendable {
    let id: UUID
    var endpoint: URL
    var hostName: String
    var hostVersion: String
    var principalName: String
    var connectedAt: Date
}

enum TeamHostConnectionIssue: Equatable, Sendable {
    case authentication
    case unavailable
}

struct TeamHostSnapshot: Identifiable, Sendable {
    let profile: TeamHostProfile
    var catalog: [CatalogModel]
    var loadedModels: [ModelInstance]
    var metrics: ServerMetrics?
    var roundTripSeconds: Double = 0
    var isOnline: Bool
    var connectionIssue: TeamHostConnectionIssue?
    var lastError: String?
    var updatedAt: Date
    var missedChecks = 0

    var id: UUID { profile.id }
    var activeRequests: Int { metrics?.scheduler.activeRequests ?? 0 }
    var queuedRequests: Int { metrics?.scheduler.queuedRequests ?? 0 }

    func supports(model: String) -> Bool {
        catalog.contains {
            ($0.name == model || $0.repository == model) && $0.cached && $0.support == "ready"
        }
    }

    func hasLoaded(model: String) -> Bool {
        scheduler(model: model) != nil
    }

    func scheduler(model: String) -> ModelInstance.Scheduler? {
        HostRoutingPolicy.instance(of: model, loaded: loadedModels, catalog: catalog)?.scheduler
    }
}

enum HostPoolSettings {
    static let probeTimeout: TimeInterval = 3
    static let missedChecksBeforeOffline = 2
    static let cooldown: TimeInterval = 10
    static let maximumCooldown: TimeInterval = 60
    static let busyCooldown: TimeInterval = 1
    static let deniedFor: TimeInterval = 60
    /// How much each request sharing a batch slows the others.
    static let batchSlowdown = 0.12
    // The same assumptions as `pool_settings.py`, so that both routers choose alike.
    static let typicalAnswerTokens = 256.0
    static let assumedServiceSeconds = 0.75
    static let assumedReadingRate = 1_000.0
    static let charactersPerToken = 4.0
    static let coldLoadSeconds = 8.0
    /// What a conversation is worth to the host that already has it, beyond reading it again.
    static let affinityMargin = 0.25
}

/// Who is responsible for a request that failed.
enum HostOutcome: Equatable, Sendable {
    case hostFailed
    case busy
    case denied
    case requestFailed
    /// The host reported an error that either side may have caused.
    case suspect

    var canRetryElsewhere: Bool { self != .requestFailed }
}

enum HostRoutingPolicy {
    /// A host lists resident models by repository, while people choose an alias.
    static func instance(
        of model: String,
        loaded: [ModelInstance],
        catalog: [CatalogModel]
    ) -> ModelInstance? {
        let names = names(of: model, catalog: catalog)
        return loaded.first { names.contains($0.model) }
    }

    static func shouldIncludeLocal(
        includeLocalInPool: Bool,
        prefersLocal: Bool,
        hasOnlineRemote: Bool
    ) -> Bool {
        includeLocalInPool || prefersLocal || !hasOnlineRemote
    }

    static func score(
        metrics: ServerMetrics?,
        modelLoaded: Bool,
        reservedRequests: Int = 0,
        roundTripSeconds: Double = 0,
        replicas: Int = 1,
        capacity: Int? = nil,
        activeRequests: Int? = nil,
        queuedRequests: Int? = nil,
        names: Set<String> = [],
        typicalServiceSeconds: Double = HostPoolSettings.assumedServiceSeconds,
        promptSeconds: Double = 0
    ) -> Double {
        let active = max(0, activeRequests ?? metrics?.scheduler.activeRequests ?? 0)
        let queued = max(0, queuedRequests ?? metrics?.scheduler.queuedRequests ?? 0)
        let slots = max(1, capacity ?? replicas)
        let service = max(0.05, serviceSeconds(metrics, names: names) ?? typicalServiceSeconds)
        let demand = active + queued + max(0, reservedRequests)
        let sharing = min(demand, slots - 1)
        let perRequest = service * (1 + HostPoolSettings.batchSlowdown * Double(sharing))
        let waiting = max(0, demand - slots + 1)
        let queueDelay = Double(waiting) * perRequest / Double(slots)
        let coldLoadPenalty = modelLoaded ? 0 : HostPoolSettings.coldLoadSeconds
        return max(0, roundTripSeconds) + promptSeconds + perRequest + queueDelay + coldLoadPenalty
    }

    /// Every name one host uses for a model.
    static func names(of model: String, catalog: [CatalogModel]) -> Set<String> {
        catalog.filter { $0.name == model || $0.repository == model }
            .reduce(into: [model]) { names, entry in
                names.insert(entry.name)
                if let repository = entry.repository { names.insert(repository) }
            }
    }

    private static func speed(_ metrics: ServerMetrics?, names: Set<String>) -> ServerMetrics.Operations.Speed? {
        metrics?.operations.byModel?.first { names.contains($0.key) && $0.value.tokensPerSecond > 0 }?.value
    }

    /// Seconds to write a typical answer, or nil while nothing is known about this model there.
    static func serviceSeconds(_ metrics: ServerMetrics?, names: Set<String>) -> Double? {
        guard let operations = metrics?.operations else { return nil }
        if operations.byModel != nil {
            return speed(metrics, names: names).map { HostPoolSettings.typicalAnswerTokens / $0.tokensPerSecond }
        }
        let latency = operations.latencySeconds.p50
        return latency > 0 ? latency : nil
    }

    static func promptSeconds(_ metrics: ServerMetrics?, names: Set<String>, characters: Int) -> Double {
        let rate = speed(metrics, names: names)?.promptTokensPerSecond ?? HostPoolSettings.assumedReadingRate
        return Double(characters) / HostPoolSettings.charactersPerToken / max(1, rate)
    }

    /// A host without history is assumed typical, not fast.
    static func typicalServiceSeconds(_ known: [Double]) -> Double {
        let sorted = known.sorted()
        guard !sorted.isEmpty else { return HostPoolSettings.assumedServiceSeconds }
        let middle = sorted.count / 2
        return sorted.count.isMultiple(of: 2) ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle]
    }

    static func canFailOver(error: Error, emittedOutput: Bool) -> Bool {
        !emittedOutput && outcome(of: error).canRetryElsewhere
    }

    static func outcome(of error: Error) -> HostOutcome {
        if error is CancellationError {
            return .requestFailed
        }
        if let urlError = error as? URLError {
            return urlError.code == .cancelled ? .requestFailed : .hostFailed
        }
        guard let error = error as? MachBoostAPIError else { return .requestFailed }
        switch error {
        case .interrupted, .invalidResponse:
            return .hostFailed
        case .stream:
            return .suspect
        case let .server(status, _, code):
            if ["queue_full", "queue_timeout"].contains(code) || [408, 425, 429].contains(status) {
                return .busy
            }
            if status == 403 {
                return .denied
            }
            return status == 401 || status >= 500 ? .hostFailed : .requestFailed
        }
    }

    static func cooldown(afterFailures failures: Int) -> TimeInterval {
        min(
            HostPoolSettings.maximumCooldown,
            HostPoolSettings.cooldown * pow(2, Double(max(0, failures - 1)))
        )
    }

    /// Reads one host's answer. Hosts end a stream by closing the connection, so
    /// only the final event separates a finished answer from a stopped host.
    @MainActor
    static func readAnswer(
        _ events: AsyncThrowingStream<ChatEvent, Error>,
        onEvent: (ChatEvent) throws -> Void
    ) async throws {
        var receivedDone = false
        for try await event in events {
            try onEvent(event)
            receivedDone = receivedDone || event.done
        }
        // A cancelled stream also ends without a final event.
        try Task.checkCancellation()
        if !receivedDone {
            throw MachBoostAPIError.interrupted
        }
    }
}

enum AssistantTimelineKind: String, Codable, Sendable {
    case reasoning
    case content
    case tools
}

struct AssistantTimelineEntry: Codable, Identifiable, Sendable {
    var id = UUID()
    var kind: AssistantTimelineKind
    var text = ""
    var activities: [CodingToolActivity] = []

    mutating func append(_ value: String) {
        text += value
    }
}

extension Array where Element == AssistantTimelineEntry {
    mutating func appendText(_ text: String, kind: AssistantTimelineKind) {
        guard !text.isEmpty else { return }
        if !isEmpty, self[index(before: endIndex)].kind == kind {
            self[index(before: endIndex)].append(text)
        } else {
            append(AssistantTimelineEntry(kind: kind, text: text))
        }
    }
}

typealias MessageRole = MachBoostPersistence.MessageRole
typealias AttachmentKind = MachBoostPersistence.AttachmentKind
typealias Conversation = MachBoostPersistence.Conversation
typealias ChatMessage = MachBoostPersistence.ChatMessage
typealias ChatAttachment = MachBoostPersistence.ChatAttachment
typealias AttachmentStore = MachBoostPersistence.AttachmentStore
typealias PictureStore = MachBoostPersistence.PictureStore
typealias ConversationExporter = MachBoostPersistence.ConversationExporter

typealias ServerConfiguration = MachBoostDaemonClient.ServerConfiguration
typealias CatalogResponse = MachBoostDaemonClient.CatalogResponse
typealias CatalogModel = MachBoostDaemonClient.CatalogModel
typealias SpeedAddon = MachBoostDaemonClient.SpeedAddon
typealias APIChatMessage = MachBoostDaemonClient.APIChatMessage
typealias APIToolCall = MachBoostDaemonClient.APIToolCall
typealias APIToolDefinition = MachBoostDaemonClient.APIToolDefinition
typealias JSONValue = MachBoostDaemonClient.JSONValue
typealias ChatRequest = MachBoostDaemonClient.ChatRequest
typealias ChatEvent = MachBoostDaemonClient.ChatEvent
typealias GenerationStats = MachBoostDaemonClient.GenerationStats
typealias PullEvent = MachBoostDaemonClient.PullEvent
typealias ModelInstance = MachBoostDaemonClient.ModelInstance
typealias ModelsResponse = MachBoostDaemonClient.ModelsResponse
typealias ModelLoadResponse = MachBoostDaemonClient.ModelLoadResponse
typealias ServerMetrics = MachBoostDaemonClient.ServerMetrics
typealias TeamStatus = MachBoostDaemonClient.TeamStatus
typealias TeamSettings = MachBoostDaemonClient.TeamSettings
typealias TeamKey = MachBoostDaemonClient.TeamKey
typealias TeamConnectResponse = MachBoostDaemonClient.TeamConnectResponse
typealias TeamClient = MachBoostDaemonClient.TeamClient
typealias TeamModelRequest = MachBoostDaemonClient.TeamModelRequest
typealias TraceSummary = MachBoostDaemonClient.TraceSummary
typealias TraceEvaluation = MachBoostDaemonClient.TraceEvaluation
typealias MemorySummary = MachBoostDaemonClient.MemorySummary
typealias MemoriesResponse = MachBoostDaemonClient.MemoriesResponse
typealias CacheMetrics = MachBoostDaemonClient.CacheMetrics
typealias ProviderSummary = MachBoostDaemonClient.ProviderSummary
typealias ProvidersResponse = MachBoostDaemonClient.ProvidersResponse
typealias ConnectorTemplate = MachBoostDaemonClient.ConnectorTemplate
typealias WorkspaceSummary = MachBoostDaemonClient.WorkspaceSummary
typealias WorkspaceResult = MachBoostDaemonClient.WorkspaceResult
typealias ModelPreflightResponse = MachBoostDaemonClient.ModelPreflightResponse
typealias MachBoostAPIError = MachBoostDaemonClient.MachBoostAPIError
typealias MachBoostAPIProtocol = MachBoostDaemonClient.MachBoostAPIProtocol
typealias MachBoostAPI = MachBoostDaemonClient.MachBoostAPI
