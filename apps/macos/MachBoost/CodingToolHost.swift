import Darwin
import Foundation
import MachBoostDaemonClient

/// What running a tool does to the outside. The app decides on this, which comes from
/// the tool host, and never on anything the model says about its own call.
enum CodingToolEffect: String, Decodable, Sendable {
    case read
    case edit
    case command
    case network
    /// Reported by a newer host. Treated as needing approval.
    case unknown

    init(from decoder: Decoder) throws {
        self = Self(rawValue: try decoder.singleValueContainer().decode(String.self)) ?? .unknown
    }
}

/// The tools for one repository and the prompt that explains how to work in it.
struct CodingToolbox: Decodable, Sendable {
    struct Tool: Decodable, Sendable {
        struct Definition: Decodable, Sendable {
            struct Function: Decodable, Sendable {
                let name: String
                let description: String?
                let parameters: JSONValue
            }

            let function: Function
        }

        let effect: CodingToolEffect
        /// The same call gives the same result until something changes.
        let repeatable: Bool
        let definition: Definition
    }

    private static let policyMark = "{policy}"

    let tools: [Tool]
    let sandbox: CodingSandboxStatus
    private let prompt: String

    init(tools: [Tool], prompt: String, sandbox: CodingSandboxStatus) {
        self.tools = tools
        self.prompt = prompt
        self.sandbox = sandbox
    }

    func definitions(for mode: CodingPermissionMode) -> [APIToolDefinition] {
        tools
            .filter { mode != .plan || !CodingPermissions.isDeniedInPlanMode($0.effect) }
            .map { tool in
                let function = tool.definition.function
                return APIToolDefinition(function: .init(
                    name: function.name,
                    description: function.description,
                    parameters: function.parameters
                ))
            }
    }

    func prompt(for mode: CodingPermissionMode) -> String {
        guard let mark = prompt.range(of: Self.policyMark) else { return prompt }
        return prompt.replacingCharacters(in: mark, with: mode.policy)
    }

    var repeatableTools: Set<String> {
        Set(tools.filter(\.repeatable).map(\.definition.function.name))
    }

    /// Roughly what the tools and the prompt add to every request.
    func byteCount(for mode: CodingPermissionMode) -> Int {
        prompt(for: mode).utf8.count
            + ((try? JSONEncoder().encode(definitions(for: mode)).count) ?? 0)
    }
}

/// Exactly what a call would do. Nothing has happened yet.
struct PreparedToolCall: Decodable, Equatable, Sendable {
    let name: String
    let effect: CodingToolEffect
    /// It touches a file that usually holds passwords or keys.
    let sensitive: Bool
    let title: String
    /// Everything there is to approve, including the full change to every file.
    let description: String
    let token: String
    let error: String?
}

struct CodingFileChange: Codable, Hashable, Sendable {
    let path: String
    let patch: String
}

/// Runs coding tools for one repository.
protocol CodingToolService: Sendable {
    func open() async throws -> CodingToolbox
    func prepare(_ call: APIToolCall) async throws -> PreparedToolCall
    func run(
        _ call: APIToolCall,
        approving prepared: PreparedToolCall,
        onOutput: @escaping @Sendable (String) -> Void
    ) async throws -> CodingToolResult
    /// Opens one thing the sandbox refused. Only ever called with the person's answer.
    func allow(_ access: CodingBlockedAccess, scope: CodingSandboxScope) async throws -> CodingSandboxStatus
    func setSandbox(active: Bool) async throws -> CodingSandboxStatus
    func forgetSandboxAccess() async throws -> CodingSandboxStatus
}

enum CodingToolHostError: LocalizedError, Equatable {
    case couldNotStart(String)
    case stopped
    case failed(String)
    /// A command failed, and the sandbox had refused it something.
    case blocked(String, [CodingBlockedAccess])

    var errorDescription: String? {
        switch self {
        case let .couldNotStart(reason):
            "MachBoost could not start its coding tools." + (reason.isEmpty ? "" : " \(reason)")
        case .stopped:
            "The coding tools stopped unexpectedly. MachBoost starts them again for the next step."
        case let .failed(message), let .blocked(message, _):
            message
        }
    }
}

struct CodingHostLaunch: Sendable {
    let executable: URL
    let arguments: [String]
    let workingDirectory: URL
    let environment: [String: String]
}

/// Talks to `machboost.coding_host`, which is the same harness the command line uses.
///
/// It starts when it is needed and again after a crash. The process ends, with
/// everything it started, as soon as this object or the app goes away.
actor CodingToolHost: CodingToolService {
    private struct Request<Params: Encodable>: Encodable {
        let id: Int
        let method: String
        let params: Params
    }

    private struct Call: Encodable {
        let call: APIToolCall
        var token: String?
    }

    private struct Target: Encodable { let target: Int }

    private struct Answer: Encodable {
        struct Access: Encodable {
            let kind: String
            let target: String
        }

        let access: Access
        let scope: CodingSandboxScope
    }

    private struct SandboxChange: Encodable {
        var active: Bool?
        var forget: Bool?
    }

    private struct Empty: Codable {}

    private struct Reply<Value: Decodable>: Decodable {
        let result: Value?
        let error: String?
    }

    private struct Header: Decodable {
        let id: Int?
        let event: String?
        let text: String?
    }

    private struct Outcome: Decodable {
        let status: String
        let name: String
        let content: String
        let changes: [CodingFileChange]
        let blocked: [CodingBlockedAccess]?
    }

    private struct Jobs: Decodable {
        struct Job: Decodable { let id: String }
        let jobs: [Job]
    }

    private struct Waiting {
        let continuation: CheckedContinuation<Data, Error>
        let onOutput: (@Sendable (String) -> Void)?
    }

    private static let startTimeout = Duration.seconds(20)
    private static let maximumErrorCharacters = 600

    private let root: String
    private let launch: CodingHostLaunch
    private var connection: Connection?
    private var generation = 0
    private var waiting: [Int: Waiting] = [:]
    private var lastID = 0

    init(root: String, launch: CodingHostLaunch) {
        self.root = root
        self.launch = launch
    }

    func open() async throws -> CodingToolbox {
        try await request("open", Empty(), timeout: Self.startTimeout)
    }

    func prepare(_ call: APIToolCall) async throws -> PreparedToolCall {
        try await request("prepare", Call(call: call))
    }

    func run(
        _ call: APIToolCall,
        approving prepared: PreparedToolCall,
        onOutput: @escaping @Sendable (String) -> Void
    ) async throws -> CodingToolResult {
        let outcome: Outcome = try await request(
            "run", Call(call: call, token: prepared.token), onOutput: onOutput
        )
        guard outcome.status == "done" else {
            let blocked = outcome.blocked ?? []
            throw blocked.isEmpty
                ? CodingToolHostError.failed(outcome.content) : .blocked(outcome.content, blocked)
        }
        return CodingToolResult(
            callID: call.id, name: outcome.name, content: outcome.content, changes: outcome.changes
        )
    }

    func allow(_ access: CodingBlockedAccess, scope: CodingSandboxScope) async throws -> CodingSandboxStatus {
        try await request("allow", Answer(access: .init(kind: access.kind, target: access.target), scope: scope))
    }

    func setSandbox(active: Bool) async throws -> CodingSandboxStatus {
        try await request("sandbox", SandboxChange(active: active))
    }

    func forgetSandboxAccess() async throws -> CodingSandboxStatus {
        try await request("sandbox", SandboxChange(forget: true))
    }

    /// Whether closing this host would interrupt something.
    func isBusy() async -> Bool {
        guard connection != nil else { return false }
        guard waiting.isEmpty else { return true }
        let jobs: Jobs? = try? await request("jobs", Empty(), timeout: Self.startTimeout)
        return jobs?.jobs.isEmpty == false
    }

    func close() {
        connection?.close()
        connection = nil
        fail(with: CancellationError())
    }

    private func request<Params: Encodable & Sendable, Value: Decodable>(
        _ method: String,
        _ params: Params,
        timeout: Duration? = nil,
        onOutput: (@Sendable (String) -> Void)? = nil
    ) async throws -> Value {
        try Task.checkCancellation()
        let connection = try connected()
        lastID += 1
        let id = lastID
        var line = try JSONEncoder().encode(Request(id: id, method: method, params: params))
        line.append(UInt8(ascii: "\n"))
        let deadline = timeout.map { timeout in
            Task {
                try await Task.sleep(for: timeout)
                self.giveUp(on: id)
            }
        }
        defer { deadline?.cancel() }
        let data = try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                waiting[id] = Waiting(continuation: continuation, onOutput: onOutput)
                do {
                    try connection.send(line)
                } catch {
                    waiting.removeValue(forKey: id)?.continuation.resume(throwing: CodingToolHostError.stopped)
                }
            }
        } onCancel: {
            Task { await self.cancel(id) }
        }
        let reply = try JSONDecoder().decode(Reply<Value>.self, from: data)
        if let result = reply.result { return result }
        throw CodingToolHostError.failed(reply.error ?? "The coding tools gave no answer.")
    }

    private func connected() throws -> Connection {
        if let connection { return connection }
        generation += 1
        let current = generation
        let connection: Connection
        do {
            connection = try Connection(launch: launch, root: root)
        } catch {
            throw CodingToolHostError.couldNotStart(error.localizedDescription)
        }
        self.connection = connection
        Task { [weak self] in
            for await line in connection.lines { await self?.receive(line) }
            await self?.ended(current)
        }
        return connection
    }

    private func receive(_ line: Data) {
        guard let header = try? JSONDecoder().decode(Header.self, from: line), let id = header.id else { return }
        if header.event != nil {
            if let text = header.text { waiting[id]?.onOutput?(text) }
            return
        }
        waiting.removeValue(forKey: id)?.continuation.resume(returning: line)
    }

    private func ended(_ generation: Int) {
        guard generation == self.generation, let connection else { return }
        self.connection = nil
        let reason = String(connection.errorOutput.suffix(Self.maximumErrorCharacters))
            .trimmingCharacters(in: .whitespacesAndNewlines)
        connection.close()
        // Without a single answer it never worked, so say why instead of promising a retry.
        fail(with: connection.hasAnswered ? CodingToolHostError.stopped : .couldNotStart(reason))
    }

    private func fail(with error: Error) {
        let left = waiting.values
        waiting.removeAll()
        left.forEach { $0.continuation.resume(throwing: error) }
    }

    private func giveUp(on id: Int) {
        guard waiting[id] != nil else { return }
        close(with: CodingToolHostError.couldNotStart("They did not answer in time."))
    }

    private func close(with error: Error) {
        connection?.close()
        connection = nil
        fail(with: error)
    }

    private func cancel(_ id: Int) {
        guard waiting[id] != nil, let connection else { return }
        lastID += 1
        guard var line = try? JSONEncoder().encode(
            Request(id: lastID, method: "cancel", params: Target(target: id))
        ) else { return }
        line.append(UInt8(ascii: "\n"))
        try? connection.send(line)
    }

    deinit { connection?.close() }
}

/// One running host process and its pipes.
private final class Connection: @unchecked Sendable {
    let lines: AsyncStream<Data>
    private let process = Process()
    private let input = Pipe()
    private let output = Pipe()
    private let errors = Pipe()
    private let lock = NSLock()
    private var buffer = Data()
    private var errorText = ""
    private var answered = false
    private var isClosed = false

    init(launch: CodingHostLaunch, root: String) throws {
        let (lines, continuation) = AsyncStream<Data>.makeStream()
        self.lines = lines
        process.executableURL = launch.executable
        process.arguments = launch.arguments + ["-m", "machboost.coding_host", "--root", root]
        process.currentDirectoryURL = launch.workingDirectory
        process.environment = launch.environment
        process.standardInput = input
        process.standardOutput = output
        process.standardError = errors
        // Writing to a host that has just died must fail, not end the app.
        _ = fcntl(input.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
        output.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty else {
                handle.readabilityHandler = nil
                continuation.finish()
                return
            }
            self?.split(data).forEach { continuation.yield($0) }
        }
        errors.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty else {
                handle.readabilityHandler = nil
                return
            }
            self?.lock.withLock {
                self?.errorText += String(decoding: data, as: UTF8.self)
                self?.errorText = String(self?.errorText.suffix(4_000) ?? "")
            }
        }
        do {
            try process.run()
        } catch {
            output.fileHandleForReading.readabilityHandler = nil
            errors.fileHandleForReading.readabilityHandler = nil
            continuation.finish()
            throw error
        }
    }

    var errorOutput: String { lock.withLock { errorText } }
    var hasAnswered: Bool { lock.withLock { answered } }

    func send(_ line: Data) throws {
        try input.fileHandleForWriting.write(contentsOf: line)
    }

    /// The host stops everything it runs when its input closes.
    func close() {
        let first = lock.withLock {
            defer { isClosed = true }
            return !isClosed
        }
        if first { try? input.fileHandleForWriting.close() }
    }

    private func split(_ data: Data) -> [Data] {
        lock.withLock {
            answered = true
            buffer.append(data)
            var parts = buffer.split(separator: UInt8(ascii: "\n"), omittingEmptySubsequences: false)
            buffer = Data(parts.removeLast())
            return parts.map { Data($0) }
        }
    }
}

/// Keeps one tool host per conversation, so that background commands and what the model
/// has read survive from one message to the next.
@MainActor
final class CodingHostPool {
    private struct Key: Hashable {
        let conversation: UUID
        let root: String
    }

    private let makeLaunch: () throws -> CodingHostLaunch
    private var hosts: [Key: CodingToolHost] = [:]

    init(makeLaunch: @escaping () throws -> CodingHostLaunch) {
        self.makeLaunch = makeLaunch
    }

    func host(conversation: UUID, root: String) throws -> any CodingToolService {
        let key = Key(conversation: conversation, root: root)
        if let host = hosts[key] { return host }
        let host: CodingToolHost
        do {
            host = CodingToolHost(root: root, launch: try makeLaunch())
        } catch {
            throw CodingToolHostError.couldNotStart(error.localizedDescription)
        }
        closeIdleHosts()
        hosts[key] = host
        return host
    }

    /// Other conversations start theirs again when they need it.
    private func closeIdleHosts() {
        for (key, host) in hosts {
            Task {
                guard await !host.isBusy() else { return }
                await host.close()
                if hosts[key] === host { hosts[key] = nil }
            }
        }
    }
}
