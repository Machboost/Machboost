#if DEBUG
import Foundation
import MachBoostDaemonClient

/// In-memory bots for UI tests and design review. Nothing here generates text.
final class UITestBotFixture: @unchecked Sendable {
    static let environmentKey = "MACHBOOST_UI_TEST_BOTS"

    private let lock = NSLock()
    private var bots: [BotSummary]
    private var approvals: [BotApproval]
    private var paused = false
    private var policy = BotSettings.InferencePolicy.idle
    private var notes = [
        BotNote(id: "note_1", content: "Release notes drafted; import tests still failing on Friday.")
    ]

    init(populated: Bool = ProcessInfo.processInfo.environment[environmentKey] == "1") {
        bots = populated ? Self.sampleBots : []
        approvals = populated ? [Self.sampleApproval] : []
    }

    func overview() -> BotsOverview {
        lock.withLock {
            BotsOverview(
                bots: bots,
                running: true,
                paused: paused,
                pendingApprovals: approvals.count,
                settings: BotSettings(inferencePolicy: policy)
            )
        }
    }

    func save(_ draft: BotDraft) {
        lock.withLock {
            let existing = bots.first { $0.id == draft.id }
            let bot = BotSummary(
                id: existing?.id ?? "bot_\(bots.count + 1)",
                name: draft.name,
                instructions: draft.instructions,
                model: draft.model,
                enabled: draft.enabled,
                schedule: draft.schedule,
                grants: draft.grants,
                fileRoot: draft.fileRoot,
                budget: draft.budget ?? Self.budget,
                status: existing?.status ?? BotStatus()
            )
            bots.removeAll { $0.id == bot.id }
            bots.append(bot)
        }
    }

    func setEnabled(id: String, enabled: Bool) {
        guard var draft = lock.withLock({ bots.first { $0.id == id }?.draft }) else { return }
        draft.enabled = enabled
        save(draft)
    }

    func delete(id: String) {
        lock.withLock { bots.removeAll { $0.id == id } }
    }

    func setLastRun(botID: String, state: BotRun.State) {
        lock.withLock {
            guard let index = bots.firstIndex(where: { $0.id == botID }) else { return }
            let bot = bots[index]
            bots[index] = BotSummary(
                id: bot.id,
                name: bot.name,
                instructions: bot.instructions,
                model: bot.model,
                enabled: bot.enabled,
                schedule: bot.schedule,
                grants: bot.grants,
                fileRoot: bot.fileRoot,
                budget: bot.budget,
                status: BotStatus(
                    nextRunAt: bot.status.nextRunAt,
                    lastRun: BotRun(
                        id: "run_\(botID)",
                        botID: botID,
                        trigger: "manual",
                        state: state,
                        queuedAt: Self.now
                    )
                )
            )
        }
    }

    func runs(botID: String) -> [BotRun] {
        lock.withLock { bots.first { $0.id == botID }?.status.lastRun.map { [$0] } ?? [] }
    }

    func run(id: String) throws -> BotRunDetail {
        guard let run = lock.withLock({ bots.compactMap(\.status.lastRun).first { $0.id == id } }) else {
            throw MachBoostAPIError.server(status: 404, message: "run was not found")
        }
        return BotRunDetail(run: run, steps: Self.sampleSteps)
    }

    func pendingApprovals() -> [BotApproval] {
        lock.withLock { approvals }
    }

    func resolve(_ approval: BotApproval) {
        lock.withLock { approvals.removeAll { $0.id == approval.id } }
        setLastRun(botID: approval.call.botID, state: .running)
    }

    func savedNotes() -> [BotNote] {
        lock.withLock { notes }
    }

    func deleteNote(id: String) {
        lock.withLock { notes.removeAll { $0.id == id } }
    }

    func setPaused(_ value: Bool) {
        lock.withLock { paused = value }
    }

    func setPolicy(_ value: BotSettings.InferencePolicy) {
        lock.withLock { policy = value }
    }

    static let tools = BotToolsResponse(tools: [
        BotTool(
            serverID: "mcp_fixture",
            serverName: "Echo connector",
            tool: "find_issues",
            description: "Search open issues.",
            fingerprint: "find-1"
        ),
        BotTool(
            serverID: "mcp_fixture",
            serverName: "Echo connector",
            tool: "add_comment",
            description: "Add a comment to an issue.",
            fingerprint: "comment-1"
        ),
    ])

    private static let now = Date.now.timeIntervalSince1970
    private static let tomorrowMorning = (Calendar.current.nextDate(
        after: .now, matching: DateComponents(hour: 8, minute: 30), matchingPolicy: .nextTime
    ) ?? .now).timeIntervalSince1970
    private static let budget = BotBudget(
        maxSteps: 8,
        maxToolCalls: 16,
        maxTokensPerStep: 1_024,
        maxTokensPerRun: 8_192,
        maxTokensPerDay: 65_536,
        maxActiveSeconds: 600
    )

    private static var sampleBots: [BotSummary] {
        [
            bot(
                "bot_brief",
                example: BotExample.all()[0].draft,
                fileRoot: "/Users/demo/Projects/atlas",
                run: BotRun(
                    id: "run_brief",
                    botID: "bot_brief",
                    trigger: "schedule",
                    state: .succeeded,
                    queuedAt: now - 7_200,
                    startedAt: now - 7_200,
                    finishedAt: now - 7_150,
                    steps: 3,
                    toolCalls: 2,
                    tokens: 412,
                    result: "The import tests now pass. The release notes still need a section on migration, and two TODOs in sync.py are new since yesterday."
                )
            ),
            bot(
                "bot_triage",
                example: BotDraft(
                    name: "Issue triage",
                    instructions: "Find new issues and suggest a first reply for each.",
                    schedule: BotSchedule(kind: .interval, everySeconds: 7_200)
                ),
                grants: [
                    BotToolAccess.read.grant(for: tools.tools[0]),
                    BotToolAccess.ask.grant(for: tools.tools[1]),
                ].compactMap { $0 },
                run: BotRun(
                    id: "run_triage",
                    botID: "bot_triage",
                    trigger: "schedule",
                    state: .waitingApproval,
                    queuedAt: now - 300,
                    startedAt: now - 300,
                    steps: 2,
                    toolCalls: 1,
                    tokens: 188
                )
            ),
            bot(
                "bot_sweep",
                example: BotExample.all()[1].draft,
                enabled: false,
                fileRoot: "/Users/demo/Projects/atlas",
                disabledReason: "disabled after 3 consecutive failures: max_steps reached",
                run: BotRun(
                    id: "run_sweep",
                    botID: "bot_sweep",
                    trigger: "schedule",
                    state: .budgetExceeded,
                    queuedAt: now - 90_000,
                    error: "max_steps reached"
                )
            ),
        ]
    }

    private static func bot(
        _ id: String,
        example: BotDraft,
        enabled: Bool = true,
        grants: [BotToolGrant] = [],
        fileRoot: String? = nil,
        disabledReason: String? = nil,
        run: BotRun
    ) -> BotSummary {
        BotSummary(
            id: id,
            name: example.name,
            instructions: example.instructions,
            model: "qwen2.5:3b",
            enabled: enabled,
            schedule: example.schedule,
            grants: grants,
            fileRoot: fileRoot,
            budget: budget,
            status: BotStatus(
                nextRunAt: enabled ? example.schedule.kind == .daily ? tomorrowMorning : now + 6_900 : nil,
                failures: enabled ? 0 : 3,
                disabledReason: disabledReason,
                lastRun: run
            )
        )
    }

    private static var sampleApproval: BotApproval {
        BotApproval(
            id: "approval_1",
            runID: "run_triage",
            callHash: "fixture",
            expiresAt: now + 86_400,
            call: .init(
                botID: "bot_triage",
                serverID: "mcp_fixture",
                tool: "add_comment",
                arguments: .object([
                    "issue": .number(214),
                    "body": .string("Thanks for the report. Which macOS version are you using?"),
                ])
            )
        )
    }

    private static var sampleSteps: [BotStep] {
        [
            BotStep(
                seq: 1,
                state: "done",
                message: .init(role: "user", content: "Run your task now.")
            ),
            BotStep(
                seq: 2,
                state: "done",
                message: .init(
                    role: "assistant",
                    content: "",
                    toolCalls: [
                        APIToolCall(
                            id: "call_1",
                            type: "function",
                            function: .init(
                                name: "search_files",
                                arguments: .object(["query": .string("TODO")])
                            )
                        )
                    ]
                )
            ),
            BotStep(
                seq: 3,
                state: "done",
                message: .init(
                    role: "tool",
                    content: "sync.py:41: # TODO: retry on conflict\nsync.py:88: # TODO: drop legacy path",
                    name: "search_files"
                )
            ),
            BotStep(
                seq: 4,
                state: "done",
                message: .init(
                    role: "assistant",
                    content: "The import tests now pass. The release notes still need a section on migration, and two TODOs in sync.py are new since yesterday."
                )
            ),
        ]
    }
}

extension UITestMachBoostAPI: MachBoostBotAPI {
    func bots() async throws -> BotsOverview { botFixture.overview() }
    func saveBot(_ draft: BotDraft) async throws { botFixture.save(draft) }
    func setBotEnabled(id: String, enabled: Bool) async throws {
        botFixture.setEnabled(id: id, enabled: enabled)
    }
    func deleteBot(id: String) async throws { botFixture.delete(id: id) }
    func runBot(id: String) async throws { botFixture.setLastRun(botID: id, state: .running) }
    func cancelBotRun(id: String) async throws {
        guard let run = try? botFixture.run(id: id).run else { return }
        botFixture.setLastRun(botID: run.botID, state: .cancelled)
    }
    func botRuns(botID: String) async throws -> [BotRun] { botFixture.runs(botID: botID) }
    func botRun(id: String) async throws -> BotRunDetail { try botFixture.run(id: id) }
    func botApprovals() async throws -> [BotApproval] { botFixture.pendingApprovals() }
    func resolveBotApproval(_ approval: BotApproval, approve: Bool) async throws {
        botFixture.resolve(approval)
    }
    func botNotes(botID: String) async throws -> [BotNote] { botFixture.savedNotes() }
    func deleteBotNote(id: String) async throws { botFixture.deleteNote(id: id) }
    func botTools() async throws -> BotToolsResponse { UITestBotFixture.tools }
    func setBotsPaused(_ paused: Bool) async throws { botFixture.setPaused(paused) }
    func setBotInferencePolicy(_ policy: BotSettings.InferencePolicy) async throws {
        botFixture.setPolicy(policy)
    }
}
#endif
