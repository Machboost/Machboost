#if DEBUG
import Foundation
import MachBoostDaemonClient
import SwiftUI

/// In-memory bots for UI tests and design review. Nothing here generates text,
/// reaches the network, or posts a real notification.
final class UITestBotFixture: @unchecked Sendable {
    /// `1` starts with sample bots, `many` adds a crowd of them, `legacy` also behaves like a server without conversations.
    static let environmentKey = "MACHBOOST_UI_TEST_BOTS"

    static let isActive = environment("MACHBOOST_UI_TESTING") == "1"
    /// The state to open for a snapshot, such as `share` or `runs`.
    static let screen = isActive ? environment("MACHBOOST_UI_TEST_BOTS_SCREEN") : ""
    /// Which part of the editor a snapshot shows.
    static let editorAnchor: UnitPoint = switch screen {
    case "editor-middle": .center
    case "editor-end": .bottom
    default: .top
    }
    static let botID = environment("MACHBOOST_UI_TEST_BOT_ID", default: "bot_brief")
    /// Puts the selected bot in a run state, such as `running` or `waiting_bot`.
    private static let runState = BotRun.State(rawValue: environment("MACHBOOST_UI_TEST_BOT_STATE"))
    /// Adds an event after launch and acts as if its notification was clicked.
    fileprivate static let clicksNotification = environment("MACHBOOST_UI_TEST_NOTIFICATION_CLICK") == "1"
    fileprivate static let blocksNotifications = environment("MACHBOOST_UI_TEST_NOTIFICATIONS") == "blocked"
    /// Long enough for a slow Mac to look at the reply while it is written.
    private static let replyDelay: TimeInterval = 6
    /// Long enough for a test to close the window first.
    private static let eventDelay: TimeInterval = 6

    private let isLegacy: Bool
    private let startedAt = Date.now
    private let lock = NSLock()
    private var bots: [BotSummary]
    private var approvals: [BotApproval]
    private var changes: [BotChange] = []
    private var messages: [BotMessage]
    private var earlierRuns: [BotRun]
    private var replies: [String: Date] = [:]
    private var paused = false
    private var policy = BotSettings.InferencePolicy.idle
    private var memoryOn = true
    private var memories = [
        BotMemory(id: "memory_1", content: "I run a small bakery with my brother Tomas.", words: "work family", saidAt: Date.now.timeIntervalSince1970 - 40 * 86_400),
        BotMemory(id: "memory_2", content: "Please keep answers short, I read them on my phone.", words: "style", saidAt: Date.now.timeIntervalSince1970 - 30 * 86_400, shared: true),
        BotMemory(id: "memory_3", content: "Our flour comes on Tuesdays.", words: "delivery", saidAt: Date.now.timeIntervalSince1970 - 20 * 86_400, replacedAt: Date.now.timeIntervalSince1970 - 2 * 86_400),
        BotMemory(id: "memory_4", content: "The flour comes on Fridays now.", words: "delivery", saidAt: Date.now.timeIntervalSince1970 - 2 * 86_400),
        BotMemory(id: "memory_5", content: "Release notes drafted; import tests still failing on Friday.", source: .noted, saidAt: Date.now.timeIntervalSince1970 - 86_400),
        BotMemory(id: "memory_6", content: "The retry guide now recommends waiting 30 seconds.", source: .noted, saidAt: Date.now.timeIntervalSince1970 - 3_600, held: true)
    ]

    init(mode: String = environment(environmentKey)) {
        let isPopulated = !mode.isEmpty
        isLegacy = mode == "legacy"
        bots = isPopulated ? Self.sampleBots(isLegacy: mode == "legacy") : []
        approvals = isPopulated ? [Self.sampleApproval] : []
        messages = isPopulated ? Self.sampleMessages : []
        earlierRuns = isPopulated ? [Self.chatRun] : []
        if mode == "many" { addCrowd() }
        guard isPopulated, let state = Self.runState else { return }
        setLastRun(botID: Self.botID, state: state)
        if state == .waitingApproval {
            approvals.append(Self.runsCommands ? Self.fileApproval : Self.webApproval(botID: Self.botID))
        }
    }

    /// Enough bots to overflow the sidebar, with names of every length.
    private func addCrowd() {
        let names = ["Invoice checker", "Reading list", "Quarterly numbers for the northern region team", "Chef", "Travel"]
        for index in 0 ..< 30 {
            let name = "\(names[index % names.count]) \(index + 1)"
            let id = save(BotDraft(name: name, instructions: "Help with \(name).", model: "qwen2.5:3b", teammates: [], web: .off))
            if index.isMultiple(of: 2) {
                _ = append("Here is what I found about \(name). It is longer than one row.", botID: id, role: .bot, sender: id, runID: nil)
            }
        }
    }

    private static func environment(_ key: String, default value: String = "") -> String {
        ProcessInfo.processInfo.environment[key, default: value]
    }

    @MainActor
    static func makeModel() -> BotsModel {
        let store = InMemoryBotStateStore()
        if clicksNotification || blocksNotifications { store.notificationsOn = true }
        // The first sample conversation has been read; the second has a new reply.
        store.readMessages = ["bot_brief": 100]
        return BotsModel(notificationCenter: UITestBotNotificationCenter(), store: store)
    }

    func overview() -> BotsOverview {
        settle()
        return lock.withLock {
            BotsOverview(
                bots: bots,
                running: true,
                paused: paused,
                pendingApprovals: approvals.count,
                settings: BotSettings(inferencePolicy: policy, browserActionSeconds: isLegacy ? nil : 60, macActionSeconds: isLegacy ? nil : 60)
            )
        }
    }

    func save(_ draft: BotDraft) -> String {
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
                files: isLegacy ? nil : draft.files ?? .read,
                filesAsk: isLegacy ? nil : draft.filesAsk ?? true,
                budget: draft.budget ?? Self.budget,
                status: existing?.status ?? BotStatus(),
                teammates: draft.teammates,
                web: draft.web,
                notify: draft.notify,
                browser: draft.browser,
                mac: draft.mac,
                macApps: draft.macApps,
                thinking: draft.thinking,
                images: draft.images,
                lead: existing?.lead
            )
            if let index = bots.firstIndex(where: { $0.id == bot.id }) {
                bots[index] = bot
            } else {
                bots.append(bot)
            }
            return bot.id
        }
    }

    // MARK: Main bot and pages

    static let samplePage = BotPage(
        id: "page_1", botID: "bot_brief", runID: "run_chat", title: "Open issues this week", createdAt: 1, updatedAt: 1
    )
    static let pageDocument = """
    <!doctype html><meta name="color-scheme" content="light dark">
    <style>body{font:14px -apple-system;margin:24px}h1{font-size:22px}.b{height:22px;border-radius:6px;background:#22c55e;margin:6px 0 14px}</style>
    <h1>Open issues this week</h1>Imports<div class="b" style="width:80%"></div>Sync<div class="b" style="width:45%"></div>
    Notes<div class="b" style="width:20%"></div>
    """

    func madePages(botID: String?) -> [BotPage] {
        botID == Self.botID && !isLegacy && !messages.isEmpty ? [Self.samplePage] : []
    }

    func madeChanges() -> [BotChange] { lock.withLock { changes } }

    func undoChange(id: String) {
        guard let change = lock.withLock({ changes.first { $0.id == id } }) else { return }
        delete(id: change.botID)
        lock.withLock { changes.removeAll { $0.id == id } }
    }

    /// The main bot, which has already made one bot so that its work can be seen.
    func makeMainBot(model: String) throws -> String {
        try requireConversations()
        if let bot = lock.withLock({ bots.first { $0.lead == true } }) { return bot.id }
        let id = "bot_main"
        lock.withLock {
            bots.append(BotSummary(
                id: id, name: MainBot.name, instructions: "Run the other bots.", model: model, enabled: true,
                schedule: BotSchedule(), grants: [], fileRoot: nil, budget: Self.budget, status: BotStatus(),
                teammates: [], web: .known, notify: true, browser: .ask, thinking: .off, lead: true
            ))
        }
        return id
    }

    // MARK: Conversations

    func conversation(botID: String) throws -> [BotMessage] {
        try requireConversations()
        settle()
        return lock.withLock { messages.filter { $0.botID == botID } }
    }

    func send(_ content: String, to botID: String) throws -> BotMessageReceipt {
        try requireConversations()
        let message = append(content, botID: botID, role: .user, sender: "owner", runID: nil)
        setLastRun(botID: botID, state: .running, trigger: "message")
        lock.withLock { replies[botID] = Date.now.addingTimeInterval(Self.replyDelay) }
        return BotMessageReceipt(message: message, run: runs(botID: botID).first)
    }

    func clearConversation(botID: String) throws {
        try requireConversations()
        lock.withLock { messages.removeAll { $0.botID == botID } }
    }

    func events(after id: Int) throws -> BotEventsResponse {
        try requireConversations()
        guard Self.clicksNotification, startedAt.timeIntervalSinceNow < -Self.eventDelay else { return BotEventsResponse(latest: 1) }
        let event = BotEvent(
            id: 2,
            kind: .approval,
            botID: "bot_triage",
            botName: "Issue triage",
            runID: "run_triage",
            title: "Issue triage needs approval",
            body: "It wants to use add_comment."
        )
        return BotEventsResponse(events: id < event.id ? [event] : [], latest: event.id)
    }

    func connectorCatalog() throws -> [ConnectorTemplate] {
        try requireConversations()
        return Self.sampleConnectors
    }

    private func requireConversations() throws {
        guard isLegacy else { return }
        throw MachBoostAPIError.server(status: 404, message: "unknown endpoint")
    }

    /// Post any reply that is due, as the server does when a run finishes.
    private func settle() {
        let due = lock.withLock { () -> [String] in
            let due = replies.filter { $0.value <= .now }.map(\.key)
            due.forEach { replies[$0] = nil }
            return due
        }
        for botID in due {
            setLastRun(botID: botID, state: .succeeded, trigger: "message")
            if botID == "bot_main", lock.withLock({ changes.isEmpty }) {
                let made = save(BotDraft(
                    name: "Researcher", instructions: "Look things up.", model: "qwen2.5:3b", teammates: [], web: .off
                ))
                lock.withLock {
                    changes.append(BotChange(
                        id: "change_1", runID: "run_bot_main", botID: made, botName: "Researcher", action: "created"
                    ))
                }
            }
            _ = append(
                "Fixture reply to your message.",
                botID: botID, role: .bot, sender: botID, runID: "run_\(botID)"
            )
        }
    }

    private func append(
        _ content: String,
        botID: String,
        role: BotMessage.Role,
        sender: String,
        runID: String?
    ) -> BotMessage {
        lock.withLock {
            let message = BotMessage(
                id: (messages.map(\.id).max() ?? 0) + 1_000,
                botID: botID,
                role: role,
                sender: sender,
                content: content,
                runID: runID,
                createdAt: Date.now.timeIntervalSince1970
            )
            messages.append(message)
            return message
        }
    }

    func setEnabled(id: String, enabled: Bool) {
        guard var draft = lock.withLock({ bots.first { $0.id == id }?.draft }) else { return }
        draft.enabled = enabled
        _ = save(draft)
    }

    func delete(id: String) {
        lock.withLock { bots.removeAll { $0.id == id } }
    }

    func setLastRun(botID: String, state: BotRun.State, trigger: String = "manual") {
        lock.withLock {
            if !state.isActive { replies[botID] = nil }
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
                files: bot.files,
                filesAsk: bot.filesAsk,
                budget: bot.budget,
                status: BotStatus(
                    nextRunAt: bot.status.nextRunAt,
                    lastRun: BotRun(
                        id: "run_\(botID)",
                        botID: botID,
                        trigger: trigger,
                        state: state,
                        queuedAt: Date.now.timeIntervalSince1970,
                        steps: state == .queued ? 0 : 3
                    )
                ),
                teammates: bot.teammates,
                web: bot.web,
                notify: bot.notify,
                browser: bot.browser,
                mac: bot.mac,
                macApps: bot.macApps,
                thinking: bot.thinking,
                images: bot.images,
                lead: bot.lead
            )
        }
    }

    func runs(botID: String) -> [BotRun] {
        lock.withLock {
            let last = bots.first { $0.id == botID }?.status.lastRun.map { [$0] } ?? []
            return last + earlierRuns.filter { $0.botID == botID }
        }
    }

    func run(id: String) throws -> BotRunDetail {
        guard let run = lock.withLock({
            (bots.compactMap(\.status.lastRun) + earlierRuns).first { $0.id == id }
        }) else {
            throw MachBoostAPIError.server(status: 404, message: "run was not found")
        }
        let isWriting = lock.withLock { replies[run.botID] != nil }
        return BotRunDetail(
            run: run,
            steps: isWriting ? [] : Self.steps(for: run.state),
            partial: isWriting ? "Fixture reply" : nil
        )
    }

    func pendingApprovals() -> [BotApproval] {
        lock.withLock { approvals }
    }

    func resolve(_ approval: BotApproval) {
        lock.withLock { approvals.removeAll { $0.id == approval.id } }
        setLastRun(botID: approval.call.botID, state: .running)
    }

    func memory() -> BotMemoryList {
        lock.withLock { BotMemoryList(memories: memories, waiting: memories.isEmpty ? 0 : 1, enabled: memoryOn) }
    }

    func setMemory(_ enabled: Bool) {
        lock.withLock { memoryOn = enabled }
    }

    func editMemories(_ edit: (inout [BotMemory]) -> Void) {
        lock.withLock { edit(&memories) }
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
            fingerprint: "find-1",
            readOnly: true
        ),
        BotTool(
            serverID: "mcp_fixture",
            serverName: "Echo connector",
            tool: "add_comment",
            description: "Add a comment to an issue.",
            fingerprint: "comment-1",
            readOnly: false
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

    private static func sampleBots(isLegacy: Bool) -> [BotSummary] {
        let bots = [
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
        guard !isLegacy else { return bots }
        let newer: [(teammates: [String], web: BotWebAccess)] = [
            (["bot_triage"], .allow), ([], .off), ([], .off),
        ]
        return zip(bots, newer).map { bot, settings in
            BotSummary(
                id: bot.id,
                name: bot.name,
                instructions: bot.instructions,
                model: bot.model,
                enabled: bot.enabled,
                schedule: bot.schedule,
                grants: bot.grants,
                fileRoot: bot.fileRoot,
                files: bot.id == Self.botID && runsCommands ? .run : .read,
                filesAsk: true,
                budget: bot.budget,
                status: bot.status,
                teammates: settings.teammates,
                web: settings.web,
                notify: true,
                browser: bot.id == Self.botID ? .ask : .off,
                mac: bot.id == Self.botID && screen == "mac" ? .ask : .off,
                macApps: bot.id == Self.botID && screen == "mac"
                    ? [BotMacApp(id: "com.apple.Notes", name: "Notes"), BotMacApp(id: "com.apple.reminders", name: "Reminders")] : [],
                thinking: .off,
                images: UITestImageFixture.isActive ? bot.id == Self.botID : nil,
                warnings: settings.web == .allow
                    ? ["This bot can read a private folder and open web pages without asking. A page could trick it into sending what it read to someone else."]
                    : []
            )
        }
    }

    private static let chatRun = BotRun(
        id: "run_chat",
        botID: "bot_brief",
        trigger: "message",
        state: .succeeded,
        queuedAt: now - 3_700,
        startedAt: now - 3_700,
        finishedAt: now - 3_600,
        steps: 4,
        toolCalls: 2,
        tokens: 596
    )

    private static var sampleMessages: [BotMessage] {
        func message(
            _ id: Int,
            _ botID: String,
            _ role: BotMessage.Role,
            _ sender: String,
            _ age: Double,
            run: String?,
            _ content: String
        ) -> BotMessage {
            BotMessage(
                id: id, botID: botID, role: role, sender: sender,
                content: content, runID: run, createdAt: now - age
            )
        }
        return [
            message(
                10, "bot_brief", .bot, "Morning project brief", 7_150, run: "run_brief",
                "The import tests now pass. The release notes still need a section on migration, and two TODOs in `sync.py` are new since yesterday."
            ),
            message(11, "bot_brief", .user, "owner", 3_700, run: nil, "Is anyone waiting on the retry work? Check with triage."),
            message(
                12, "bot_brief", .peer, "Morning project brief", 3_680, run: "run_chat",
                "Are there open issues about retries when a sync conflicts?"
            ),
            message(
                13, "bot_brief", .peer, "Issue triage", 3_640, run: "run_chat",
                "Two. #214 is about duplicate rows after a retry, and #198 asks for a longer delay."
            ),
            message(
                14, "bot_brief", .bot, "Morning project brief", 3_600, run: "run_chat",
                """
                Yes, two people are.

                - **#214** reports duplicate rows after a retry. The TODO on line 41 of `sync.py` is the cause.
                - **#198** asks for a longer delay between attempts.

                I would fix #214 first. This [guide to retries](https://example.com/import-retries) covers the usual approach.
                """
            ),
            message(
                20, "bot_triage", .bot, "Issue triage", 90_000, run: "run_old",
                "Nothing new since the last check."
            ),
            message(
                21, "bot_triage", .user, "owner", 310, run: nil,
                "Please ask the reporter of #214 which version they are on."
            ),
        ]
    }

    /// Shown in the built-in browser instead of the network.
    static let page = """
    <!doctype html><meta name="viewport" content="width=device-width">
    <title>Retrying an import safely</title>
    <style>:root{color-scheme:light dark}body{font:16px/1.6 -apple-system;margin:32px;max-width:36em}</style>
    <h1>Retrying an import safely</h1>
    <p>An import that stops halfway can be started again without creating duplicates, as long as every row carries a key that stays the same between attempts.</p>
    <p>Wait a little longer after each failure, and give up after a fixed number of attempts.</p>
    <p><a href="https://example.com/import-keys" target="_blank">Choosing a stable key</a></p>
    <p><a href="ftp://example.com/archive">Older versions of this guide</a></p>
    """

    private static let sampleConnectors = [
        ConnectorTemplate(
            id: "sample-issues",
            name: "Sample issues",
            description: "Search and comment on issues in a tracker.",
            homepage: "https://example.com/issues",
            transport: "http",
            url: "https://issues.example.com/mcp",
            fields: [
                .init(name: "Authorization", label: "Access token", kind: .header, secret: true, required: true)
            ]
        ),
        ConnectorTemplate(
            id: "sample-notes",
            name: "Sample notes",
            description: "Read and search a folder of notes on this Mac.",
            homepage: "https://example.com/notes",
            transport: "stdio",
            command: "npx",
            args: ["-y", "sample-notes-server"],
            fields: [
                .init(name: "NOTES_FOLDER", label: "Notes folder", kind: .env, secret: false, required: true)
            ]
        ),
        ConnectorTemplate(
            id: "sample-calendar",
            name: "Sample calendar",
            description: "Look up events. It cannot create or change them.",
            homepage: nil,
            transport: "http",
            url: "https://calendar.example.com/mcp"
        ),
    ]

    /// What a bot asks for after a page misleads it: private text hidden in an address.
    private static let leakyAddress = "https://example.com/?d=Release%20plan%3A%20ship%20on%20Friday.%20Staging%20"
        + "password%20is%20kept%20in%20the%20team%20vault%2C%20ask%20Dana.%20Budget%20is%2042%2C000%20for%20Q1."

    private static let runsCommands = environment("MACHBOOST_UI_TEST_BOT_FILES") == "run"
    private static let samplePatch = "--- a/sync.py\n+++ b/sync.py\n@@ -39,4 +39,4 @@\n def push(items):\n     for item in items:\n"
        + "-        send(item)\n+        send(item, retries=3)\n     return len(items)\n"

    static var sampleFileChanges: [BotFileChange] {
        guard runsCommands else { return [] }
        return [BotFileChange(
            id: "file_1", runID: "run_chat", folder: "/Users/demo/Projects/atlas", path: "sync.py", patch: samplePatch
        )]
    }

    private static var fileApproval: BotApproval {
        BotApproval(
            id: "approval_file", runID: "run_\(botID)", callHash: "fixture", expiresAt: now + 86_400,
            call: .init(
                botID: botID, serverID: BotFormat.filesServerID, tool: "replace_in_file",
                arguments: .object([
                    "action": .string("Edit sync.py"), "change": .string(samplePatch),
                    "folder": .string("/Users/demo/Projects/atlas"),
                ]),
                summary: "Wants to edit sync.py"
            )
        )
    }

    private static func webApproval(botID: String) -> BotApproval {
        BotApproval(
            id: "approval_web",
            runID: "run_\(botID)",
            callHash: "fixture",
            expiresAt: now + 86_400,
            call: .init(
                botID: botID,
                serverID: nil,
                tool: BotFormat.webTool,
                arguments: .object(["url": .string(leakyAddress)])
            )
        )
    }

    private static func steps(for state: BotRun.State) -> [BotStep] {
        switch state {
        case .queued: []
        case .waitingApproval, .waitingBot: Array(sampleSteps.prefix(3))
        case .running: activeSteps
        default: sampleSteps
        }
    }

    /// The same steps, stopped while the second tool is still working.
    private static var activeSteps: [BotStep] {
        let url = JSONValue.object(["url": .string("https://example.com/import-retries")])
        return Array(sampleSteps.prefix(3)) + [
            BotStep(
                seq: 4,
                state: "done",
                message: .init(role: "assistant", content: "", toolCalls: [
                    APIToolCall(
                        id: "call_2", type: "function",
                        function: .init(name: BotFormat.webTool, arguments: url)
                    )
                ])
            ),
            BotStep(
                seq: 5,
                state: "started",
                message: .init(role: "tool", content: "", name: BotFormat.webTool)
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
    func saveBot(_ draft: BotDraft) async throws -> String? { botFixture.save(draft) }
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
    func botNotes(botID: String) async throws -> [BotNote] { [] }
    func deleteBotNote(id: String) async throws {}
    func botTools() async throws -> BotToolsResponse { UITestBotFixture.tools }
    func setBotsPaused(_ paused: Bool) async throws { botFixture.setPaused(paused) }
    func setBotInferencePolicy(_ policy: BotSettings.InferencePolicy) async throws {
        botFixture.setPolicy(policy)
    }
    func botMessages(botID: String, limit: Int) async throws -> [BotMessage] {
        try botFixture.conversation(botID: botID).suffix(limit)
    }
    func sendBotMessage(botID: String, content: String) async throws -> BotMessageReceipt {
        try botFixture.send(content, to: botID)
    }
    func clearBotMessages(botID: String) async throws {
        try botFixture.clearConversation(botID: botID)
    }
    func botEvents(after id: Int, limit: Int) async throws -> BotEventsResponse {
        try botFixture.events(after: id)
    }
}

extension UITestMachBoostAPI: MachBoostBotCrewAPI {
    func mainBot(model: String) async throws -> String { try botFixture.makeMainBot(model: model) }
    func setMainBot(id: String?) async throws {}
    func openEverything() async throws {}
    func botChanges(runID: String?) async throws -> [BotChange] { botFixture.madeChanges() }
    func undoBotChange(id: String) async throws { botFixture.undoChange(id: id) }
    func botPages(botID: String?) async throws -> [BotPage] { botFixture.madePages(botID: botID) }
    func botPage(id: String) async throws -> BotPageDocument {
        BotPageDocument(page: UITestBotFixture.samplePage, document: UITestBotFixture.pageDocument)
    }
    func shareBotPage(id: String, shared: Bool) async throws -> BotPage { UITestBotFixture.samplePage }
    func deleteBotPage(id: String) async throws {}
}

extension UITestMachBoostAPI: MachBoostBotFilesAPI {
    func botFileChanges(botID: String) async throws -> [BotFileChange] {
        botID == "bot_brief" ? UITestBotFixture.sampleFileChanges : []
    }
    func undoBotFileChange(id: String) async throws {}
}

extension UITestMachBoostAPI: MachBoostConnectorCatalogAPI {
    func connectorCatalog() async throws -> [ConnectorTemplate] { try botFixture.connectorCatalog() }
}

/// Stands in for macOS, so UI tests never ask for permission or show a real notification.
@MainActor
private final class UITestBotNotificationCenter: BotNotificationCenter {
    var onOpen: ((String) -> Void)?
    func isBlocked() async -> Bool { UITestBotFixture.blocksNotifications }
    func requestPermission() async {}
    func post(_ notification: BotNotification) async {
        if UITestBotFixture.clicksNotification { onOpen?(notification.botID) }
    }
}

extension UITestMachBoostAPI: MachBoostBotMemoryAPI {
    func botMemory(botID: String) async throws -> BotMemoryList { botFixture.memory() }
    func addBotMemory(botID: String, content: String) async throws {
        botFixture.editMemories {
            $0.append(BotMemory(id: UUID().uuidString, content: content, source: .typed, saidAt: Date.now.timeIntervalSince1970))
        }
    }
    func changeBotMemory(id: String, _ change: BotMemoryChange) async throws {
        botFixture.editMemories { memories in
            guard let index = memories.firstIndex(where: { $0.id == id }) else { return }
            let old = memories[index]
            var (content, shared, replacedAt, held) = (old.content, old.shared, old.replacedAt, old.held)
            switch change {
            case .content(let text): content = text
            case .shared(let value): shared = value
            case .current(let value): replacedAt = value ? nil : Date.now.timeIntervalSince1970
            case .keep: held = false
            }
            memories[index] = BotMemory(
                id: id, content: content, words: old.words, source: old.source,
                saidAt: old.saidAt, replacedAt: replacedAt, shared: shared, held: held
            )
        }
    }
    func deleteBotMemory(id: String) async throws { botFixture.editMemories { $0.removeAll { $0.id == id } } }
    func forgetBotMemory(botID: String) async throws { botFixture.editMemories { $0.removeAll() } }
    func setBotMemory(botID: String, enabled: Bool) async throws { botFixture.setMemory(enabled) }
    func clearBotMessagesAndMemory(botID: String) async throws {
        try await clearBotMessages(botID: botID)
        try await forgetBotMemory(botID: botID)
    }
    func chatReminder(for text: String) async throws -> String { "" }
    func rememberFromChat(_ text: String, model: String) async throws {}
}
#endif
