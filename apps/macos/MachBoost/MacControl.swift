import AppKit
import MachBoostDaemonClient
import Observation

/// What the person is doing with their Mac.
@MainActor
protocol MacWatch: AnyObject {
    /// Time since they last touched the mouse, trackpad, or keyboard. What a bot does
    /// does not count.
    var secondsSinceInput: TimeInterval { get }
    var isScreenLocked: Bool { get }
    /// Whether they are in MachBoost, where nothing they do can clash with a bot.
    var isInMachBoost: Bool { get }
    /// Calls back when they press Escape in any app, until this is set to nil.
    var onEscape: (() -> Void)? { get set }
}

/// Shows people what a bot does on their Mac.
@MainActor
protocol MacStage: AnyObject {
    func appear(for control: MacControl)
    /// Moves the bot's own cursor. Throws when the surrounding task is cancelled.
    func glide(to frame: CGRect) async throws
    func press()
    func disappear()
}

/// Lets one bot at a time use Mac apps, in the open and only while its owner agrees.
///
/// To start from anywhere, such as by voice: call `invite` and send the bot a message.
/// `pause`, `resume`, and `stop` work at any time.
@MainActor
@Observable
final class MacControl {
    enum Pause: Equatable {
        /// The bot wants to begin, but nobody here asked it to.
        case notInvited
        /// The person used their Mac, or paused the bot themselves.
        case person
        case screenLocked
    }

    struct Session: Equatable {
        let botID: String
        var name: String
        var isMain: Bool
        var pause: Pause?
        /// What the bot is doing right now, as a short sentence.
        var activity: String?
        var needsApproval = false
    }

    struct Timing {
        /// How long the person has to leave the Mac alone before a bot begins.
        var quiet = 0.7
        var quietLimit = 20.0
        var watch = Duration.milliseconds(50)
        var refresh = Duration.seconds(2)
        var settleStep = Duration.milliseconds(250)
        var settleLimit = Duration.seconds(2)
        /// An invitation that no bot took up ends by itself.
        var invitation: TimeInterval = 300
        /// How long a session lasts without word from the server.
        var silence: TimeInterval = 30
        /// A new session is older than what the server said just before it.
        var grace: TimeInterval = 3
    }

    private(set) var session: Session?
    let permission: any MacPermission
    /// Ends a bot's run. Set by the app.
    @ObservationIgnored var cancelRun: (String) async -> Void = { _ in }
    /// Asks the server which bots are working and waiting.
    @ObservationIgnored var refresh: () async -> Void = {}
    /// Shows a bot's conversation, where its approval is.
    @ObservationIgnored var review: (String) -> Void = { _ in }
    @ObservationIgnored private let driver: any MacDriver
    @ObservationIgnored private let watch: any MacWatch
    @ObservationIgnored private let stage: any MacStage
    @ObservationIgnored private let timing: Timing
    @ObservationIgnored private let loop = BotActionLoop<BotMacAction, BotMacScreen>()
    @ObservationIgnored private var bots: [String: BotSummary] = [:]
    @ObservationIgnored private var invitations: [String: Date] = [:]
    @ObservationIgnored private var stopped: Set<String> = []
    @ObservationIgnored private var current: Task<BotMacScreen, Error>?
    @ObservationIgnored private var watching: Task<Void, Never>?
    @ObservationIgnored private var began = Date.distantPast
    @ObservationIgnored private var heard = Date.distantPast
    /// Whether touching the Mac pauses the bot. Not while it waits for an answer, or
    /// while the person is still letting go of the mouse after giving one.
    @ObservationIgnored private var isArmed = false

    init(
        driver: any MacDriver, permission: any MacPermission, watch: any MacWatch, stage: any MacStage,
        timing: Timing = Timing()
    ) {
        self.driver = driver
        self.permission = permission
        self.watch = watch
        self.stage = stage
        self.timing = timing
    }

    // MARK: The person's side

    /// Agrees to a bot using Mac apps for what it was just asked. Without this, it waits
    /// for a click on Start, so neither a schedule nor another program can set it off.
    func invite(_ botID: String) {
        invitations[botID] = .now
        stopped.remove(botID)
        if session?.botID == botID, session?.pause == .notInvited { resume() }
    }

    func pause() { pause(for: .person) }

    func resume() {
        guard session?.pause != nil, !watch.isScreenLocked else { return }
        isArmed = false
        session?.pause = nil
        loop.controlChanged()
    }

    /// Ends what the bot is doing, and its run.
    func stop() {
        guard let botID = session?.botID else { return }
        stopped.insert(botID)
        end()
        Task { await cancelRun(botID) }
    }

    private func pause(for reason: Pause) {
        guard session != nil, session?.pause == nil else { return }
        session?.pause = reason
        session?.activity = nil
        current?.cancel()
        loop.controlChanged()
    }

    // MARK: The server's side

    /// Follows the server's view of which bots are working and waiting.
    func update(bots summaries: [BotSummary], approvals: [BotApproval]) {
        heard = .now
        bots = Dictionary(
            summaries.filter { ($0.mac ?? .off) != .off }.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first }
        )
        stopped = stopped.filter { bots[$0]?.status.lastRun?.state.isActive == true }
        guard let botID = session?.botID else { return }
        guard let bot = bots[botID] else { return end() }
        session?.name = bot.name
        session?.isMain = bot.lead == true
        let needsApproval = approvals.contains { $0.call.botID == botID }
        if needsApproval, session?.needsApproval == false {
            // They have to use the Mac to answer, and their answer says to go on.
            isArmed = false
            if session?.pause == .person { resume() }
        }
        session?.needsApproval = needsApproval
        if bot.status.lastRun?.state.isActive != true, current == nil, Date.now.timeIntervalSince(began) > timing.grace {
            end()
        }
    }

    /// Carries out what bots ask for until the surrounding task ends.
    func serve(api: @MainActor () -> (any MachBoostBotMacAPI)?) async {
        await loop.serve(
            source: { api().map { api in .init(next: api.nextBotMacAction, report: api.reportBotMacAction) } },
            isNeeded: { !self.bots.isEmpty },
            heldBots: { self.heldBots },
            perform: { await self.perform($0) }
        )
        end()
    }

    /// Bots that have to wait: the one that is paused, and any other while one is at work.
    var heldBots: [String] {
        guard let session else { return [] }
        return bots.keys.filter { $0 != session.botID || session.pause != nil }
    }

    // MARK: Working

    /// Does one thing and describes the window afterwards.
    func perform(_ action: BotMacAction) async -> BotMacOutcome {
        // Seeing which apps there are, and opening one, work without asking macOS.
        guard permission.isGranted || [.apps, .open].contains(action.kind) else {
            return BotMacOutcome(.error, message: Self.needsPermission)
        }
        guard !stopped.contains(action.botID) else { return BotMacOutcome(.error, message: "Your owner stopped this.") }
        if action.kind == .apps { return await BotMacOutcome(.done, page: BotMacScreen(apps: driver.apps())) }
        guard let appID = action.app, !MacAppRules.isBlocked(appID) else {
            return BotMacOutcome(.error, message: "No bot may use that app.")
        }
        while current != nil { try? await Task.sleep(for: timing.watch) }
        guard begin(action.botID), await isReady() else { return BotMacOutcome(.held) }
        session?.activity = Self.sentence(action)
        if !permission.isGranted {
            defer { session?.activity = nil }
            do {
                try await driver.launch(appID)
                return BotMacOutcome(.done, message: "It is open now. \(Self.needsPermission)")
            } catch {
                return BotMacOutcome(.error, message: (error as? MacProblem)?.message ?? error.localizedDescription)
            }
        }
        let progress = Progress()
        let task = Task { try await carryOut(action, in: appID, progress) }
        current = task
        defer {
            current = nil
            session?.activity = nil
        }
        do {
            let page = try await task.value
            return BotMacOutcome(.done, message: progress.note ?? "", page: page)
        } catch is CancellationError {
            // Nothing was done yet, so the same action comes back when the person is done.
            guard progress.hasActed else {
                return stopped.contains(action.botID)
                    ? BotMacOutcome(.error, message: "Your owner stopped this.") : BotMacOutcome(.held)
            }
            return BotMacOutcome(.error, message: "Your owner stepped in while this was happening. Read the window before you go on.")
        } catch {
            let message = (error as? MacProblem)?.message ?? error.localizedDescription
            return BotMacOutcome(.error, message: message, page: try? await driver.read(appID))
        }
    }

    private static let needsPermission = "MachBoost may open apps, but macOS does not let it read or use them yet. If that is needed, "
        + "ask your owner to press Allow beside Mac apps under Tools."

    /// How far an action got before it was interrupted.
    private final class Progress {
        var hasActed = false
        var note: String?
    }

    private func begin(_ botID: String) -> Bool {
        if session == nil {
            let bot = bots[botID]
            let invited = invitations.removeValue(forKey: botID)
            let isInvited = invited.map { Date.now.timeIntervalSince($0) < timing.invitation } ?? false
            session = Session(
                botID: botID, name: bot?.name ?? "A bot", isMain: bot?.lead == true, pause: isInvited ? nil : .notInvited
            )
            began = .now
            heard = .now
            isArmed = false
            stage.appear(for: self)
            watch.onEscape = { [weak self] in self?.stop() }
            watching = Task { [weak self] in await self?.keepWatch() }
            loop.controlChanged()
        }
        return session?.botID == botID && session?.pause == nil
    }

    /// Waits for the person to let go of the mouse, so that the bot does not start under it.
    private func isReady() async -> Bool {
        let clock = ContinuousClock()
        let start = clock.now
        while !isArmed {
            guard session?.pause == nil, session != nil else { return false }
            if watch.isScreenLocked {
                pause(for: .screenLocked)
            } else if watch.secondsSinceInput >= timing.quiet {
                isArmed = true
            } else if clock.now - start > .seconds(timing.quietLimit) {
                pause(for: .person)
            } else {
                try? await Task.sleep(for: timing.watch)
            }
        }
        return session?.pause == nil && session != nil
    }

    private func keepWatch() async {
        let clock = ContinuousClock()
        var looked = clock.now
        var refreshed = clock.now
        while !Task.isCancelled, session != nil {
            try? await Task.sleep(for: timing.watch)
            let now = clock.now
            let passed = (now - looked) / .seconds(1)
            looked = now
            if watch.isScreenLocked {
                pause(for: .screenLocked)
            } else if isArmed, !watch.isInMachBoost, watch.secondsSinceInput < passed {
                pause(for: .person)
            }
            if now - refreshed > timing.refresh {
                refreshed = now
                Task { await refresh() }
            }
            if Date.now.timeIntervalSince(heard) > timing.silence { end() }
        }
    }

    private func end() {
        guard session != nil else { return }
        session = nil
        isArmed = false
        current?.cancel()
        watching?.cancel()
        watch.onEscape = nil
        stage.disappear()
        loop.controlChanged()
    }

    private func carryOut(_ action: BotMacAction, in appID: String, _ progress: Progress) async throws -> BotMacScreen {
        func target() throws -> MacTarget {
            guard let ref = action.ref, let expect = action.expect else { throw MacProblem("Nothing was chosen.") }
            return MacTarget(appID: appID, ref: ref, expect: expect)
        }
        /// The last moment at which stepping in prevents an action.
        func act() throws {
            try Task.checkCancellation()
            progress.hasActed = true
        }
        switch action.kind {
        case .apps, .read:
            return try await driver.read(appID)
        case .open:
            try act()
            try await driver.open(appID, window: action.window)
        case .press:
            let target = try target()
            try await stage.glide(to: driver.frame(of: target))
            try act()
            stage.press()
            try await driver.press(target)
        case .type:
            let target = try target()
            try await stage.glide(to: driver.frame(of: target))
            try act()
            progress.note = try await driver.type(action.text ?? "", into: target, replacing: action.replace == true)
        case .menu:
            let path = action.path ?? []
            if path.count > 1 { try await stage.glide(to: driver.frame(ofMenu: path[0], in: appID)) }
            try act()
            progress.note = try await driver.choose(path, in: appID, window: action.window)
        case .keys:
            let shortcut = MacShortcut(key: action.key ?? "", modifiers: action.modifiers ?? [])
            try act()
            try await driver.press(shortcut, in: appID, window: action.window)
        case .scroll:
            try act()
            try await driver.scroll(appID, target: action.ref == nil ? nil : target(), up: action.direction == "up")
        case .wait:
            return try await waitForChange(in: appID, atMost: .seconds(action.seconds ?? 1), progress)
        }
        return try await settle(appID)
    }

    /// Reads the window once it has stopped changing, within reason.
    private func settle(_ appID: String) async throws -> BotMacScreen {
        let clock = ContinuousClock()
        let start = clock.now
        try await Task.sleep(for: timing.settleStep)
        var page = try await driver.read(appID)
        while clock.now - start < timing.settleLimit {
            try await Task.sleep(for: timing.settleStep)
            let next = try await driver.read(appID)
            defer { page = next }
            if Self.looksSame(page, next) { return next }
        }
        return page
    }

    private func waitForChange(in appID: String, atMost limit: Duration, _ progress: Progress) async throws -> BotMacScreen {
        let clock = ContinuousClock()
        let start = clock.now
        let before = try await driver.read(appID)
        while clock.now - start < limit {
            try await Task.sleep(for: timing.settleStep)
            guard Self.looksSame(before, try await driver.read(appID)) else { return try await settle(appID) }
        }
        progress.note = "The window did not change."
        return try await driver.read(appID)
    }

    /// Compares what two readings show. The numbers in them are always new.
    private static func looksSame(_ first: BotMacScreen, _ second: BotMacScreen) -> Bool {
        func plain(_ page: BotMacScreen) -> String { page.text.replacing(#/\[\d+\] /#, with: "") }
        return first.window == second.window && plain(first) == plain(second)
    }

    /// What the bot is doing, for someone watching.
    static func sentence(_ action: BotMacAction) -> String {
        let name = action.expect.map { $0.name.isEmpty ? $0.role : "“\($0.name)”" } ?? ""
        switch action.kind {
        case .apps, .read: return "Looking at the window"
        case .open: return "Opening an app"
        case .press: return action.expect?.role == "row" ? "Selecting \(name)" : "Pressing \(name)"
        case .type: return "Typing in \(name)"
        case .menu: return "Choosing \(action.path?.last.map { "“\($0)”" } ?? "a menu")"
        case .keys: return "Pressing \(BotMacRequest.shortcut((action.modifiers ?? []) + [action.key ?? ""]))"
        case .scroll: return action.direction == "up" ? "Scrolling up" : "Scrolling down"
        case .wait: return "Waiting for the app"
        }
    }
}

/// Follows the person's real mouse and keyboard.
@MainActor
final class SystemMacWatch: MacWatch {
    private static let anyInput = CGEventType(rawValue: ~0)
    private static let escapeKey: UInt16 = 53
    private var monitor: Any?

    /// Read from the hardware, so what bots do is never mistaken for the person.
    var secondsSinceInput: TimeInterval {
        Self.anyInput.map { CGEventSource.secondsSinceLastEventType(.hidSystemState, eventType: $0) } ?? 0
    }

    /// Anything unexpected counts as locked.
    var isScreenLocked: Bool {
        guard let session = CGSessionCopyCurrentDictionary() as? [String: Any] else { return true }
        return session["CGSSessionScreenIsLocked"] as? Bool == true
            || session[kCGSessionOnConsoleKey] as? Bool != true
    }

    var isInMachBoost: Bool { NSApplication.shared.isActive }

    var onEscape: (() -> Void)? {
        didSet {
            if let monitor { NSEvent.removeMonitor(monitor) }
            monitor = nil
            guard onEscape != nil else { return }
            monitor = NSEvent.addGlobalMonitorForEvents(matching: .keyDown) { [weak self] event in
                guard event.keyCode == Self.escapeKey,
                      event.cgEvent?.getIntegerValueField(.eventSourceUserData) != AccessibilityMacDriver.eventMark
                else { return }
                MainActor.assumeIsolated { self?.onEscape?() }
            }
        }
    }
}
