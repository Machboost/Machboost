import AppKit
import MachBoostDaemonClient
import Observation
import WebKit

typealias BotBrowserAction = MachBoostDaemonClient.BotBrowserAction
typealias BotBrowserPage = MachBoostDaemonClient.BotBrowserPage
typealias BotBrowserOutcome = MachBoostDaemonClient.BotBrowserOutcome

/// A bot's request for its owner to do something in the browser, such as sign in.
struct BotBrowserTakeover: Identifiable, Equatable {
    let approval: BotApproval
    var id: String { approval.id }

    /// Nil when the approval is for anything else.
    init?(_ approval: BotApproval) {
        guard BotBrowserRequest.isBuiltIn(approval.call), approval.call.tool == BotBrowserRequest.askPerson else {
            return nil
        }
        self.approval = approval
    }

    var reason: String {
        guard case let .object(values) = approval.call.arguments, case let .string(reason) = values["reason"]
        else { return "Your help is needed on this page." }
        return BotFormat.visible(reason)
    }
}

/// Every bot's browser. They outlive the screens that show them, so a bot can keep
/// working while another conversation is open.
@MainActor
@Observable
final class BotBrowsers {
    private static let pollSeconds = 15.0
    private static let reportAttempts = 4

    private(set) var browsers: [String: BotBrowser] = [:]
    /// Older servers have no browser for bots.
    private(set) var isSupported = true
    /// Answers a take-over request. Returns whether the server accepted it.
    @ObservationIgnored var resolve: (BotApproval, Bool) async -> Bool = { _, _ in false }
    /// The port of MachBoost's own server, which pages must never reach.
    @ObservationIgnored var serverPort: Int?
    @ObservationIgnored private let makeStore: (String) -> WKWebsiteDataStore
    @ObservationIgnored private let clientID = UUID().uuidString
    @ObservationIgnored private var bots: Set<String> = []
    @ObservationIgnored private var working: Set<String> = []
    @ObservationIgnored private var finished: [String: BotBrowserOutcome] = [:]
    @ObservationIgnored private var poll: Task<BotBrowserAssignment, Error>?

    /// Without a store of its own, a browser keeps nothing after the app quits.
    init(makeStore: @escaping (String) -> WKWebsiteDataStore = { _ in .nonPersistent() }) {
        self.makeStore = makeStore
    }

    /// Keeps each bot's sign-ins apart from every other bot's.
    static func savingSignIns() -> BotBrowsers {
        BotBrowsers { WKWebsiteDataStore(forIdentifier: identifier(botID: $0)) }
    }

    /// The browser for a bot, made on first use.
    func browser(for botID: String) -> BotBrowser {
        if let browser = browsers[botID] { return browser }
        let browser = BotBrowser(dataStore: makeStore(botID), serverPort: serverPort)
        browser.controlChanged = { [weak self] in self?.poll?.cancel() }
        browser.answerTakeover = { [weak self] in await self?.resolve($0, $1) ?? false }
        browsers[botID] = browser
        return browser
    }

    /// The browser for a bot, if it has been used.
    func existing(_ botID: String) -> BotBrowser? { browsers[botID] }

    /// Signs the bot out everywhere and closes its page.
    func clearData(for botID: String) async {
        let store = browsers[botID]?.webView.configuration.websiteDataStore ?? makeStore(botID)
        browsers[botID]?.close()
        browsers[botID] = nil
        await store.removeData(ofTypes: WKWebsiteDataStore.allWebsiteDataTypes(), modifiedSince: .distantPast)
    }

    /// Removes everything a deleted bot left behind.
    func remove(_ botID: String) async {
        let isSaved = (browsers[botID]?.webView.configuration.websiteDataStore ?? makeStore(botID)).isPersistent
        await clearData(for: botID)
        // Refused while WebKit still holds the store; its contents are gone by now anyway.
        if isSaved { try? await WKWebsiteDataStore.remove(forIdentifier: Self.identifier(botID: botID)) }
    }

    /// Follows the server's view of which bots are working and waiting.
    func update(bots summaries: [BotSummary], approvals: [BotApproval]) {
        bots = Set(summaries.filter { ($0.browser ?? .off) != .off }.map(\.id))
        let requests = Dictionary(
            approvals.compactMap { approval in
                BotBrowserTakeover(approval).map { (approval.call.botID, $0) }
            },
            uniquingKeysWith: { first, _ in first }
        )
        for botID in requests.keys { _ = browser(for: botID) }
        for (botID, browser) in browsers {
            browser.show(requests[botID])
            if summaries.first(where: { $0.id == botID })?.status.lastRun?.state.isActive != true {
                browser.botFinished()
            }
        }
    }

    /// Carries out what bots ask for until the surrounding task ends.
    func serve(api: @MainActor () -> (any MachBoostBotBrowserAPI)?) async {
        while !Task.isCancelled {
            guard let api = api(), !(bots.isEmpty && working.isEmpty) else {
                try? await Task.sleep(for: .seconds(1))
                continue
            }
            let request = BotBrowserPoll(
                clientID: clientID,
                holding: working.sorted(),
                heldBots: browsers.filter { $0.value.holder == .person }.map(\.key).sorted(),
                waitSeconds: Self.pollSeconds
            )
            let poll = Task { try await api.nextBotBrowserAction(request) }
            self.poll = poll
            do {
                let assignment = try await withTaskCancellationHandler {
                    try await poll.value
                } onCancel: {
                    poll.cancel()
                }
                isSupported = true
                if let action = assignment.action { begin(action, using: api) }
                if !assignment.active { try? await Task.sleep(for: .seconds(3)) }
            } catch let error as MachBoostAPIError {
                guard case .server(status: 404, message: _, code: _) = error else {
                    try? await Task.sleep(for: .seconds(2))
                    continue
                }
                isSupported = false
                try? await Task.sleep(for: .seconds(30))
            } catch {
                // Cancelled when control changes, so that the server hears about it now.
                if !poll.isCancelled { try? await Task.sleep(for: .seconds(2)) }
            }
        }
        poll?.cancel()
    }

    private func begin(_ action: BotBrowserAction, using api: any MachBoostBotBrowserAPI) {
        guard working.insert(action.id).inserted else { return }
        let browser = browser(for: action.botID)
        Task {
            // Sent twice only if the first answer was lost, so it is never done twice.
            let outcome: BotBrowserOutcome
            if let known = finished[action.id] {
                outcome = known
            } else {
                outcome = await browser.perform(action)
            }
            // The owner stepped in first, so the same action comes back later.
            if outcome.status != .held { finished[action.id] = outcome }
            let report = BotBrowserReport(clientID: clientID, actionID: action.id, outcome: outcome)
            for attempt in 1 ... Self.reportAttempts {
                if (try? await api.reportBotBrowserAction(report)) != nil { break }
                try? await Task.sleep(for: .seconds(attempt))
            }
            working.remove(action.id)
            if finished.count > 200 { finished = finished.filter { working.contains($0.key) } }
        }
    }

    /// The same bot always gets the same store.
    static func identifier(botID: String) -> UUID {
        let hex = botID.split(separator: "_").last.map(String.init) ?? ""
        var bytes = stride(from: 0, to: hex.utf8.count, by: 2).compactMap { offset -> UInt8? in
            let start = hex.index(hex.startIndex, offsetBy: offset)
            guard let end = hex.index(start, offsetBy: 2, limitedBy: hex.endIndex) else { return nil }
            return UInt8(hex[start ..< end], radix: 16)
        }
        if bytes.count != 16 {
            // Not an ID this server makes. Mix in every byte, so that IDs stay apart.
            bytes = Array(repeating: 0, count: 16)
            var hash: UInt64 = 0xCBF2_9CE4_8422_2325
            for (index, byte) in botID.utf8.enumerated() {
                hash = (hash ^ UInt64(byte)) &* 0x100_0000_01B3
                bytes[index % 16] ^= UInt8(truncatingIfNeeded: hash >> 24)
            }
        }
        return NSUUID(uuidBytes: bytes) as UUID
    }
}

/// How a page is worked on a bot's behalf.
extension BotBrowser {
    private static let textLimit = 9_000
    private static let loadLimit = Duration.seconds(20)
    private static let settleLimit = Duration.seconds(3)
    private static let step = Duration.milliseconds(150)
    private static let changedHands = "Your owner took over the browser while this was happening."

    /// Does one thing and describes the page afterwards.
    func perform(_ action: BotBrowserAction) async -> BotBrowserOutcome {
        guard holder != .person else { return BotBrowserOutcome(.held) }
        beginBotAction(Self.sentence(action))
        defer { endBotAction() }
        do {
            let message = try await carryOut(action)
            guard hasPage else {
                return BotBrowserOutcome(.error, message: message ?? problem ?? "No page is open. Use browser_open first.")
            }
            let page = try await describePage()
            var notes = [message, takeDialogs()].compactMap { $0 }
            if holder == .person { notes.append(Self.changedHands) }
            return BotBrowserOutcome(message == nil ? .done : .error, message: notes.joined(separator: "\n"), page: page)
        } catch {
            return BotBrowserOutcome(.error, message: "The page could not be used: \(error.localizedDescription)")
        }
    }

    /// Returns what went wrong, or nil.
    private func carryOut(_ action: BotBrowserAction) async throws -> String? {
        switch action.kind {
        case .read:
            break
        case .open, .follow:
            guard let url = action.url.flatMap(URL.init(string:)) else { return "That is not a web address." }
            if action.kind == .follow, let expect = action.expect, BotBrowserAddress.site(webView.url) != expect.site {
                return "The page has changed since you last read it. Nothing was done."
            }
            return await load(url, allowsPrivateAddress: action.allowsPrivateAddress == true)
        case .back:
            guard webView.canGoBack else { return "There is no earlier page." }
            clearProblem()
            webView.goBack()
            await settle()
            return problem
        case .wait:
            try await Task.sleep(for: .seconds(action.seconds ?? 1))
        case .scroll:
            let result = try await run("scroll", ["direction": action.direction ?? "down"])
            await settle()
            if result["moved"] as? Bool != true { return "The page does not scroll any further that way." }
        case .click:
            guard let ref = action.ref, let expect = action.expect else { return "Nothing was chosen to click." }
            clearProblem()
            if action.allowsPrivateAddress == true, let url = action.url.flatMap(URL.init(string:)) { allowOnce(url) }
            let result = try await run("click", ["ref": ref, "expect": Self.object(expect)])
            if let problem = result["problem"] as? String { return problem }
            await settle()
            return problem
        case .fill:
            clearProblem()
            let fields = (action.fields ?? []).map {
                ["ref": $0.ref, "text": $0.text, "expect": Self.object($0.expect)] as [String: Any]
            }
            guard !fields.isEmpty else { return "No fields were given." }
            let result = try await run("fill", ["fields": fields, "submit": action.submit == true])
            await settle()
            return result["problem"] as? String ?? problem
        }
        return nil
    }

    private func load(_ url: URL, allowsPrivateAddress: Bool) async -> String? {
        guard BotBrowserAddress.isAllowed(url) else { return "Only http and https pages open here." }
        clearProblem()
        if allowsPrivateAddress { allowOnce(url) }
        navigate(to: url)
        await settle()
        return problem
    }

    /// Waits until the page has loaded and stopped changing, within reason.
    private func settle() async {
        let clock = ContinuousClock()
        let start = clock.now
        try? await Task.sleep(for: Self.step * 2)
        var loaded: ContinuousClock.Instant?
        var changes = -1
        while clock.now - start < Self.loadLimit {
            let isWaiting = isNavigating || webView.url == nil && webView.isLoading
            if !isWaiting, let status = try? await run("status", [:]), status["ready"] as? Bool == true {
                let since = loaded ?? clock.now
                loaded = since
                let current = status["changes"] as? Int ?? 0
                if current == changes, !webView.isLoading || clock.now - since > Self.settleLimit / 2 { return }
                if clock.now - since > Self.settleLimit { return }
                changes = current
            } else if !isWaiting, !webView.isLoading {
                return
            }
            try? await Task.sleep(for: Self.step)
        }
    }

    private func describePage() async throws -> BotBrowserPage {
        let result = try await run("snapshot", ["limit": Self.textLimit, "next": nextReference])
        nextReference = result["next"] as? Int ?? nextReference
        let data = try JSONSerialization.data(withJSONObject: result["elements"] ?? [:])
        return BotBrowserPage(
            address: webView.url?.absoluteString ?? "",
            title: BotSharedPage.visible(result["title"] as? String ?? ""),
            text: BotSharedPage.visible(result["text"] as? String ?? ""),
            elements: try JSONDecoder().decode([String: BotBrowserElement].self, from: data)
        )
    }

    private func run(_ command: String, _ input: [String: Any]) async throws -> [String: Any] {
        let value = try await webView.callAsyncJavaScript(
            BotBrowserScript.source,
            arguments: ["command": command, "input": input],
            contentWorld: BotBrowserScript.world
        )
        return value as? [String: Any] ?? [:]
    }

    private static func object(_ expect: BotBrowserAction.Expectation) -> [String: Any] {
        ["site": expect.site, "role": expect.role, "name": expect.name, "sends_to": expect.sendsTo]
    }

    /// What the bot is doing, for someone watching.
    static func sentence(_ action: BotBrowserAction) -> String {
        let site = action.url.flatMap(URL.init(string:))?.host() ?? "a page"
        switch action.kind {
        case .open: return "Opening \(site)"
        case .follow: return "Following “\(action.expect?.name ?? site)”"
        case .read: return "Reading the page"
        case .click: return "Clicking “\(action.expect?.name ?? "")”"
        case .scroll: return action.direction == "up" ? "Scrolling up" : "Scrolling down"
        case .back: return "Going back"
        case .wait: return "Waiting for the page"
        case .fill:
            let names = (action.fields ?? []).map(\.expect.name)
            let first = names.first.map { "“\($0)”" } ?? "a form"
            return names.count > 1 ? "Filling in \(first) and \(names.count - 1) more" : "Filling in \(first)"
        }
    }
}

/// What a bot wants to do in the browser, in words for its owner.
///
/// Everything an approval covers is in `details`, in full and with invisible
/// characters spelled out.
struct BotBrowserRequest: Equatable {
    struct Detail: Equatable, Identifiable {
        let id: Int
        let label: String
        let text: String
    }

    static let serverID = "browser"
    static let askPerson = "browser_ask_person"

    /// Such as "press a button on shop.example", to follow "Shopper wants to".
    let action: String
    let site: String
    let details: [Detail]
    let warning: String?

    static func isBuiltIn(_ call: BotApproval.Call) -> Bool { call.serverID == serverID }

    /// Nil when the call is for anything else, or holds something this cannot show.
    init?(_ call: BotApproval.Call) {
        guard Self.isBuiltIn(call), case var .object(values) = call.arguments else { return nil }
        func take(_ key: String) -> String? {
            guard case let .string(text) = values.removeValue(forKey: key) else { return nil }
            return BotFormat.visible(text)
        }
        var rows: [(String, String)] = []
        var warnings: [String] = []
        let address = take("address")
        site = take("site") ?? address.flatMap { URL(string: $0).flatMap(BotBrowserAddress.site) } ?? ""
        switch call.tool {
        case Self.askPerson:
            guard let reason = take("reason") else { return nil }
            action = "hand you the browser"
            rows.append(("It says", reason))
        case "browser_open":
            guard let address else { return nil }
            action = "open a page"
            rows.append(("Address", address))
            if let risk = BotRisk.address(address) { warnings.append(risk) }
        case "browser_click":
            guard let element = take("element") else { return nil }
            action = "click on \(site)"
            rows.append(("Click", element))
            if let opens = take("opens") { rows.append(("Opens", opens)) }
            rows.append(("Page", address ?? ""))
        case "browser_fill":
            guard case let .array(fields) = values.removeValue(forKey: "fields"),
                  case let .boolean(isSubmitted) = values.removeValue(forKey: "submit")
            else { return nil }
            action = isSubmitted ? "fill in and send a form on \(site)" : "type on \(site)"
            for field in fields {
                guard case let .object(row) = field, row.count == 2,
                      case let .string(name) = row["field"], case let .string(text) = row["text"]
                else { return nil }
                rows.append((BotFormat.visible(name), BotFormat.visible(text)))
            }
            rows.append(("Page", address ?? ""))
        default:
            return nil
        }
        if let other = take("sends_to") {
            rows.append(("Sends to", other))
            warnings.append("This goes to \(other), not to the site you see.")
        }
        // Anything left over would be approved without being shown.
        guard values.isEmpty else { return nil }
        details = rows.enumerated().map { Detail(id: $0.offset, label: $0.element.0, text: $0.element.1) }
        warning = warnings.isEmpty ? nil : warnings.joined(separator: " ")
    }
}

extension BotRisk {
    /// Why browsing is risky for this bot, or nil.
    static func browser(_ draft: BotDraft, teammates: [BotSummary] = []) -> String? {
        guard let browser = draft.browser, browser != .off else { return nil }
        let base = browser == .act
            ? "It can press buttons and send forms on sites you sign in to, without asking. A misleading page can "
                + "get it to give away what you told it. "
            : ""
        if draft.fileRoot != nil {
            return base + "A page can contain hidden instructions that get this bot to put text from your files "
                + "in a form or web address, which sends it to a stranger."
        }
        if !draft.grants.isEmpty {
            return base + "A page can contain hidden instructions that get this bot to misuse the tools you allow."
        }
        let exposed = teammates.filter { $0.fileRoot != nil || !$0.grants.isEmpty }.map(\.name)
        if !exposed.isEmpty {
            return base + "A page can contain hidden instructions that this bot passes on. "
                + "\(exposed.formatted(.list(type: .and))) can use files or tools."
        }
        return browser == .act ? base + "A page can contain hidden instructions that mislead it." : nil
    }
}
