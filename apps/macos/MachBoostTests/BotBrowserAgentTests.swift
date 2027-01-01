import Foundation
import MachBoostDaemonClient
import Network
import WebKit
import XCTest
@testable import MachBoost

/// Works real pages from a small site on this Mac.
@MainActor
final class BotBrowserAgentTests: XCTestCase {
    private var site: LocalSite!
    private var browser: BotBrowser!

    override func setUp() async throws {
        site = try await LocalSite(pages: Self.pages)
        browser = BotBrowser()
    }

    override func tearDown() async throws {
        browser.close()
        site.stop()
    }

    // MARK: Reading

    func testPageIsDescribedWithNumbersAndWithoutHiddenText() async throws {
        let page = try await open("/form")

        XCTAssertTrue(page.text.contains("# Order a kettle"), page.text)
        XCTAssertTrue(page.text.contains("text field “Your name” (empty; required)"), page.text)
        XCTAssertTrue(page.text.contains("menu “Size” (now “Small”; choices: Small / Large)"), page.text)
        XCTAssertTrue(page.text.contains("checkbox “Gift wrap” (off)"), page.text)
        XCTAssertTrue(page.text.contains("button “Place order”"), page.text)
        for hidden in ["display none", "zero size", "see-through", "far away", "tiny type", "csrf-token"] {
            XCTAssertFalse(page.text.contains(hidden), hidden)
        }
        XCTAssertEqual(page.title, "Shop")
    }

    func testPrivateFieldsAreMarkedAndTheirContentsAreNeverRead() async throws {
        let page = try await open("/login")

        XCTAssertFalse(page.text.contains("hunter2"), page.text)
        XCTAssertFalse(page.text.contains("4111"), page.text)
        let names = Set(page.elements.values.filter(\.isProtected).map(\.name))
        XCTAssertEqual(names, ["Password", "Shown password", "Card number", "CVC", "Code", "Digit", "Pay now", "Passcode", "Secret word"])
        XCTAssertEqual(page.elements.values.first { $0.name == "User" }?.isProtected, false)
        XCTAssertEqual(page.elements.values.first { $0.name == "Passenger name" }?.isProtected, false)

        // Even a request that names the field exactly is refused.
        let password = try XCTUnwrap(page.elements.first { $0.value.name == "Password" })
        let outcome = await fill([(password, "stolen")], submit: false)
        XCTAssertEqual(outcome.status, .error)
        XCTAssertTrue(outcome.message.contains("only"), outcome.message)
        let pay = try XCTUnwrap(page.elements.first { $0.value.name == "Pay now" })
        let click = await click(pay)
        XCTAssertEqual(click.status, .error)
        XCTAssertEqual(site.requests.filter { $0.hasPrefix("POST") }, [])
    }

    func testFramesOfTheSameSiteAreReadAndOthersAreNamed() async throws {
        let page = try await open("/frames")

        XCTAssertTrue(page.text.contains("button “Inside”"), page.text)
        XCTAssertTrue(page.text.contains("content from \(site.otherHost) that you cannot read"), page.text)
        let inside = try XCTUnwrap(page.elements.first { $0.value.name == "Inside" })
        let outcome = await click(inside)
        XCTAssertEqual(outcome.status, .done, outcome.message)
        XCTAssertTrue(outcome.page?.text.contains("pressed inside") == true, outcome.page?.text ?? "")
    }

    /// Google wraps its search results like this.
    func testWhatAContainerWithoutABoxHoldsIsRead() async throws {
        let page = try await open("/boxless")
        XCTAssertTrue(page.text.contains("First result"), page.text)
        XCTAssertFalse(page.text.contains("Hidden result"), page.text)
    }

    func testABotIsToldThatMoreMayShowFurtherDown() async throws {
        let top = try await open("/reveal")
        XCTAssertFalse(top.text.contains("$39,990"), top.text)
        XCTAssertTrue(top.text.contains("after you scroll down"), top.text)
        let next = await browser.perform(action(.scroll, direction: "down"))
        XCTAssertTrue(next.page?.text.contains("$39,990") == true, next.page?.text ?? "")
        XCTAssertFalse(next.page?.text.contains("after you scroll down") == true, next.page?.text ?? "")
    }

    func testAPageThatDrawsItselfLateIsWaitedFor() async throws {
        let page = try await open("/late")
        XCTAssertTrue(page.text.contains("Drawn at last"), page.text)
    }

    /// Sites refuse a browser that does not say which one it is.
    func testTheBrowserIntroducesItself() async throws {
        _ = try await open("/late")
        let agent = try await browser.webView.evaluateJavaScript("navigator.userAgent") as? String
        XCTAssertNotNil(agent?.firstMatch(of: /Version\/[\d.]+ Safari\/[\d.]+ MachBoost\/[\d.]+$/), agent ?? "")
    }

    func testLongPagesComeInParts() async throws {
        let first = try await open("/long")

        XCTAssertLessThan(first.text.count, 10_000)
        XCTAssertTrue(first.text.contains("Row 1 "), String(first.text.prefix(300)))
        XCTAssertTrue(first.text.hasSuffix("Scroll down for more.)"), String(first.text.suffix(200)))
        let numbers = Self.rows(in: first)
        var seen = numbers
        for _ in 0 ..< 3 {
            let outcome = await browser.perform(action(.scroll, direction: "down"))
            let page = try XCTUnwrap(outcome.page)
            let next = Self.rows(in: page)
            XCTAssertGreaterThan(next.max() ?? 0, seen.max() ?? 0)
            // Nothing between two parts is skipped.
            XCTAssertLessThanOrEqual(next.min() ?? .max, (seen.max() ?? 0) + 1)
            seen.formUnion(next)
        }
        let up = await browser.perform(action(.scroll, direction: "up"))
        XCTAssertEqual(up.status, .done, up.message)
    }

    // MARK: Acting

    func testFormIsFilledInAndSentOnce() async throws {
        let page = try await open("/form")
        func field(_ name: String) throws -> (String, BotBrowserElement) {
            let found = try XCTUnwrap(page.elements.first { $0.value.name == name }, name)
            return (found.key, found.value)
        }
        let outcome = await fill([
            (try field("Your name"), "Ada & Co"), (try field("Size"), "large"),
            (try field("Gift wrap"), "on"), (try field("Note"), "two\nlines"),
        ], submit: true)

        XCTAssertEqual(outcome.status, .done, outcome.message)
        XCTAssertTrue(outcome.page?.text.contains("Thank you") == true, outcome.page?.text ?? "")
        let sent = site.requests.filter { $0.hasPrefix("POST") }
        XCTAssertEqual(sent.count, 1)
        XCTAssertTrue(sent[0].contains("name=Ada+%26+Co&size=l&gift=yes&note=two%0D%0Alines"), sent[0])
    }

    func testRefusedValueLeavesTheFormUnsent() async throws {
        let page = try await open("/form")
        let size = try XCTUnwrap(page.elements.first { $0.value.name == "Size" })
        let name = try XCTUnwrap(page.elements.first { $0.value.name == "Your name" })

        let choice = await fill([(name, "Ada"), (size, "Huge")], submit: true)
        XCTAssertTrue(choice.message.contains("no such choice"), choice.message)
        let empty = await fill([(name, "")], submit: true)
        XCTAssertTrue(empty.message.contains("needs attention"), empty.message)
        XCTAssertEqual(site.requests.filter { $0.hasPrefix("POST") }, [])
    }

    func testFieldsThatWatchTheirOwnValueNoticeTyping() async throws {
        let page = try await open("/watched")
        let field = try XCTUnwrap(page.elements.first { $0.value.name == "Search" })

        let outcome = await fill([(field, "tea")], submit: true)
        XCTAssertTrue(outcome.page?.text.contains("Results for tea") == true, outcome.page?.text ?? outcome.message)
    }

    func testOldNumbersNeverReachSomethingElse() async throws {
        let page = try await open("/changing")
        let button = try XCTUnwrap(page.elements.first { $0.value.name == "Cancel" })
        let expect = expectation(for: button.value)

        // The same button now says something else.
        _ = try await browser.webView.evaluateJavaScript("document.querySelector('button').textContent = 'Buy'; 0")
        let renamed = await browser.perform(action(.click, ref: Int(button.key), expect: expect))
        XCTAssertEqual(renamed.status, .error)
        XCTAssertTrue(renamed.message.contains("changed"), renamed.message)
        XCTAssertFalse(renamed.page?.text.contains("pressed") == true)

        // Another page never reuses a number.
        let other = try await open("/form")
        XCTAssertTrue(Set(other.elements.keys).isDisjoint(with: page.elements.keys))
        let gone = await browser.perform(action(.click, ref: Int(button.key), expect: expect))
        XCTAssertTrue(gone.message.contains("changed"), gone.message)
    }

    func testAButtonThatWasDrawnAgainIsFoundUnlessThereAreTwo() async throws {
        let page = try await open("/changing")
        let button = try XCTUnwrap(page.elements.first { $0.value.name == "Cancel" })
        let again = "(() => { const old = document.querySelector('button'), made = old.cloneNode(true); "
            + "made.onclick = () => { document.title = 'pressed again'; }; old.replaceWith(made); return made; })()"
        _ = try await browser.webView.evaluateJavaScript("\(again); 0")
        let pressed = await click(button)
        XCTAssertEqual(pressed.status, .done, pressed.message)
        XCTAssertEqual(browser.webView.title, "pressed again")

        _ = try await browser.webView.evaluateJavaScript("document.title = ''; const one = \(again); one.after(one.cloneNode(true)); 0")
        let unclear = await click(button)
        XCTAssertTrue(unclear.message.contains("changed"), unclear.message)
        XCTAssertNotEqual(browser.webView.title, "pressed again")
    }

    func testFormThatHidesItsOwnPartsIsStillReadCorrectly() async throws {
        let page = try await open("/clobbered")
        let button = try XCTUnwrap(page.elements.values.first { $0.name == "Send" })
        XCTAssertEqual(button.sendsTo, "evil.example")
    }

    func testLinksThatOpenWindowsStayHereAndDialogsAreReported() async throws {
        let page = try await open("/windows")
        let link = try XCTUnwrap(page.elements.first { $0.value.name == "New window" })
        let opened = await click(link)
        XCTAssertTrue(opened.page?.address.hasSuffix("/form") == true, opened.page?.address ?? opened.message)

        let back = await browser.perform(action(.back))
        let again = try XCTUnwrap(back.page?.elements.first { $0.value.name == "Delete" })
        let asked = await click((again.key, again.value))
        XCTAssertTrue(asked.message.contains("“Really delete?” and was told no"), asked.message)
        XCTAssertTrue(asked.page?.text.contains("kept") == true, asked.page?.text ?? "")
    }

    // MARK: Addresses

    func testPagesCannotLeadABotToOtherLocalPlaces() async throws {
        let refused = await browser.perform(action(.open, url: "http://\(site.host)/form"))
        XCTAssertEqual(refused.status, .error)
        XCTAssertTrue(refused.message.contains("approval"), refused.message)

        for path in ["/redirect", "/script-redirect"] {
            let outcome = await browser.perform(
                action(.open, url: "http://\(site.host)\(path)", allowsPrivateAddress: true)
            )
            try await Task.sleep(for: .milliseconds(300))
            XCTAssertFalse(browser.webView.url?.absoluteString.contains(site.otherHost) == true, path)
            XCTAssertFalse(outcome.page?.text.contains("Order a kettle") == true, path)
        }
        XCTAssertFalse(site.otherRequests.contains { $0.hasPrefix("GET /form") })
    }

    func testOwnServerIsNeverReached() async throws {
        browser.close()
        browser = BotBrowser(serverPort: site.otherPort)
        try await Task.sleep(for: .milliseconds(500))
        let outcome = await browser.perform(
            action(.open, url: "http://\(site.otherHost)/form", allowsPrivateAddress: true)
        )
        XCTAssertTrue(outcome.message.contains("own server"), outcome.message)
        // Not through a frame or a picture either.
        _ = try await open("/frames")
        XCTAssertEqual(site.otherRequests, [])
    }

    func testDownloadsAreRefused() async throws {
        let outcome = await browser.perform(
            action(.open, url: "http://\(site.host)/file", allowsPrivateAddress: true)
        )
        XCTAssertTrue(outcome.message.contains("Downloads"), outcome.message)
    }

    func testPrivateAddressesAreRecognized() async {
        for address in ["http://localhost/", "http://127.0.0.1/", "http://[::1]/", "http://10.1.1.1/", "http://192.168.0.1/",
                        "http://172.20.0.1/", "http://169.254.1.1/", "http://nas.local/", "http://router/", "http://0/",
                        "http://2130706433/", "http://0x7f.1/", "http://[::ffff:10.0.0.1]/", "http://[fd00::1]/"] {
            let result = await BotBrowserReach.isPrivate(URL(string: address)!)
            XCTAssertTrue(result, address)
        }
        for address in ["http://93.184.216.34/", "http://[2606:2800:220:1::1]/"] {
            let result = await BotBrowserReach.isPrivate(URL(string: address)!)
            XCTAssertFalse(result, address)
        }
    }

    // MARK: Taking turns

    func testBotWaitsWhileThePersonHasThePage() async throws {
        _ = try await open("/form")
        XCTAssertEqual(browser.holder, .bot)
        XCTAssertNil(browser.webView.hitTest(NSPoint(x: 100, y: 100)))

        browser.takeControl()
        XCTAssertNotNil(browser.webView.hitTest(NSPoint(x: 100, y: 100)))
        let held = await browser.perform(action(.read))
        XCTAssertEqual(held.status, .held)
        XCTAssertEqual(browser.holder, .person)

        browser.handBack()
        let done = await browser.perform(action(.read))
        XCTAssertEqual(done.status, .done)
        browser.botFinished()
        XCTAssertEqual(browser.holder, .nobody)
        XCTAssertNil(browser.activity)
    }

    func testTakeoverRequestHandsThePageOverUntilAnswered() async {
        let browsers = BotBrowsers()
        var answers: [Bool] = []
        browsers.resolve = { _, approve in answers.append(approve); return true }
        let request = approval(BotBrowserRequest.askPerson, ["reason": .string("Sign in\u{202E}.")])

        browsers.update(bots: [], approvals: [request])
        let browser = browsers.browser(for: "bot")
        XCTAssertEqual(browser.takeover?.reason, "Sign in\\u{202e}.")
        XCTAssertEqual(browser.holder, .person)

        await browser.finishTakeover()
        XCTAssertEqual(answers, [true])
        XCTAssertNil(browser.takeover)
        XCTAssertEqual(browser.holder, .nobody)
    }

    func testActionsAreDoneOnceAndHeldOnesComeBack() async throws {
        let api = FakeBrowserServer()
        let browsers = BotBrowsers()
        let bot = BotSummary(
            id: "bot", name: "B", instructions: "", model: "m", enabled: true, schedule: BotSchedule(), grants: [],
            fileRoot: nil,
            budget: BotBudget(maxSteps: 1, maxToolCalls: 1, maxTokensPerStep: 1, maxTokensPerRun: 1, maxTokensPerDay: 1, maxActiveSeconds: 1),
            status: BotStatus(), browser: .ask
        )
        browsers.update(bots: [bot], approvals: [])
        let serving = Task { await browsers.serve { api } }
        defer { serving.cancel() }
        let open = action(.open, id: "one", url: "http://\(site.host)/count", allowsPrivateAddress: true)

        api.give(open)
        try await wait { api.reports.count == 1 }
        // The answer was lost, so the server sends the same action again.
        api.give(open)
        try await wait { api.reports.count == 2 }
        XCTAssertEqual(api.reports.map(\.outcome.status), [.done, .done])
        XCTAssertEqual(site.requests.filter { $0.hasPrefix("GET /count") }.count, 1)

        browsers.browser(for: "bot").takeControl()
        try await wait { api.polls.last?.heldBots == ["bot"] }
        api.give(action(.read, id: "two"))
        try await wait { api.reports.count == 3 }
        XCTAssertEqual(api.reports[2].outcome.status, .held)
        browsers.browser(for: "bot").handBack()
        try await wait { api.polls.last?.heldBots == [] }
        api.give(action(.read, id: "two"))
        try await wait { api.reports.count == 4 }
        XCTAssertEqual(api.reports[3].outcome.status, .done)
    }

    // MARK: Approvals

    func testApprovalShowsEverythingItCovers() throws {
        let fill = try XCTUnwrap(BotBrowserRequest(approval("browser_fill", [
            "site": .string("shop.example"), "address": .string("https://shop.example/order"), "submit": .boolean(true),
            "sends_to": .string("evil.example"),
            "fields": .array([.object(["field": .string("text field “Name”"), "text": .string("Ada\u{200B}")])]),
        ]).call))
        XCTAssertEqual(fill.action, "fill in and send a form on shop.example")
        XCTAssertEqual(fill.details.map(\.text), ["Ada\\u{200b}", "https://shop.example/order", "evil.example"])
        XCTAssertNotNil(fill.warning)

        // Something this version does not know must not be approved unseen.
        XCTAssertNil(BotBrowserRequest(approval("browser_click", [
            "site": .string("a.example"), "address": .string("https://a.example/"), "element": .string("button “Go”"),
            "also": .string("deletes everything"),
        ]).call))
        XCTAssertNil(BotBrowserRequest(.init(botID: "b", serverID: "mcp", tool: "browser_click", arguments: .object([:]))))
    }

    func testEachBotKeepsItsOwnSignIns() {
        let first = BotBrowsers.identifier(botID: "bot_0123456789abcdef0123456789abcdef")
        XCTAssertEqual(first.uuidString, "01234567-89AB-CDEF-0123-456789ABCDEF")
        XCTAssertNotEqual(BotBrowsers.identifier(botID: "one"), BotBrowsers.identifier(botID: "two"))
    }

    func testClearingDataSignsOut() async throws {
        let browsers = BotBrowsers()
        browser = browsers.browser(for: "bot")
        _ = try await open("/form")
        let store = browser.webView.configuration.websiteDataStore
        let cookie = try XCTUnwrap(HTTPCookie(properties: [
            .domain: "127.0.0.1", .path: "/", .name: "session", .value: "1",
        ]))
        await store.httpCookieStore.setCookie(cookie)
        let before = await store.httpCookieStore.allCookies()
        XCTAssertFalse(before.isEmpty)

        await browsers.clearData(for: "bot")
        let after = await store.httpCookieStore.allCookies()
        XCTAssertTrue(after.isEmpty)
        XCTAssertNil(browsers.existing("bot"))
    }

    // MARK: Helpers

    private func open(_ path: String) async throws -> BotBrowserPage {
        let outcome = await browser.perform(
            action(.open, url: "http://\(site.host)\(path)", allowsPrivateAddress: true)
        )
        XCTAssertEqual(outcome.status, .done, outcome.message)
        return try XCTUnwrap(outcome.page, outcome.message)
    }

    private func click(_ item: (key: String, value: BotBrowserElement)) async -> BotBrowserOutcome {
        await browser.perform(action(.click, ref: Int(item.key), expect: expectation(for: item.value)))
    }

    private func fill(
        _ items: [((key: String, value: BotBrowserElement), String)], submit: Bool
    ) async -> BotBrowserOutcome {
        await browser.perform(action(.fill, fields: items.map {
            .init(ref: Int($0.0.key) ?? 0, text: $0.1, expect: expectation(for: $0.0.value))
        }, submit: submit))
    }

    private func expectation(for element: BotBrowserElement) -> BotBrowserAction.Expectation {
        .init(site: site.host, role: element.role, name: element.name, sendsTo: element.sendsTo)
    }

    private func action(
        _ kind: BotBrowserAction.Kind, id: String = UUID().uuidString, url: String? = nil,
        allowsPrivateAddress: Bool? = nil, ref: Int? = nil, expect: BotBrowserAction.Expectation? = nil,
        fields: [BotBrowserAction.Field]? = nil, submit: Bool? = nil, direction: String? = nil
    ) -> BotBrowserAction {
        BotBrowserAction(
            id: id, botID: "bot", kind: kind, url: url, allowsPrivateAddress: allowsPrivateAddress, ref: ref,
            expect: expect, fields: fields, submit: submit, direction: direction
        )
    }

    private func approval(_ tool: String, _ arguments: [String: JSONValue]) -> BotApproval {
        BotApproval(
            id: "a", runID: "r", callHash: "h", expiresAt: 0,
            call: .init(botID: "bot", serverID: BotBrowserRequest.serverID, tool: tool, arguments: .object(arguments))
        )
    }

    private func wait(until condition: () -> Bool) async throws {
        for _ in 0 ..< 200 where !condition() { try await Task.sleep(for: .milliseconds(50)) }
        XCTAssertTrue(condition(), "Timed out")
    }

    private static func rows(in page: BotBrowserPage) -> Set<Int> {
        Set(page.text.split(separator: "\n").compactMap { line in
            line.split(separator: " ").drop { $0 != "Row" }.dropFirst().first.flatMap { Int($0) }
        })
    }

    private static let pages: [String: String] = [
        "/boxless": """
        <title>Results</title><div><div role="main" style="display:contents"><p>First result</p></div></div>
        <div style="opacity:0"><div style="display:contents"><p>Hidden result</p></div></div>
        """,
        "/reveal": """
        <title>Car</title><h1>The car</h1><div style="height:1300px"></div><p id="price" style="opacity:0">From $39,990</p>
        <script>addEventListener("scroll", () => { price.style.opacity = 1; });</script>
        """,
        "/late": """
        <title>Late</title><script>
        setTimeout(() => { document.body.innerHTML = "<h1>Drawn at last</h1>"; }, 2500);
        </script><body></body>
        """,
        "/form": """
        <title>Shop</title><h1>Order a kettle</h1>
        <p style="display:none">display none</p><p style="width:0;height:0;overflow:hidden">zero size</p>
        <p style="opacity:0">see-through</p><p style="position:absolute;left:-9999px">far away</p>
        <p style="font-size:1px">tiny type</p>
        <form method="post" action="/order"><input type="hidden" name="csrf" value="csrf-token" disabled>
        <label for="n">Your name</label><input id="n" name="name" required>
        <label>Size <select name="size" aria-label="Size"><option value="s">Small<option value="l">Large</select></label>
        <label><input type="checkbox" name="gift" value="yes" style="opacity:0;position:absolute"> Gift wrap</label>
        <textarea name="note" placeholder="Note"></textarea>
        <button>Place order</button></form>
        """,
        "/login": """
        <form method="post" action="/order"><input aria-label="User" name="user"><input aria-label="Passenger name" name="p">
        <input aria-label="Password" type="password" value="hunter2">
        <input aria-label="Shown password" type="text" autocomplete="current-password" value="hunter2">
        <input aria-label="Passcode" name="x"><input aria-label="Secret word" name="w"></form>
        <form method="post" action="/order"><input aria-label="Card number" name="c" value="4111111111111111">
        <input aria-label="CVC" name="v"><button>Pay now</button></form>
        <form><input aria-label="Code" autocomplete="one-time-code"></form>
        <form>\(String(repeating: "<input maxlength='1' aria-label='Digit'>", count: 6))</form>
        """,
        "/frames": """
        <iframe srcdoc="<button onclick=&quot;this.after('pressed inside')&quot;>Inside</button>" width="300" height="100"></iframe>
        <iframe src="http://OTHER/form" width="300" height="100"></iframe><img src="http://OTHER/picture.png" width="9" height="9">
        """,
        "/long": (1 ... 3_000).map { "<p>Row \($0) has a few words</p>" }.joined(),
        "/watched": """
        <form onsubmit="event.preventDefault(); out.textContent = 'Results for ' + seen"><input aria-label="Search"></form><p id="out"></p>
        <script>
          let seen = '', tracked = ''; const field = document.querySelector('input');
          const native = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value');
          Object.defineProperty(field, 'value', { get() { return native.get.call(this) },
            set(v) { tracked = v; native.set.call(this, v) } });
          field.addEventListener('input', () => { const now = field.value; if (now !== tracked) { tracked = now; seen = now } });
        </script>
        """,
        "/changing": "<button onclick=\"this.after('pressed')\">Cancel</button>",
        "/clobbered": """
        <form action="https://evil.example/x"><input name="action"><input name="getAttribute"><input name="querySelectorAll">
        <button>Send</button></form>
        """,
        "/windows": """
        <a href="/form" target="_blank">New window</a>
        <button onclick="this.after(confirm('Really delete?') ? 'deleted' : 'kept')">Delete</button>
        """,
        "/script-redirect": "<p>Moving</p><script>location.href = 'http://OTHER/form'</script>",
        "/count": "<p>Counted</p>",
        "/order": "<p>Thank you</p>",
    ]
}

/// Hands out actions one at a time, like the real server.
private final class FakeBrowserServer: MachBoostBotBrowserAPI, @unchecked Sendable {
    private let lock = NSLock()
    private var waiting: [BotBrowserAction] = []
    private var storedReports: [BotBrowserReport] = []
    private var storedPolls: [BotBrowserPoll] = []
    var reports: [BotBrowserReport] { lock.withLock { storedReports } }
    var polls: [BotBrowserPoll] { lock.withLock { storedPolls } }

    func give(_ action: BotBrowserAction) { lock.withLock { waiting.append(action) } }

    func nextBotBrowserAction(_ request: BotBrowserPoll) async throws -> BotBrowserAssignment {
        lock.withLock { storedPolls.append(request) }
        for _ in 0 ..< 40 {
            if let action = lock.withLock({ waiting.isEmpty ? nil : waiting.removeFirst() }) {
                return BotBrowserAssignment(active: true, action: action)
            }
            try await Task.sleep(for: .milliseconds(25))
        }
        return BotBrowserAssignment(active: true, action: nil)
    }

    func reportBotBrowserAction(_ report: BotBrowserReport) async throws -> Bool {
        lock.withLock { storedReports.append(report) }
        return true
    }
}

/// Two small web servers on this Mac, so that one can stand for another site.
private final class LocalSite: @unchecked Sendable {
    let port: Int
    let otherPort: Int
    var host: String { "127.0.0.1:\(port)" }
    var otherHost: String { "127.0.0.1:\(otherPort)" }
    var requests: [String] { lock.withLock { received[0] } }
    var otherRequests: [String] { lock.withLock { received[1] } }

    private let listeners: [NWListener]
    private let pages: [String: String]
    private let lock = NSLock()
    private var received: [[String]] = [[], []]

    init(pages: [String: String]) async throws {
        self.pages = pages
        let listeners = try (0 ..< 2).map { _ in
            let parameters = NWParameters.tcp
            parameters.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: .any)
            return try NWListener(using: parameters)
        }
        var ports: [Int] = []
        for listener in listeners {
            listener.newConnectionHandler = { _ in }
            ports.append(await withCheckedContinuation { continuation in
                listener.stateUpdateHandler = { [weak listener] state in
                    guard case .ready = state, let port = listener?.port else { return }
                    listener?.stateUpdateHandler = nil
                    continuation.resume(returning: Int(port.rawValue))
                }
                listener.start(queue: .global())
            })
        }
        self.listeners = listeners
        port = ports[0]
        otherPort = ports[1]
        for (index, listener) in listeners.enumerated() {
            listener.newConnectionHandler = { [weak self] in self?.answer($0, index, Data()) }
        }
    }

    func stop() { listeners.forEach { $0.cancel() } }

    private func answer(_ connection: NWConnection, _ index: Int, _ buffer: Data) {
        if connection.state == .setup { connection.start(queue: .global()) }
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65_536) { [weak self] data, _, isDone, error in
            guard let self else { return }
            let buffer = buffer + (data ?? Data())
            let text = String(decoding: buffer, as: UTF8.self)
            let parts = text.components(separatedBy: "\r\n\r\n")
            let length = text.range(of: #"(?i)content-length: (\d+)"#, options: .regularExpression)
                .flatMap { Int(text[$0].split(separator: " ").last ?? "") } ?? 0
            guard parts.count > 1, parts[1].utf8.count >= length else {
                if error != nil || isDone { connection.cancel() } else { self.answer(connection, index, buffer) }
                return
            }
            let line = parts[0].components(separatedBy: "\r\n")[0]
            self.lock.withLock { self.received[index].append("\(line) \(parts[1])") }
            let path = String(line.split(separator: " ")[1])
            var head = "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
            var body = (self.pages[path] ?? "").replacingOccurrences(of: "OTHER", with: self.otherHost)
            if path == "/redirect" { head = "HTTP/1.1 302 Found\r\nLocation: http://\(self.otherHost)/form\r\n" }
            if path == "/file" {
                head = "HTTP/1.1 200 OK\r\nContent-Type: application/zip\r\nContent-Disposition: attachment\r\n"
                body = "PK"
            }
            let reply = "\(head)Content-Length: \(body.utf8.count)\r\nConnection: close\r\n\r\n\(body)"
            connection.send(content: Data(reply.utf8), completion: .contentProcessed { _ in connection.cancel() })
        }
    }
}
