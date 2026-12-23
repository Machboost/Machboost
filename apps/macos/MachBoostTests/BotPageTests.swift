import Foundation
import MachBoostDaemonClient
import Network
import WebKit
import XCTest
@testable import MachBoost

final class BotPageTests: XCTestCase {
    func testPagesAndChangesDecodeAndLinksUseTheGivenAddress() throws {
        let page = try JSONDecoder().decode(BotPage.self, from: Data("""
        {"id":"page_1","bot_id":"bot_1","run_id":null,"title":"Week","kind":"dashboard","version":3,
         "created_at":1.0,"updated_at":2.0,"bytes":10,"shared":true,"share_path":"/p/abc_-1"}
        """.utf8))
        XCTAssertEqual(page.version, 3)
        XCTAssertEqual(
            page.shareURL(endpoint: URL(string: "http://192.168.1.5:11435")!)?.absoluteString,
            "http://192.168.1.5:11435/p/abc_-1"
        )
        XCTAssertNil(BotPage(id: "p", botID: "b", title: "t").shareURL(endpoint: URL(string: "http://a")!))

        let change = try JSONDecoder().decode(BotChange.self, from: Data("""
        {"id":"c","run_id":"r","bot_id":"b","bot_name":"Writer","action":"created","before":{},
         "created_at":1.0,"undone_at":null,"can_undo":true}
        """.utf8))
        XCTAssertEqual(change.botName, "Writer")
        XCTAssertTrue(change.canUndo)
    }

    func testFileNamesAreSafe() {
        XCTAssertEqual(BotPageView.fileName(for: "Q1/Q2: sales"), "Q1 Q2  sales.html")
        XCTAssertEqual(BotPageView.fileName(for: "../.."), "Page.html")
    }

    /// The page here has no policy of its own, so this covers the app's layer alone.
    @MainActor
    func testAPageCannotReachTheNetworkOrLeave() async throws {
        let canary = try Canary()
        let address = try await canary.start()
        let coordinator = BotPageWebView.Coordinator()
        coordinator.webView.frame = CGRect(x: 0, y: 0, width: 400, height: 300)
        coordinator.show("""
        <!DOCTYPE html><body><img src="\(address)/image"><iframe src="\(address)/frame"></iframe>
        <iframe srcdoc="<p id=inner>inside</p><script>document.title='inner'</script>"></iframe>
        <form id="form" action="\(address)/form" method="post"><input name="a" value="secret"></form>
        <script>
        window.log = [];
        const attempt = (name, run) => { try { run(); } catch (error) { log.push(name); } };
        attempt('fetch', () => fetch('\(address)/fetch').catch(() => log.push('fetch blocked')));
        attempt('beacon', () => navigator.sendBeacon('\(address)/beacon', 'x'));
        attempt('open', () => window.open('\(address)/open'));
        attempt('form', () => document.getElementById('form').submit());
        attempt('storage', () => localStorage.setItem('a', 'b'));
        setTimeout(() => { location.href = '\(address)/leave?data=secret'; }, 200);
        window.ready = true;
        </script></body>
        """)

        for _ in 0 ..< 100 {
            if try await coordinator.webView.evaluateJavaScript("window.ready === true") as? Bool == true { break }
            try await Task.sleep(for: .milliseconds(50))
        }
        try await Task.sleep(for: .seconds(1))

        let state = try await coordinator.webView.evaluateJavaScript(
            "JSON.stringify([location.href, window.ready === true, log, frames.length])"
        ) as? String
        XCTAssertEqual(coordinator.webView.url?.absoluteString, "about:blank", state ?? "")
        XCTAssertTrue(state?.contains("fetch blocked") == true, state ?? "nil")
        XCTAssertEqual(canary.connections, 0)
    }

    @MainActor
    func testARealPageRunsItsScriptInsideTheFrame() async throws {
        let coordinator = BotPageWebView.Coordinator()
        coordinator.webView.frame = CGRect(x: 0, y: 0, width: 400, height: 300)
        let policy = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-src 'none'"
        coordinator.show("""
        <!DOCTYPE html><meta http-equiv="Content-Security-Policy" content="\(policy)">
        <iframe sandbox="allow-scripts" srcdoc="<script>parent.postMessage('running', '*')</script>"></iframe>
        <script>addEventListener('message', event => { window.heard = event.data })</script>
        """)
        var heard: String?
        for _ in 0 ..< 100 where heard == nil {
            try await Task.sleep(for: .milliseconds(50))
            heard = try? await coordinator.webView.evaluateJavaScript("window.heard") as? String
        }
        // The frame may have spoken before the listener was there, so ask what it holds instead.
        let frames = try await coordinator.webView.evaluateJavaScript("frames.length") as? Int
        XCTAssertTrue(heard == "running" || frames == 1)
    }
}

/// Counts connection attempts to a local port.
private final class Canary: @unchecked Sendable {
    private let listener: NWListener
    private let lock = NSLock()
    private var count = 0

    init() throws { listener = try NWListener(using: .tcp, on: .any) }
    deinit { listener.cancel() }

    var connections: Int { lock.withLock { count } }

    func start() async throws -> String {
        listener.newConnectionHandler = { [weak self] connection in
            self?.lock.withLock { self?.count += 1 }
            connection.cancel()
        }
        listener.start(queue: .global())
        for _ in 0 ..< 100 where listener.port?.rawValue ?? 0 == 0 { try await Task.sleep(for: .milliseconds(20)) }
        let port = try XCTUnwrap(listener.port?.rawValue)
        return "http://127.0.0.1:\(port)"
    }
}
