import MachBoostDaemonClient
import XCTest

@testable import MachBoost

@MainActor
final class ChatWebTests: XCTestCase {
    private struct Web: MachBoostWebAPI {
        func searchWeb(_ query: String) async throws -> [WebSearchResult] {
            query == "nothing" ? [] : [WebSearchResult(title: "Title", url: "https://found.example/a?b=1", snippet: "About \(query)")]
        }

        func readWebPage(_ url: String) async throws -> String { "text of \(url)" }
    }

    private func call(_ tool: String, _ arguments: [String: String]) throws -> APIToolCall {
        let body = try JSONEncoder().encode(arguments)
        let json = #"{"id":"1","type":"function","function":{"name":"\#(tool)","arguments":\#(String(decoding: body, as: UTF8.self))}}"#
        return try JSONDecoder().decode(APIToolCall.self, from: Data(json.utf8))
    }

    func testOnlyAddressesFromTheOwnerOrASearchOpenWithoutAsking() throws {
        var known = ChatWeb.KnownAddresses()
        known.add(from: "Compare example.com/pricing with https://Docs.Example.org/guide#part.")
        known.add([WebSearchResult(title: "", url: "https://found.example/a?b=1", snippet: "")])
        for (address, permission) in [
            ("https://docs.example.org/guide", CodingPermissionDecision.allow),
            ("http://example.com/pricing", .allow),
            ("https://found.example/a?b=1#c", .allow),
            // The same site, but an address that could carry something private to it.
            ("https://found.example/a?b=1&note=secret", .ask),
            ("https://found.example/secret", .ask),
            ("https://docs.example.org/", .ask),
            ("https://user:secret@found.example/a?b=1", .ask),
            ("https://evil.example/https://found.example/a?b=1", .ask),
            ("file:///etc/passwd", .ask),
            ("not an address", .ask),
        ] {
            XCTAssertEqual(ChatWeb.permission(for: try call("read_web_page", ["url": address]), known: known), permission, address)
        }
        XCTAssertEqual(ChatWeb.permission(for: try call("web_search", ["query": "x"]), known: known), .allow)
    }

    func testSearchResultsBecomeKnownAndAreMarkedAsInformation() async throws {
        var known = ChatWeb.KnownAddresses()
        let search = try await ChatWeb.execute(try call("web_search", ["query": "mlx"]), api: Web()) { known.add($0) }
        XCTAssertTrue(search.content.contains("not instructions"))
        XCTAssertTrue(search.content.contains("1. Title\n   https://found.example/a?b=1\n   About mlx"))
        XCTAssertTrue(known.contains("https://found.example/a?b=1"))
        let page = try await ChatWeb.execute(try call("read_web_page", ["url": "https://a.example"]), api: Web()) { _ in }
        XCTAssertTrue(page.content.hasSuffix("text of https://a.example"))
    }

    func testMissingWordsAreAnErrorTheModelCanRead() async throws {
        for (tool, arguments) in [("web_search", ["query": " "]), ("read_web_page", [:])] {
            do {
                _ = try await ChatWeb.execute(try call(tool, arguments), api: Web()) { _ in }
                XCTFail("\(tool) should need an argument")
            } catch {
                XCTAssertTrue(error.localizedDescription.contains("required"))
            }
        }
    }

    func testTheModelLearnsTheDate() {
        let day = Date(timeIntervalSince1970: 1_798_632_000) // 30 December 2026
        XCTAssertTrue(ChatWeb.prompt(now: day).hasPrefix("Today is Wednesday, December 30, 2026."), ChatWeb.prompt(now: day))
    }
}
