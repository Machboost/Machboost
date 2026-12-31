import Foundation

public struct WebSearchResult: Decodable, Equatable, Sendable {
    public let title: String
    public let url: String
    public let snippet: String

    public init(title: String, url: String, snippet: String) {
        self.title = title
        self.url = url
        self.snippet = snippet
    }
}

/// Kept apart from the main client so that clients that stay offline need not implement it.
public protocol MachBoostWebAPI: Sendable {
    func searchWeb(_ query: String) async throws -> [WebSearchResult]
    /// The text of a public page.
    func readWebPage(_ url: String) async throws -> String
}

extension MachBoostAPI: MachBoostWebAPI {
    public func searchWeb(_ query: String) async throws -> [WebSearchResult] {
        struct Answer: Decodable { let results: [WebSearchResult] }
        let answer: Answer = try await post("/api/web/search", jsonObject: ["query": query])
        return answer.results
    }

    public func readWebPage(_ url: String) async throws -> String {
        struct Answer: Decodable { let text: String }
        let answer: Answer = try await post("/api/web/read", jsonObject: ["url": url])
        return answer.text
    }
}
