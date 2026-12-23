import Foundation

/// A document as text, or the parts of it that fit a question best.
public struct DocumentText: Decodable, Equatable, Sendable {
    public let kind: String
    public let unit: String
    public let sections: Int
    public let characters: Int
    /// Pages that hold only pictures and were not recognized yet.
    public let scanned: Int
    public let notes: [String]
    public let text: String
    public let complete: Bool

    public init(
        kind: String,
        unit: String,
        sections: Int,
        characters: Int,
        scanned: Int = 0,
        notes: [String] = [],
        text: String,
        complete: Bool = true
    ) {
        self.kind = kind
        self.unit = unit
        self.sections = sections
        self.characters = characters
        self.scanned = scanned
        self.notes = notes
        self.text = text
        self.complete = complete
    }
}

/// Kept apart from the main client so that clients without documents need not implement it.
public protocol MachBoostDocumentAPI: Sendable {
    func readDocument(
        path: String,
        name: String,
        question: String,
        maximumCharacters: Int
    ) async throws -> DocumentText
}

extension MachBoostAPI: MachBoostDocumentAPI {
    public func readDocument(
        path: String,
        name: String,
        question: String,
        maximumCharacters: Int
    ) async throws -> DocumentText {
        try await post(
            "/api/documents/read",
            jsonObject: [
                "path": path,
                "name": name,
                "question": question,
                "max_chars": maximumCharacters,
            ]
        )
    }
}
