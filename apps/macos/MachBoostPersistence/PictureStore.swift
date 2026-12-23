import Foundation

/// A picture made in a chat, with what is needed to make it again.
public struct ChatPicture: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let prompt: String
    public let width: Int
    public let height: Int
    public let seed: Int

    public init(id: String, prompt: String, width: Int, height: Int, seed: Int) {
        self.id = id
        self.prompt = prompt
        self.width = width
        self.height = height
        self.seed = seed
    }
}

/// Keeps the pictures of a chat in files, which are deleted with it.
///
/// Every picture made again from another one shares its group, so both show in one place.
public struct PictureStore: Sendable {
    public static let maximumPerChat = 200
    private static let folderName = "Pictures"

    private let root: URL

    public init(conversationID: UUID, base: URL? = nil) throws {
        let base = try base ?? FileManager.default.url(
            for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true
        ).appendingPathComponent("MachBoost", isDirectory: true)
        root = base.appendingPathComponent(Self.folderName, isDirectory: true)
            .appendingPathComponent(conversationID.uuidString, isDirectory: true)
    }

    public func isFull() -> Bool {
        let files = (try? FileManager.default.contentsOfDirectory(atPath: root.path)) ?? []
        return files.count { $0.hasSuffix(".png") } >= Self.maximumPerChat
    }

    @discardableResult
    public func save(_ data: Data, prompt: String, width: Int, height: Int, seed: Int, group: String) throws -> ChatPicture {
        guard Self.isGroup(group), !isFull() else { throw CocoaError(.fileWriteOutOfSpace) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let number = pictures(in: group).compactMap { Int($0.id.dropFirst(group.count + 1)) }.max() ?? 0
        let picture = ChatPicture(id: "\(group)-\(number + 1)", prompt: prompt, width: width, height: height, seed: seed)
        try data.write(to: file(picture.id, "png"), options: .atomic)
        try JSONEncoder().encode(picture).write(to: file(picture.id, "json"), options: .atomic)
        return picture
    }

    public func pictures(in group: String) -> [ChatPicture] {
        guard Self.isGroup(group),
              let files = try? FileManager.default.contentsOfDirectory(atPath: root.path) else { return [] }
        return files
            .filter { $0.hasPrefix("\(group)-") && $0.hasSuffix(".json") }
            .compactMap { try? JSONDecoder().decode(ChatPicture.self, from: Data(contentsOf: root.appendingPathComponent($0))) }
            .sorted { $0.id.compare($1.id, options: .numeric) == .orderedAscending }
    }

    public func data(of id: String) throws -> Data {
        guard Self.isPicture(id) else { throw CocoaError(.fileNoSuchFile) }
        return try Data(contentsOf: file(id, "png"))
    }

    public func delete(_ id: String) {
        guard Self.isPicture(id) else { return }
        try? FileManager.default.removeItem(at: file(id, "png"))
        try? FileManager.default.removeItem(at: file(id, "json"))
    }

    public func deleteAll() {
        try? FileManager.default.removeItem(at: root)
    }

    private func file(_ id: String, _ suffix: String) -> URL {
        root.appendingPathComponent("\(id).\(suffix)", isDirectory: false)
    }

    private static func isPicture(_ id: String) -> Bool {
        let parts = id.split(separator: "-", omittingEmptySubsequences: false)
        return parts.count == 2 && isGroup(String(parts[0])) && Int(parts[1]) != nil
    }

    /// Groups come from stored conversations, so they must never lead out of the folder.
    public static func isGroup(_ group: String) -> Bool {
        !group.isEmpty && group.count <= 64 && group.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber) }
    }
}
