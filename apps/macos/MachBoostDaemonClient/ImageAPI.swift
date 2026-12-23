import Foundation

/// Making pictures, and the ones bots made. Kept apart from the other protocols, because
/// older servers answer none of it.
public protocol MachBoostImageAPI: Sendable {
    /// Makes one picture. The last event carries it.
    func makeImage(_ order: ImageOrder) -> AsyncThrowingStream<ImageEvent, Error>
    /// Pictures of one bot, or of all of them, newest first, and those being made.
    func botImages(botID: String?) async throws -> BotImageList
    func botImageData(id: String) async throws -> Data
    /// Makes a bot's picture again with what its owner changed.
    func remakeBotImage(id: String, order: ImageOrder, keepsSeed: Bool) async throws -> BotImage
    func deleteBotImage(id: String) async throws
}

public enum ImageShape: String, CaseIterable, Codable, Sendable {
    case square, wide, tall
}

public struct ImageOrder: Encodable, Equatable, Sendable {
    public let requestID: String
    public let prompt: String
    public let shape: ImageShape
    /// The same seed and description make the same picture. Nil picks a new one.
    public let seed: Int?

    public init(requestID: String = "image-\(UUID().uuidString.lowercased())", prompt: String, shape: ImageShape = .square, seed: Int? = nil) {
        self.requestID = requestID
        self.prompt = prompt
        self.shape = shape
        self.seed = seed
    }

    enum CodingKeys: String, CodingKey {
        case prompt, seed, stream
        case requestID = "request_id"
        case shape = "size"
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(requestID, forKey: .requestID)
        try container.encode(prompt, forKey: .prompt)
        try container.encode(shape, forKey: .shape)
        try container.encodeIfPresent(seed, forKey: .seed)
        try container.encode(true, forKey: .stream)
    }
}

/// One line of the answer: progress, the finished picture, or a problem.
public struct ImageEvent: Decodable, Equatable, Sendable {
    public struct Problem: Decodable, Equatable, Sendable {
        public let message: String
        public let code: String?
    }

    public let step: Int?
    public let steps: Int?
    /// The PNG file, once it is finished.
    public let data: Data?
    public let seed: Int?
    public let error: Problem?

    public init(step: Int? = nil, steps: Int? = nil, data: Data? = nil, seed: Int? = nil, error: Problem? = nil) {
        self.step = step
        self.steps = steps
        self.data = data
        self.seed = seed
        self.error = error
    }

    enum CodingKeys: String, CodingKey {
        case step, steps, seed, error
        case data = "b64_json"
    }
}

public struct BotImage: Decodable, Equatable, Identifiable, Sendable {
    public let id: String
    public let botID: String
    /// The run that made it, or whose picture it was made from.
    public let runID: String?
    public let prompt: String
    public let width: Int
    public let height: Int
    public let seed: Int
    public let createdAt: Double

    public init(
        id: String, botID: String, runID: String? = nil, prompt: String,
        width: Int = 1024, height: Int = 1024, seed: Int = 0, createdAt: Double = 0
    ) {
        self.id = id
        self.botID = botID
        self.runID = runID
        self.prompt = prompt
        self.width = width
        self.height = height
        self.seed = seed
        self.createdAt = createdAt
    }

    enum CodingKeys: String, CodingKey {
        case id, prompt, width, height, seed
        case botID = "bot_id"
        case runID = "run_id"
        case createdAt = "created_at"
    }
}

/// A picture that is being made.
public struct BotImageJob: Decodable, Equatable, Identifiable, Sendable {
    public let id: String
    public let runID: String?
    public let width: Int
    public let height: Int
    public let step: Int
    public let steps: Int

    public init(id: String, runID: String?, width: Int = 1024, height: Int = 1024, step: Int = 0, steps: Int = 0) {
        self.id = id
        self.runID = runID
        self.width = width
        self.height = height
        self.step = step
        self.steps = steps
    }

    enum CodingKeys: String, CodingKey {
        case id, width, height, step, steps
        case runID = "run_id"
    }
}

public struct BotImageList: Decodable, Equatable, Sendable {
    public let images: [BotImage]
    public let making: [BotImageJob]

    public init(images: [BotImage] = [], making: [BotImageJob] = []) {
        self.images = images
        self.making = making
    }
}

extension MachBoostAPI: MachBoostImageAPI {
    public func makeImage(_ order: ImageOrder) -> AsyncThrowingStream<ImageEvent, Error> {
        stream(
            path: "/v1/images/generations",
            body: order,
            event: ImageEvent.self,
            isTerminal: { $0.data != nil || $0.error != nil }
        )
    }

    public func botImages(botID: String?) async throws -> BotImageList {
        try await get("/api/bots/images" + (botID.map { "?bot_id=\(Self.escaped($0))" } ?? ""))
    }

    public func botImageData(id: String) async throws -> Data {
        struct Response: Decodable { let png: Data }
        let response: Response = try await get("/api/bots/images/\(Self.escaped(id))")
        return response.png
    }

    public func remakeBotImage(id: String, order: ImageOrder, keepsSeed: Bool) async throws -> BotImage {
        struct Response: Decodable { let image: BotImage }
        let response: Response = try await post(
            "/api/bots/images/again",
            jsonObject: [
                "image_id": id, "request_id": order.requestID, "prompt": order.prompt,
                "size": order.shape.rawValue, "keep_seed": keepsSeed,
            ]
        )
        return response.image
    }

    public func deleteBotImage(id: String) async throws {
        struct Accepted: Decodable { let removed: Bool }
        let _: Accepted = try await post("/api/bots/images/delete", jsonObject: ["image_id": id])
    }
}
