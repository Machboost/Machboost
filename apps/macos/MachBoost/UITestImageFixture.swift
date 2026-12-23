#if DEBUG
import AppKit
import MachBoostDaemonClient

/// Pictures for UI tests and design review. Nothing here loads a model.
enum UITestImageFixture {
    /// `1` has an image model and one picture, `making` is also working on another, and
    /// `missing` has a server that could make pictures but no model.
    private static let mode = ProcessInfo.processInfo.environment["MACHBOOST_UI_TEST_IMAGES"] ?? ""
    /// A real picture to show in place of the drawn one.
    private static let file = ProcessInfo.processInfo.environment["MACHBOOST_UI_TEST_IMAGE_FILE"]

    static let isActive = UITestBotFixture.isActive && !mode.isEmpty
    static let isMaking = mode == "making"
    static let hasModel = mode != "missing"
    static let prompt = "A cozy coffee shop at dusk with a hand-painted wooden sign, warm window light on wet cobblestones"
    static let folder = FileManager.default.temporaryDirectory.appendingPathComponent("machboost-ui-pictures-\(ProcessInfo.processInfo.processIdentifier)")

    static func image(botID: String) -> BotImage {
        BotImage(id: "img_1", botID: botID, runID: "run_chat", prompt: prompt, createdAt: 1)
    }

    @MainActor
    static func png() -> Data {
        if let file, let data = FileManager.default.contents(atPath: file) { return data }
        let image = NSImage(size: NSSize(width: 256, height: 256), flipped: false) { frame in
            NSGradient(starting: .systemIndigo, ending: .systemOrange)?.draw(in: frame, angle: 70)
            return true
        }
        return image.tiffRepresentation.flatMap(NSBitmapImageRep.init(data:))?.representation(using: .png, properties: [:]) ?? Data()
    }

    /// A message that made a picture, as a finished chat keeps it.
    @MainActor
    static func addPicture(to chat: Conversation) {
        guard isActive, let store = try? ChatPictures.store(for: chat.id) else { return }
        let group = "a1b2c3"
        _ = try? store.save(png(), prompt: prompt, width: 1024, height: 1024, seed: 7, group: group)
        let call = APIToolCall(id: "image-1", type: "function", function: .init(
            name: ChatPictures.toolName, arguments: .object(["prompt": .string(prompt)])
        ))
        var activity = CodingToolActivity(call: call, state: isMaking ? .running : .succeeded)
        activity.output = isMaking ? ChatPictures.progress(step: 3, steps: 8) : (try? JSONEncoder().encode(
            ChatPictures.Result(picture: group, note: "")
        )).map { String(decoding: $0, as: UTF8.self) }
        let message = ChatMessage(role: .assistant, content: "Here is your coffee shop.", createdAt: .now.addingTimeInterval(2), conversation: chat)
        message.timelineJSON = (try? JSONEncoder().encode([
            AssistantTimelineEntry(kind: .tools, activities: [activity]),
            AssistantTimelineEntry(kind: .content, text: "Here is your coffee shop."),
        ])).map { String(decoding: $0, as: UTF8.self) }
        chat.messages.append(ChatMessage(
            role: .user, content: "Draw a cozy coffee shop at dusk.", createdAt: .now.addingTimeInterval(1), conversation: chat
        ))
        chat.messages.append(message)
    }
}

extension UITestMachBoostAPI: MachBoostImageAPI {
    func makeImage(_ order: ImageOrder) -> AsyncThrowingStream<ImageEvent, Error> {
        AsyncThrowingStream { continuation in
            Task { @MainActor in
                for step in 0 ... 8 {
                    continuation.yield(ImageEvent(step: step, steps: 8))
                    try? await Task.sleep(for: .milliseconds(150))
                }
                continuation.yield(ImageEvent(data: UITestImageFixture.png(), seed: 7))
                continuation.finish()
            }
        }
    }

    func botImages(botID: String?) async throws -> BotImageList {
        guard UITestImageFixture.isActive, let botID, botID == UITestBotFixture.botID else { return BotImageList() }
        return BotImageList(
            images: UITestImageFixture.hasModel ? [UITestImageFixture.image(botID: botID)] : [],
            making: UITestImageFixture.isMaking ? [BotImageJob(id: "image-2", runID: "run_chat", step: 3, steps: 8)] : []
        )
    }

    func botImageData(id: String) async throws -> Data { await UITestImageFixture.png() }

    func remakeBotImage(id: String, order: ImageOrder, keepsSeed: Bool) async throws -> BotImage {
        try await Task.sleep(for: .seconds(1))
        return UITestImageFixture.image(botID: UITestBotFixture.botID)
    }

    func deleteBotImage(id: String) async throws {}
}
#endif
