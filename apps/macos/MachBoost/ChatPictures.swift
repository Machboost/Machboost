import AppKit
import Foundation
import MachBoostDaemonClient
import MachBoostPersistence
import SwiftUI

/// Lets a chat make pictures with the image model on this Mac.
@MainActor
enum ChatPictures {
    static let toolName = "make_image"

    /// What a finished call leaves in the conversation. The model reads the note; the app
    /// finds the pictures by their group.
    struct Result: Codable, Equatable {
        let picture: String
        let note: String
    }

    static let definition = APIToolDefinition(
        function: .init(
            name: toolName,
            description: "Make a picture on this Mac and show it to the user: a photo, illustration, "
                + "logo, or poster. Use it only when they ask for an image or picture. Describe the "
                + "whole picture in English in one detailed paragraph: subject, setting, style, light, "
                + "and colors. Put words that must appear in it in double quotes.",
            parameters: .object([
                "type": .string("object"),
                "properties": .object([
                    "prompt": .object([
                        "type": .string("string"),
                        "description": .string("What the picture shows."),
                    ]),
                    "shape": .object([
                        "type": .string("string"),
                        "enum": .array(ImageShape.allCases.map { .string($0.rawValue) }),
                    ]),
                ]),
                "required": .array([.string("prompt")]),
            ])
        )
    )

    static func store(for conversationID: UUID) throws -> PictureStore {
#if DEBUG
        if UITestBotFixture.isActive {
            return try PictureStore(conversationID: conversationID, base: UITestImageFixture.folder)
        }
#endif
        return try PictureStore(conversationID: conversationID)
    }

    static func supports(_ call: APIToolCall) -> Bool { call.function.name == toolName }

    /// Makes the picture and keeps it with the chat. `show` gets the progress in words.
    static func execute(
        _ call: APIToolCall,
        api: any MachBoostAPIProtocol,
        store: PictureStore,
        show: (String) -> Void
    ) async throws -> CodingToolResult {
        let arguments = ExtensionTools.normalizedObject(call.function.arguments) ?? [:]
        guard case let .string(prompt) = arguments["prompt"],
              !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else { throw CodingWorkspaceError.invalidArguments("prompt is required") }
        var shape = ImageShape.square
        if case let .string(name) = arguments["shape"], let named = ImageShape(rawValue: name) { shape = named }
        let group = UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        try await make(ImageOrder(prompt: prompt, shape: shape), group: group, api: api, store: store) { step, steps in
            show(progress(step: step, steps: steps))
        }
        let result = Result(
            picture: group,
            note: "The picture is on screen now. Say in one short sentence what you made, speaking to the user as "
                + "“you”. Do not describe details or invent a link."
        )
        return CodingToolResult(
            callID: call.id, name: toolName, content: String(decoding: try JSONEncoder().encode(result), as: UTF8.self)
        )
    }

    static func make(
        _ order: ImageOrder,
        group: String,
        api: any MachBoostAPIProtocol,
        store: PictureStore,
        onStep: (Int, Int) -> Void
    ) async throws {
        guard let images = api as? any MachBoostImageAPI else {
            throw CodingWorkspaceError.invalidArguments("This server cannot make pictures.")
        }
        guard !store.isFull() else {
            throw CodingWorkspaceError.invalidArguments(
                "This chat already has \(PictureStore.maximumPerChat) pictures. Delete some, or start a new chat."
            )
        }
        var isFinished = false
        for try await event in images.makeImage(order) {
            if let problem = event.error { throw MachBoostAPIError.server(status: 400, message: problem.message, code: problem.code) }
            if let step = event.step, let steps = event.steps { onStep(step, steps) }
            guard let data = event.data else { continue }
            let size = NSImage(data: data)?.representations.first
            try store.save(
                data, prompt: order.prompt, width: size?.pixelsWide ?? 1, height: size?.pixelsHigh ?? 1,
                seed: event.seed ?? 0, group: group
            )
            isFinished = true
        }
        try Task.checkCancellation()
        if !isFinished { throw CodingWorkspaceError.invalidArguments("The picture was not finished.") }
    }

    static func result(of activity: CodingToolActivity) -> Result? {
        activity.output.flatMap { try? JSONDecoder().decode(Result.self, from: Data($0.utf8)) }
    }

    /// Progress is kept as text, because that is what a running call has.
    static func progress(step: Int, steps: Int) -> String { "\(step)/\(steps)" }

    static func progress(_ output: String?) -> (step: Int, steps: Int) {
        let parts = (output ?? "").split(separator: "/").compactMap { Int($0) }
        return parts.count == 2 ? (parts[0], parts[1]) : (0, 0)
    }
}

/// One call to make a picture, and everything that was made from it.
struct ChatPictureView: View {
    @Environment(AppState.self) private var appState
    @State private var pictures: [ChatPicture] = []
    @State private var remaking: (order: ImageOrder, step: Int, steps: Int)?
    let activity: CodingToolActivity
    let conversationID: UUID?

    private var group: String? { ChatPictures.result(of: activity)?.picture }
    private var store: PictureStore? { conversationID.flatMap { try? ChatPictures.store(for: $0) } }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let group, let store {
                ForEach(pictures) { picture in
                    PictureCard(
                        item: picture.item,
                        source: ChatPictureSource(
                            store: store, remake: { try await remake(picture, $0, group: group, store: store) }, refresh: reload
                        )
                    )
                }
                if let remaking {
                    let size = remaking.order.shape.ratioSize
                    PictureProgress(width: size.width, height: size.height, step: remaking.step, steps: remaking.steps) {
                        Task { _ = try? await appState.api.cancel(requestID: remaking.order.requestID) }
                    }
                }
            } else if activity.state == .running {
                let progress = ChatPictures.progress(activity.output)
                let size = ChatPictures.shape(of: activity.call).ratioSize
                PictureProgress(width: size.width, height: size.height, step: progress.step, steps: progress.steps)
            } else if activity.state == .failed || activity.state == .denied {
                PictureProblem(text: activity.output ?? "The picture could not be made.")
            }
        }
        .task(id: group) { reload() }
    }

    private func reload() {
        guard let group, let store else { return }
        pictures = store.pictures(in: group)
    }

    private func remake(_ picture: ChatPicture, _ change: PictureChange, group: String, store: PictureStore) async throws {
        let order = ImageOrder(prompt: change.prompt, shape: change.shape, seed: change.keepsLook ? picture.seed : nil)
        remaking = (order, 0, 0)
        defer {
            remaking = nil
            reload()
        }
        try await ChatPictures.make(order, group: group, api: appState.api, store: store) { step, steps in
            remaking = (order, step, steps)
        }
    }
}

private struct ChatPictureSource: PictureSource {
    let store: PictureStore
    let remake: (PictureChange) async throws -> Void
    let refresh: () -> Void

    func data(of item: PictureItem) async throws -> Data {
        try store.data(of: item.id)
    }

    func remake(_ item: PictureItem, with change: PictureChange) async throws {
        try await remake(change)
    }

    func delete(_ item: PictureItem) async throws {
        store.delete(item.id)
        refresh()
    }
}

extension ChatPicture {
    var item: PictureItem { PictureItem(id: id, prompt: prompt, width: width, height: height) }
}

extension ImageShape {
    /// Close enough to hold a place until the picture has its real size.
    var ratioSize: (width: Int, height: Int) {
        switch self {
        case .square: (1024, 1024)
        case .wide: (1216, 832)
        case .tall: (832, 1216)
        }
    }
}

extension ChatPictures {
    static func shape(of call: APIToolCall) -> ImageShape {
        let arguments = ExtensionTools.normalizedObject(call.function.arguments) ?? [:]
        guard case let .string(name) = arguments["shape"] else { return .square }
        return ImageShape(rawValue: name) ?? .square
    }
}
