import MachBoostDaemonClient
import SwiftUI

/// The pictures one run made, and the ones being made for it.
struct BotPictures: View {
    @Environment(AppState.self) private var appState
    let bot: BotSummary
    let runID: String

    private var list: BotImageList? { appState.bots.images[bot.id] }
    private var made: [BotImage] { (list?.images ?? []).filter { $0.runID == runID }.reversed() }
    private var jobs: [BotImageJob] { (list?.making ?? []).filter { $0.runID == runID } }

    var body: some View {
        if let api = appState.api as? any MachBoostImageAPI, !made.isEmpty || !jobs.isEmpty {
            VStack(alignment: .leading, spacing: 8) {
                ForEach(made) { image in
                    PictureCard(item: image.item, source: BotPictureSource(api: api, refresh: refresh))
                }
                ForEach(jobs) { job in
                    PictureProgress(width: job.width, height: job.height, step: job.step, steps: job.steps) {
                        Task { _ = try? await appState.api.cancel(requestID: job.id) }
                    }
                }
            }
            .modifier(BotEntryInset())
        }
    }

    private func refresh() async {
        await appState.bots.refreshImages(botID: bot.id, using: appState.api)
    }
}

struct BotPictureSource: PictureSource {
    private static let refreshInterval: Duration = .milliseconds(700)
    let api: any MachBoostImageAPI
    let refresh: () async -> Void

    func data(of item: PictureItem) async throws -> Data {
        try await api.botImageData(id: item.id)
    }

    func remake(_ item: PictureItem, with change: PictureChange) async throws {
        // The new one appears in the conversation, so its progress has to as well.
        let watcher = Task {
            while !Task.isCancelled {
                await refresh()
                try? await Task.sleep(for: Self.refreshInterval)
            }
        }
        defer { watcher.cancel() }
        let order = ImageOrder(prompt: change.prompt, shape: change.shape)
        _ = try await api.remakeBotImage(id: item.id, order: order, keepsSeed: change.keepsLook)
        await refresh()
    }

    func delete(_ item: PictureItem) async throws {
        try await api.deleteBotImage(id: item.id)
        await refresh()
    }
}

extension BotImage {
    var item: PictureItem { PictureItem(id: id, prompt: prompt, width: width, height: height) }
}

extension AppState {
    /// Nil on servers that cannot make pictures at all.
    var imageModel: CatalogModel? { catalog.first(where: \.makesImages) }

    /// Whether pictures can be made on this Mac right now.
    var canMakeImages: Bool { catalog.contains { $0.makesImages && $0.cached && $0.support == "ready" } }
}
