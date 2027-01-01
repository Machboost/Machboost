import Foundation
import MachBoostDaemonClient

/// A model of an online provider, and how a bot's settings name it.
struct OnlineModel: Identifiable, Equatable {
    /// `bot_online.py` reads the same form.
    private static let prefix = "online:"

    let providerID: String
    var providerName = ""
    let model: String
    var hasSecret = true

    var id: String { "\(Self.prefix)\(providerID):\(model)" }

    func matches(_ search: String) -> Bool {
        let query = search.trimmingCharacters(in: .whitespacesAndNewlines)
        return query.isEmpty || model.localizedCaseInsensitiveContains(query)
            || providerName.localizedCaseInsensitiveContains(query)
    }
}

extension OnlineModel {
    /// Nil for the name of a local model.
    init?(_ name: String) {
        guard name.hasPrefix(Self.prefix) else { return nil }
        let parts = name.dropFirst(Self.prefix.count).split(separator: ":", maxSplits: 1)
        guard parts.count == 2 else { return nil }
        self.init(providerID: String(parts[0]), model: String(parts[1]))
    }
}

extension CatalogModel {
    func matches(_ search: String) -> Bool {
        let query = search.trimmingCharacters(in: .whitespacesAndNewlines)
        return query.isEmpty || [displayName, name, repository ?? ""].contains { $0.localizedCaseInsensitiveContains(query) }
    }
}

extension AppState {
    var onlineModels: [OnlineModel] {
        providers.filter(\.enabled).flatMap { provider in
            provider.models.filter { $0 != "*" }.map {
                OnlineModel(providerID: provider.id, providerName: provider.name, model: $0, hasSecret: provider.hasSecret)
            }
        }
    }
}
