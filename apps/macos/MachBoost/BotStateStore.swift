import Foundation

/// What the app remembers about bots between launches.
@MainActor
protocol BotStateStore: AnyObject {
    /// The newest reply the person has seen, by bot.
    var readMessages: [String: Int] { get set }
    /// The newest event already handled. Nil until the first check.
    var lastEvent: Int? { get set }
    /// Nil until the person makes a choice.
    var notificationsOn: Bool? { get set }
}

@MainActor
final class UserDefaultsBotStateStore: BotStateStore {
    private enum Key {
        static let readMessages = "machboost.bots.read-messages.v1"
        static let lastEvent = "machboost.bots.last-event.v1"
        static let notificationsOn = "machboost.bots.notifications.v1"
    }

    private let defaults: UserDefaults

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
    }

    var readMessages: [String: Int] {
        get { defaults.dictionary(forKey: Key.readMessages) as? [String: Int] ?? [:] }
        set { defaults.set(newValue, forKey: Key.readMessages) }
    }

    var lastEvent: Int? {
        get { defaults.object(forKey: Key.lastEvent) as? Int }
        set { defaults.set(newValue, forKey: Key.lastEvent) }
    }

    var notificationsOn: Bool? {
        get { defaults.object(forKey: Key.notificationsOn) as? Bool }
        set { defaults.set(newValue, forKey: Key.notificationsOn) }
    }
}

/// Forgets everything on exit, so tests never touch real preferences.
@MainActor
final class InMemoryBotStateStore: BotStateStore {
    var readMessages: [String: Int] = [:]
    var lastEvent: Int?
    var notificationsOn: Bool?
}
