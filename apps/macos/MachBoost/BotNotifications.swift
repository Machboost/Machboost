import AppKit
import MachBoostDaemonClient
import Observation
import UserNotifications

struct BotNotification: Equatable {
    let id: String
    let botID: String
    let title: String
    let subtitle: String
    let body: String
    let needsAnswer: Bool

    private static let maximumBodyLength = 240

    init(_ event: BotEvent) {
        id = "bot-event-\(event.id)"
        botID = event.botID
        title = event.title
        subtitle = event.title.localizedCaseInsensitiveContains(event.botName) ? "" : event.botName
        body = event.body.count > Self.maximumBodyLength
            ? event.body.prefix(Self.maximumBodyLength) + "…" : event.body
        needsAnswer = event.kind == .approval
    }
}

/// The system calls behind bot notifications, so that tests never make real ones.
@MainActor
protocol BotNotificationCenter: AnyObject {
    /// Called with a bot's ID when the person clicks its notification.
    var onOpen: ((String) -> Void)? { get set }
    /// Whether macOS is refusing to show notifications.
    func isBlocked() async -> Bool
    func requestPermission() async
    func post(_ notification: BotNotification) async
}

@MainActor
final class SystemBotNotificationCenter: NSObject, BotNotificationCenter {
    private nonisolated static let botIDKey = "bot_id"

    var onOpen: ((String) -> Void)?
    private let center = UNUserNotificationCenter.current()

    /// macOS only allows notifications from an app bundle, not a bare executable.
    static var isSupported: Bool {
        Bundle.main.bundleURL.pathExtension == "app" && Bundle.main.bundleIdentifier != nil
    }

    override init() {
        super.init()
        center.delegate = self
    }

    func isBlocked() async -> Bool {
        await center.notificationSettings().authorizationStatus == .denied
    }

    func requestPermission() async {
        _ = try? await center.requestAuthorization(options: [.alert, .sound])
    }

    func post(_ notification: BotNotification) async {
        let content = UNMutableNotificationContent()
        content.title = notification.title
        content.subtitle = notification.subtitle
        content.body = notification.body
        content.threadIdentifier = notification.botID
        content.userInfo = [Self.botIDKey: notification.botID]
        content.sound = notification.needsAnswer ? .default : nil
        try? await center.add(
            UNNotificationRequest(identifier: notification.id, content: content, trigger: nil)
        )
    }
}

extension SystemBotNotificationCenter: UNUserNotificationCenterDelegate {
    nonisolated func userNotificationCenter(
        _ center: UNUserNotificationCenter,
        willPresent notification: UNNotification
    ) async -> UNNotificationPresentationOptions {
        // The notifier already stayed quiet if the person is looking at this bot.
        [.banner, .list, .sound]
    }

    nonisolated func userNotificationCenter(
        _ center: UNUserNotificationCenter,
        didReceive response: UNNotificationResponse
    ) async {
        guard
            response.actionIdentifier == UNNotificationDefaultActionIdentifier,
            let botID = response.notification.request.content.userInfo[Self.botIDKey] as? String
        else { return }
        await MainActor.run { onOpen?(botID) }
    }
}

/// Used where notifications are impossible, such as unit tests.
@MainActor
final class SilentBotNotificationCenter: BotNotificationCenter {
    var onOpen: ((String) -> Void)?
    func isBlocked() async -> Bool { false }
    func requestPermission() async {}
    func post(_ notification: BotNotification) async {}
}

/// Turns server events into notifications, each at most once.
@MainActor
@Observable
final class BotNotifier {
    private static let pageSize = 100

    /// Nil until the server answers, then whether it reports bot events at all.
    private(set) var isSupported: Bool?
    /// Nil until the person makes a choice.
    private(set) var isOn: Bool?
    private(set) var isBlocked = false
    private let center: any BotNotificationCenter
    private let store: any BotStateStore

    init(center: any BotNotificationCenter, store: any BotStateStore) {
        self.center = center
        self.store = store
        isOn = store.notificationsOn
    }

    var onOpen: ((String) -> Void)? {
        get { center.onOpen }
        set { center.onOpen = newValue }
    }

    func turnOn() async {
        setOn(true)
        await center.requestPermission()
        await refreshPermission()
    }

    func turnOff() {
        setOn(false)
    }

    /// Ask the first time a bot is set to notify, and respect the answer after that.
    func turnOnIfUndecided() async {
        if isOn == nil { await turnOn() }
    }

    func refreshPermission() async {
        isBlocked = await center.isBlocked()
    }

    /// Notify about events since the last check, except for bots being watched.
    func check(
        using api: any MachBoostBotAPI,
        isWatching: (String) -> Bool
    ) async throws {
        guard let last = store.lastEvent else {
            // Nothing that happened before the first launch deserves a notification.
            store.lastEvent = try await events(api, after: 0, limit: 1)?.latest
            return
        }
        guard let response = try await events(api, after: last, limit: Self.pageSize) else { return }
        guard response.latest >= last else {
            // The server's history was reset, so its numbering started again.
            store.lastEvent = response.latest
            return
        }
        guard let newest = response.events.map(\.id).max() else { return }
        // Saved before posting: a crash may lose a notification but never repeat one.
        store.lastEvent = newest
        guard isOn == true else { return }
        for event in Self.current(response.events) where !isWatching(event.botID) {
            await center.post(BotNotification(event))
        }
    }

    /// Only the newest event for each bot still describes where it stands.
    static func current(_ events: [BotEvent]) -> [BotEvent] {
        Dictionary(grouping: events, by: \.botID)
            .compactMap { $0.value.max { $0.id < $1.id } }
            .sorted { $0.id < $1.id }
    }

    private func events(
        _ api: any MachBoostBotAPI,
        after id: Int,
        limit: Int
    ) async throws -> BotEventsResponse? {
        do {
            let response = try await api.botEvents(after: id, limit: limit)
            if isSupported != true { isSupported = true }
            return response
        } catch let error as MachBoostAPIError where error.isMissingEndpoint {
            isSupported = false
            return nil
        }
    }

    private func setOn(_ value: Bool) {
        isOn = value
        store.notificationsOn = value
    }
}
