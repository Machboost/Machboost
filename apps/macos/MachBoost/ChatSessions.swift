import Foundation
import Observation

/// What is happening in each chat while others are on screen.
@MainActor
@Observable
final class ChatSessions {
    /// Chats that are writing a reply.
    private(set) var working: Set<UUID> = []
    /// Chats that finished a reply nobody has seen yet.
    private(set) var unseen: Set<UUID> = []
    /// Chats that were asked to stop, because they are about to be deleted.
    private(set) var stopping: Set<UUID> = []
    /// The chat on screen.
    private(set) var open: UUID?
    /// Words that were typed but not sent.
    @ObservationIgnored private var drafts: [UUID: String] = [:]

    func show(_ id: UUID?) {
        open = id
        if let id { unseen.remove(id) }
    }

    func setWorking(_ isWorking: Bool, chat id: UUID) {
        if isWorking {
            working.insert(id)
            unseen.remove(id)
        } else if working.remove(id) != nil, open != id {
            unseen.insert(id)
        }
    }

    /// Whether a chat has nothing left to write, and can go. If not, it is asked to stop.
    func isReadyToDelete(_ id: UUID) -> Bool {
        guard working.contains(id) else { return true }
        stopping.insert(id)
        return false
    }

    func draft(for id: UUID) -> String { drafts[id] ?? "" }

    func keep(_ draft: String, for id: UUID) {
        drafts[id] = draft.isEmpty ? nil : draft
    }

    func forget(_ id: UUID) {
        working.remove(id)
        unseen.remove(id)
        stopping.remove(id)
        drafts[id] = nil
        if open == id { open = nil }
    }
}
