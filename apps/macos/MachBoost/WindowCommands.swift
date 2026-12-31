import SwiftUI

/// What the menu bar can do in the window in front.
struct WindowActions {
    /// Whether "New" starts a bot, because the bots are on screen.
    let startsBot: Bool
    let start: () -> Void
    let search: () -> Void
    /// Nil when there is nowhere to go.
    let back: (() -> Void)?
    let forward: (() -> Void)?
    let show: (SidebarMode) -> Void
}

private struct WindowActionsKey: FocusedValueKey {
    typealias Value = WindowActions
}

extension FocusedValues {
    var windowActions: WindowActions? {
        get { self[WindowActionsKey.self] }
        set { self[WindowActionsKey.self] = newValue }
    }
}

struct WindowCommands: Commands {
    @FocusedValue(\.windowActions) private var actions

    var body: some Commands {
        CommandGroup(replacing: .newItem) {
            Button(actions?.startsBot == true ? "New Bot" : "New Chat") { actions?.start() }
                .keyboardShortcut("n")
                .disabled(actions == nil)
        }
        CommandMenu("Go") {
            Button("Search Everything…") { actions?.search() }
                .keyboardShortcut("k")
                .disabled(actions == nil)
            Divider()
            Button("Back") { actions?.back?() }
                .keyboardShortcut("[")
                .disabled(actions?.back == nil)
            Button("Forward") { actions?.forward?() }
                .keyboardShortcut("]")
                .disabled(actions?.forward == nil)
            Divider()
            Button("Bots") { actions?.show(.bots) }
                .keyboardShortcut("1")
                .disabled(actions == nil)
            Button("Chats") { actions?.show(.chats) }
                .keyboardShortcut("2")
                .disabled(actions == nil)
        }
    }
}
