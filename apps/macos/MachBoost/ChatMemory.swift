import MachBoostDaemonClient
import SwiftUI

/// Memory for the owner's own chats. Off until they turn it on, and only on this Mac.
enum ChatMemory {
    static let enabledKey = "machboost.chat.memory"

    private static var isOn: Bool { UserDefaults.standard.bool(forKey: enabledKey) }

    /// The reminder goes in front of the newest message, so that what came before it can
    /// still be reused. A chat works without one, so problems here never stop it.
    static func reminded(
        _ messages: [APIChatMessage], about text: String, using api: any MachBoostAPIProtocol
    ) async -> [APIChatMessage] {
        guard isOn, let memory = api as? any MachBoostBotMemoryAPI, let last = messages.last,
              let reminder = try? await memory.chatReminder(for: text), !reminder.isEmpty
        else { return messages }
        return messages.dropLast() + [
            APIChatMessage(role: last.role, content: "\(reminder)\n\n\(last.content)", images: last.images)
        ]
    }

    static func remember(_ text: String, model: String, using api: any MachBoostAPIProtocol) async {
        guard isOn else { return }
        try? await (api as? any MachBoostBotMemoryAPI)?.rememberFromChat(text, model: model)
    }
}

/// The switch in Settings, with everything the chats remember behind it.
struct ChatMemorySettings: View {
    @Environment(AppState.self) private var appState
    @AppStorage(ChatMemory.enabledKey) private var isOn = false
    @State private var isShown = false

    private var list: BotMemoryList? { appState.bots.memories[chatsMemoryID] }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline) {
                Toggle("Remember things across chats", isOn: $isOn)
                    .accessibilityIdentifier("chat-memory")
                Spacer()
                Button("Show Memory…") { isShown = true }
                    .disabled(list == nil)
                    .accessibilityIdentifier("chat-memory-show")
            }
            Text("Keeps useful things you say, in your words, on this Mac. Not used for coding or paid APIs. Deleting a chat does not delete what was remembered from it.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .task { await appState.bots.refreshMemory(botID: chatsMemoryID, using: appState.api) }
        .sheet(isPresented: $isShown) {
            VStack(spacing: 0) {
                ScrollView {
                    if let list {
                        BotMemoryView(
                            owner: MemoryOwner(id: chatsMemoryID, name: "MachBoost"),
                            list: BotMemoryList(memories: list.memories, waiting: list.waiting, enabled: isOn),
                            setEnabled: { isOn = $0 }
                        )
                        .padding(20)
                    }
                }
                Divider()
                HStack {
                    Spacer()
                    Button("Done") { isShown = false }
                        .buttonStyle(.appPrimary)
                        .keyboardShortcut(.defaultAction)
                }
                .padding(14)
            }
            .frame(width: 520, height: 560)
            .background(AppStyle.canvas)
        }
    }
}
