import MachBoostDaemonClient
import SwiftUI

/// Whose memory is shown: a bot's, or the one all chats share.
struct MemoryOwner {
    let id: String
    let name: String

    static func bot(_ bot: BotSummary) -> MemoryOwner { MemoryOwner(id: bot.id, name: bot.name) }
}

/// Everything a bot remembers about its owner, and every way to change it.
struct BotMemoryView: View {
    @Environment(AppState.self) private var appState
    @State private var search = ""
    @State private var added = ""
    @State private var isAdding = false
    @State private var isForgetting = false
    @FocusState private var addFocused: Bool
    let owner: MemoryOwner
    let list: BotMemoryList
    let setEnabled: (Bool) -> Void

    private var found: [BotMemory] {
        // The newest first, which is what someone checking on a bot wants to see.
        list.memories.filter { $0.matches(search) }.sorted { $0.saidAt > $1.saidAt }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            switchRow
            if !list.memories.isEmpty || isAdding { searchRow }
            if isAdding { addRow }
            section(found.filter { $0.source != .noted })
            let notes = found.filter { $0.source == .noted }
            if !notes.isEmpty {
                VStack(alignment: .leading, spacing: 5) {
                    AppSectionLabel("\(owner.name)'s own notes")
                    Text(notes.contains { $0.held == true }
                        ? "\(owner.name) read web pages, apps, or other bots before it wrote some of these, so it uses them only once you keep them."
                        : "Written during runs. They may repeat text from pages or files, so they never count as your words.")
                        .font(.system(size: 11.5))
                        .foregroundStyle(AppStyle.inkMuted)
                        .fixedSize(horizontal: false, vertical: true)
                }
                section(notes)
            }
            if list.memories.isEmpty && !isAdding { empty }
            if list.waiting > 0 {
                Text("\(owner.name) will go through your latest messages when your Mac is quiet.")
                    .font(.system(size: 11.5))
                    .foregroundStyle(AppStyle.inkMuted)
                    .accessibilityIdentifier("bot-memory-waiting")
            }
            if !list.memories.isEmpty || list.waiting > 0 {
                Button("Forget Everything…") { isForgetting = true }
                    .buttonStyle(.appDestructive)
                    .controlSize(.small)
                    .accessibilityIdentifier("bot-memory-forget")
            }
        }
        .confirmationDialog("Forget everything?", isPresented: $isForgetting) {
            Button("Forget Everything", role: .destructive) { act { try await $0.forgetBotMemory(botID: owner.id) } }
        } message: {
            Text("\(owner.name) loses all \(list.memories.count) memories and notes. Your conversation stays, and \(owner.name) can still read the recent part of it. This cannot be undone.")
        }
    }

    // MARK: Parts

    private var switchRow: some View {
        Toggle(isOn: Binding(get: { list.enabled }, set: setEnabled)) {
            VStack(alignment: .leading, spacing: 3) {
                Text("Remember what I say").font(.system(size: 13, weight: .medium))
                Text(list.enabled
                    ? "Keeps useful things from your messages, in your words. Never passwords, codes, or card numbers."
                    : "Off. Nothing new is kept, and \(owner.name) does not use what is below.")
                    .font(.system(size: 11.5))
                    .foregroundStyle(AppStyle.inkMuted)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .toggleStyle(AppSwitchToggleStyle())
        .accessibilityIdentifier("bot-memory-switch")
        .appCard(padding: 14)
    }

    private var searchRow: some View {
        HStack(spacing: 8) {
            TextField("Search memory", text: $search)
                .textFieldStyle(AppTextFieldStyle())
                .accessibilityIdentifier("bot-memory-search")
            addButton
        }
    }

    private var addButton: some View {
        Button {
            isAdding = true
            addFocused = true
        } label: { Label("Add", systemImage: "plus") }
        .buttonStyle(.appSecondary)
        .disabled(isAdding)
        .accessibilityIdentifier("bot-memory-add")
    }

    private var addRow: some View {
        HStack(spacing: 8) {
            TextField("Something \(owner.name) should know", text: $added, axis: .vertical)
                .textFieldStyle(AppTextFieldStyle())
                .focused($addFocused)
                .onSubmit(add)
                .accessibilityIdentifier("bot-memory-new")
            Button("Cancel") { isAdding = false; added = "" }.buttonStyle(.appGhost)
            Button("Save", action: add)
                .buttonStyle(.appPrimary)
                .disabled(added.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }
    }

    private var empty: some View {
        VStack(spacing: 14) {
            Image(systemName: "brain")
                .font(.system(size: 26, weight: .light))
                .foregroundStyle(AppStyle.inkFaint)
            Text("Nothing yet. Tell \(owner.name) about yourself as you chat, or add something here.")
                .font(.system(size: 13))
                .foregroundStyle(AppStyle.inkMuted)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 260)
            addButton
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 28)
    }

    @ViewBuilder
    private func section(_ memories: [BotMemory]) -> some View {
        if !memories.isEmpty {
            LazyVStack(spacing: 0) {
                ForEach(memories) { memory in
                    BotMemoryRow(memory: memory, change: { change in
                        act { try await $0.changeBotMemory(id: memory.id, change) }
                    }, delete: {
                        act { try await $0.deleteBotMemory(id: memory.id) }
                    })
                    if memory.id != memories.last?.id { Divider().overlay(AppStyle.line) }
                }
            }
            .appCard(padding: nil)
        } else if !search.isEmpty, found.isEmpty {
            Text("Nothing matches “\(search)”.")
                .font(.system(size: 13))
                .foregroundStyle(AppStyle.inkMuted)
        }
    }

    // MARK: Actions

    private func add() {
        let text = added.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        act({ try await $0.addBotMemory(botID: owner.id, content: text) }) {
            isAdding = false
            added = ""
        }
    }

    private func act(
        _ action: @escaping (any MachBoostBotMemoryAPI) async throws -> Void,
        done: @escaping () -> Void = {}
    ) {
        guard let api = appState.api as? any MachBoostBotMemoryAPI else { return }
        Task {
            do {
                try await action(api)
                done()
            } catch {
                appState.presentedError = error.localizedDescription
            }
            await appState.bots.refreshMemory(botID: owner.id, using: appState.api)
        }
    }
}

/// One memory with where it came from. Editing happens in place.
private struct BotMemoryRow: View {
    @State private var draft: String?
    @FocusState private var isFocused: Bool
    let memory: BotMemory
    let change: (BotMemoryChange) -> Void
    let delete: () -> Void

    private var isOutdated: Bool { memory.replacedAt != nil }

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            VStack(alignment: .leading, spacing: 5) {
                if draft != nil {
                    TextField("Memory", text: Binding(get: { draft ?? "" }, set: { draft = $0 }), axis: .vertical)
                        .textFieldStyle(AppTextFieldStyle())
                        .focused($isFocused)
                        .onSubmit(save)
                        .onExitCommand { draft = nil }
                    HStack(spacing: 6) {
                        Button("Save", action: save).buttonStyle(.appPrimary)
                        Button("Cancel") { draft = nil }.buttonStyle(.appGhost)
                    }
                    .controlSize(.small)
                } else {
                    // Plain text: links in what a bot noted must not be live.
                    Text(verbatim: memory.content)
                        .font(.system(size: 13))
                        .foregroundStyle(isOutdated ? AppStyle.inkMuted : AppStyle.ink)
                        .textSelection(.enabled)
                    HStack(spacing: 6) {
                        Text(BotMemoryText.origin(of: memory))
                            .font(.system(size: 11))
                            .foregroundStyle(AppStyle.inkMuted)
                        if memory.shared { AppBadge("All bots", color: AppStyle.accent) }
                        if memory.held == true { AppBadge("Not used yet", color: AppStyle.amber) }
                    }
                    if memory.held == true {
                        HStack(spacing: 6) {
                            Button("Keep") { change(.keep) }.buttonStyle(.appSecondary)
                            Button("Delete", action: delete).buttonStyle(.appGhost)
                        }
                        .controlSize(.small)
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            Menu {
                Button("Edit") { draft = memory.content; isFocused = true }
                if memory.source != .noted {
                    Button(memory.shared ? "Keep to This Bot" : "Share with All Bots") { change(.shared(!memory.shared)) }
                    Button(isOutdated ? "Still True" : "No Longer True") { change(.current(isOutdated)) }
                }
                Divider()
                Button("Delete", role: .destructive, action: delete)
            } label: { Image(systemName: "ellipsis") }
            .menuStyle(.button)
            .menuIndicator(.hidden)
            .buttonStyle(AppIconButtonStyle())
            .fixedSize()
            .accessibilityLabel("Change this memory")
        }
        .padding(.leading, 14)
        .padding(.trailing, 6)
        .padding(.vertical, 10)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("bot-memory")
    }

    private func save() {
        guard let text = draft?.trimmingCharacters(in: .whitespacesAndNewlines), !text.isEmpty else { return }
        draft = nil
        if text != memory.content { change(.content(text)) }
    }
}

enum BotMemoryText {
    /// Where a memory came from and whether it still counts.
    static func origin(of memory: BotMemory) -> String {
        let day = day(memory.saidAt)
        let origin = switch memory.source {
        case .heard: "You said this on \(day)"
        case .typed: "You added this on \(day)"
        case .noted: "Noted in a run on \(day)"
        case .earlier: "Note from \(day)"
        }
        return memory.replacedAt.map { "\(origin) · changed on \(Self.day($0))" } ?? origin
    }

    private static func day(_ moment: Double) -> String {
        Date(timeIntervalSince1970: moment).formatted(date: .abbreviated, time: .omitted)
    }
}
