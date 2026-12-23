import AppKit
import MachBoostDaemonClient
import SwiftUI

/// Where a new bot starts. Writing to it creates it, so there is no form to fill in.
struct BotStartView: View {
    @Environment(AppState.self) private var appState
    @State private var name = ""
    @State private var text = ""
    @State private var model = ""
    @State private var fileRoot: String?
    @State private var web = BotWebAccess.off
    @State private var isWorking = false
    /// Kept after a failed message, so that trying again does not make a second bot.
    @State private var createdID: String?
    @FocusState private var composerIsFocused: Bool
    let opened: (String) -> Void
    let openModels: () -> Void

    private var bots: BotsModel { appState.bots }

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(spacing: 26) {
                    heading
                    starters
                }
                .padding(.horizontal, 28)
                .padding(.vertical, 40)
                .frame(maxWidth: 720)
                .frame(maxWidth: .infinity)
            }
            if model.isEmpty {
                modelNotice
            } else if fileRoot != nil || web != .off, let warning = selectedModel?.toolWarning {
                BotModelWarning(text: warning)
            }
            BotComposer(
                placeholder: "Message your new bot",
                text: $text,
                isFocused: $composerIsFocused,
                canSend: canStart,
                submit: startByWriting
            ) {
                BotAccessMenu(
                    summary: BotFormat.access(fileRoot: fileRoot, web: web),
                    isRisky: fileRoot != nil && web != .off,
                    fileRoot: fileRoot,
                    web: web,
                    setFileRoot: { fileRoot = $0 },
                    setWeb: { web = $0 }
                ) {}
                modelMenu
            }
        }
        .background(AppStyle.canvas)
        .onAppear { composerIsFocused = true }
        .onChange(of: appState.defaultBotModel, initial: true) { _, suggested in
            if model.isEmpty { model = suggested ?? "" }
        }
    }

    private var heading: some View {
        VStack(spacing: 12) {
            AppIconTile(symbol: "sparkles")
            Text("New bot")
                .font(AppStyle.display(30))
                .kerning(-0.8)
                .foregroundStyle(AppStyle.ink)
                .accessibilityAddTraits(.isHeader)
            Text("Just write to it below. Unlike a chat, a bot stays around: it keeps one ongoing conversation, can use the access you give it, and can run on a schedule.")
                .font(.system(size: 13))
                .foregroundStyle(AppStyle.inkMuted)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: 440)
            TextField("Name it (optional)", text: $name)
                .textFieldStyle(AppTextFieldStyle())
                .frame(width: 240)
                .padding(.top, 4)
                .accessibilityIdentifier("new-bot-name")
        }
    }

    private var starters: some View {
        VStack(alignment: .leading, spacing: 10) {
            AppSectionLabel("Or start with one of these")
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 200), spacing: 10, alignment: .top)], spacing: 10) {
                ForEach(BotStarter.all) { starter in
                    Button { start(starter) } label: {
                        HStack(alignment: .top, spacing: 10) {
                            Image(systemName: starter.symbol)
                                .font(.system(size: 13, weight: .medium))
                                .foregroundStyle(AppStyle.accent)
                                .frame(width: 20, height: 18)
                                .accessibilityHidden(true)
                            VStack(alignment: .leading, spacing: 3) {
                                Text(starter.name)
                                    .font(.system(size: 13, weight: .medium))
                                    .foregroundStyle(AppStyle.ink)
                                Text(starter.summary)
                                    .font(.system(size: 12))
                                    .foregroundStyle(AppStyle.inkMuted)
                                    .multilineTextAlignment(.leading)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                            Spacer(minLength: 0)
                        }
                        .frame(maxWidth: .infinity, minHeight: 52, alignment: .topLeading)
                        .appCard(padding: 12)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .disabled(model.isEmpty || isWorking)
                    .accessibilityLabel("Start \(starter.name)")
                }
            }
        }
    }

    private var modelNotice: some View {
        HStack(spacing: 10) {
            Image(systemName: "shippingbox").foregroundStyle(AppStyle.amber).accessibilityHidden(true)
            Text("Bots run on this Mac, so they need a downloaded model.")
                .font(.system(size: 12))
                .foregroundStyle(AppStyle.ink)
            Spacer(minLength: 0)
            Button("Get a model", action: openModels).controlSize(.small)
        }
        .modifier(BotComposerNotice())
    }

    private var modelMenu: some View {
        Menu {
            Picker("Model", selection: $model) {
                ForEach(appState.botModels) { Text($0.displayName).tag($0.name) }
            }
            .pickerStyle(.inline)
            .labelsHidden()
        } label: {
            BotComposerLabel(selectedModel?.displayName ?? "No model", symbol: "cpu")
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .disabled(appState.botModels.isEmpty)
        .accessibilityLabel("Model")
        .accessibilityIdentifier("new-bot-model")
    }

    private var selectedModel: CatalogModel? {
        appState.botModels.first { $0.name == model }
    }

    private var trimmedText: String { text.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var canStart: Bool {
        !trimmedText.isEmpty && !model.isEmpty && !isWorking && appState.serverIsRunning
    }

    private func startByWriting() {
        guard canStart else { return }
        create(name: "", instructions: BotStarter.anything, message: trimmedText)
    }

    private func start(_ starter: BotStarter) {
        if starter.needsFolder, fileRoot == nil {
            guard let folder = BotFolderPanel.choose() else { return }
            fileRoot = folder
        }
        create(name: starter.name, instructions: starter.instructions, message: trimmedText)
    }

    private func create(name suggestion: String, instructions: String, message: String) {
        let typed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let draft = BotDraft(
            name: typed.isEmpty ? unusedName(suggestion.isEmpty ? BotStarter.defaultName : suggestion) : typed,
            instructions: instructions,
            model: model,
            fileRoot: fileRoot,
            teammates: [],
            web: web,
            notify: true
        )
        isWorking = true
        Task {
            defer { isWorking = false }
            if createdID == nil {
                await appState.performBotAction { createdID = try await $0.saveBot(draft) }
            }
            guard let id = createdID else { return }
            if !message.isEmpty {
                do {
                    try await bots.send(message, to: id, using: appState.api)
                } catch {
                    appState.presentedError = error.localizedDescription
                    return
                }
            }
            opened(id)
        }
    }

    private func unusedName(_ base: String) -> String {
        let taken = Set((bots.overview?.bots ?? []).map(\.name))
        guard taken.contains(base) else { return base }
        return (2...).lazy.map { "\(base) \($0)" }.first { !taken.contains($0) } ?? base
    }
}

/// A bot to talk to right away. None of these runs by itself.
struct BotStarter: Identifiable {
    static let defaultName = "My bot"
    static let anything = """
    Be a helpful assistant to your owner. Answer questions and help them think, plan, and write. \
    Keep replies short unless they ask for more.
    """

    let name: String
    let summary: String
    let symbol: String
    var needsFolder = false
    let instructions: String
    var id: String { name }

    static let all = [
        BotStarter(
            name: "Study buddy",
            summary: "Explains things simply and quizzes you.",
            symbol: "graduationcap",
            instructions: """
            Help your owner learn. Explain things simply with one good example. When they want \
            practice, ask one question at a time and wait for their answer before you correct it.
            """
        ),
        BotStarter(
            name: "Writing editor",
            summary: "Paste a draft and get it back clearer.",
            symbol: "pencil.line",
            instructions: """
            Edit what your owner pastes. Return the improved text first, then list the most \
            important changes in a few words each. Keep their voice and never add facts.
            """
        ),
        BotStarter(
            name: "Project helper",
            summary: "Answers questions about one folder you pick.",
            symbol: "folder",
            needsFolder: true,
            instructions: """
            Answer your owner's questions about the project in the folder. Look at the files \
            before you answer, name the ones you used, and say so when you cannot find something.
            """
        ),
    ]
}

/// Asks for the folder a bot may read.
@MainActor
enum BotFolderPanel {
    static func choose() -> String? {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.prompt = "Allow reading"
        panel.message = "The bot can read files in this folder. It cannot change them."
        return panel.runModal() == .OK ? panel.url?.path : nil
    }
}

extension CatalogModel {
    /// Models smaller than this on disk often skip steps or give up when they use tools.
    private static let reliableToolSizeGB = 4.0

    /// Why a bot with this model may struggle with files, the web, or other tools.
    var toolWarning: String? {
        guard supportsTools else { return "\(displayName) may not use files or tools reliably." }
        guard let size = diskSizeGB ?? downloadSizeGB, size < Self.reliableToolSizeGB else { return nil }
        return "\(displayName) is a small model. It is fine for talking, but can miss steps when it uses "
            + "files or tools. A larger model is more reliable."
    }
}

struct BotModelWarning: View {
    let text: String

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(AppStyle.amber)
                .accessibilityHidden(true)
            Text(text)
                .font(.system(size: 12))
                .foregroundStyle(AppStyle.ink)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
        .modifier(BotComposerNotice())
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("bot-model-warning")
    }
}

extension AppState {
    /// Bots run on this Mac, so models that only a connected device has are left out.
    var botModels: [CatalogModel] {
        catalog.filter { $0.cached && $0.supportsChat && $0.support == "ready" }
    }

    var defaultBotModel: String? {
        let loaded = Set(loadedModels.map(\.model))
        let capable = botModels.filter(\.supportsTools)
        return (capable.first { loaded.contains($0.repository ?? $0.name) }
            ?? capable.first(where: \.recommended)
            ?? capable.first
            ?? botModels.first)?.name
    }
}
