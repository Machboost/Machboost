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
    @State private var images = false
    /// Nil until chosen, which leaves the choice to what suits the model.
    @State private var chosenBrowser: BotBrowserAccess?
    @State private var thinking = BotThinking.off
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
                VStack(spacing: 34) {
                    heading
                    starters
                }
                .padding(28)
                .frame(maxWidth: 680)
                .frame(maxWidth: .infinity)
                .containerRelativeFrame(.vertical) { height, _ in max(440, height) }
            }
            if model.isEmpty {
                modelNotice
            } else if fileRoot != nil || web != .off || browser != .off, let warning = selectedModel?.toolWarning {
                BotModelWarning(text: warning)
            }
            MessageComposer(
                placeholder: "Message your new bot",
                text: $text,
                isFocused: $composerIsFocused,
                canSend: canStart,
                identifier: "bot-composer",
                submit: startByWriting
            ) {
                EmptyView()
            } leading: {
                BotAccessMenu(
                    fileRoot: fileRoot,
                    web: web,
                    isRisky: fileRoot != nil && web != .off,
                    setFileRoot: { fileRoot = $0 },
                    setWeb: { web = $0 },
                    browser: supportsBrowser ? browser : nil,
                    setBrowser: { chosenBrowser = $0 },
                    images: appState.imageModel == nil ? nil : images,
                    setImages: { images = $0 },
                    openModels: openModels
                ) {}
            } trailing: {
                BotModelButton(
                    selection: model,
                    select: { model = $0 },
                    thinking: supportsBrowser ? thinking : nil,
                    setThinking: { thinking = $0 },
                    openModels: openModels
                )
            }
            .padding(.top, 8)
            .padding(.bottom, 16)
        }
        .background(AppStyle.canvas)
        .onAppear { composerIsFocused = true }
        .onChange(of: appState.defaultBotModel, initial: true) { _, suggested in
            if model.isEmpty { model = suggested ?? "" }
        }
    }

    private var heading: some View {
        VStack(spacing: 14) {
            // The face follows the name, so naming a bot is also picking its look.
            BotFace(name: typedName.isEmpty ? BotStarter.defaultName : typedName, size: 96)
                .animation(.snappy(duration: 0.25), value: typedName)
            TextField("Name your bot", text: $name)
                .textFieldStyle(.plain)
                .font(.system(size: 26, weight: .semibold))
                .multilineTextAlignment(.center)
                .foregroundStyle(AppStyle.ink)
                .frame(maxWidth: 420)
                .onSubmit { composerIsFocused = true }
                .accessibilityIdentifier("new-bot-name")
            Text("Say hi below and it starts. The name is optional.")
                .font(.system(size: 13))
                .foregroundStyle(AppStyle.inkMuted)
        }
    }

    private var starters: some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 170), spacing: 12, alignment: .top)], spacing: 12) {
            ForEach(BotStarter.all) { starter in
                Button { start(starter) } label: {
                    VStack(alignment: .leading, spacing: 10) {
                        BotFace(name: starter.name, size: 34)
                        VStack(alignment: .leading, spacing: 3) {
                            Text(starter.name)
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundStyle(AppStyle.ink)
                            Text(starter.summary)
                                .font(.system(size: 12))
                                .foregroundStyle(AppStyle.inkMuted)
                                .multilineTextAlignment(.leading)
                                .lineLimit(2, reservesSpace: true)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(14)
                    .contentShape(Rectangle())
                }
                .buttonStyle(BotStarterButtonStyle())
                .disabled(model.isEmpty || isWorking)
                .accessibilityLabel("Start \(starter.name)")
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

    private var selectedModel: CatalogModel? {
        appState.botModels.first { $0.name == model }
    }

    private var typedName: String { name.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var supportsBrowser: Bool { bots.overview?.settings.supportsBrowser == true }

    /// On from the start for models that handle tools well. It still asks before it acts.
    /// A bot with private files starts without it, because a page could draw them out.
    private var browser: BotBrowserAccess {
        chosenBrowser ?? (selectedModel?.toolWarning == nil && fileRoot == nil ? .ask : .off)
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
        let draft = BotDraft(
            name: typedName.isEmpty ? unusedName(suggestion.isEmpty ? BotStarter.defaultName : suggestion) : typedName,
            instructions: instructions,
            model: model,
            fileRoot: fileRoot,
            teammates: [],
            web: web,
            notify: true,
            browser: supportsBrowser ? browser : nil,
            thinking: supportsBrowser ? thinking : nil,
            images: appState.imageModel == nil ? nil : images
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

private struct BotStarterButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View { Card(configuration: configuration) }

    private struct Card: View {
        let configuration: ButtonStyle.Configuration
        @State private var isHovered = false

        var body: some View {
            configuration.label
                .background(
                    isHovered ? AppStyle.hover : AppStyle.inset,
                    in: RoundedRectangle(cornerRadius: 18, style: .continuous)
                )
                .offset(y: isHovered && !configuration.isPressed ? -2 : 0)
                .onHover { isHovered = $0 }
                .animation(.snappy(duration: 0.18), value: isHovered)
        }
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
