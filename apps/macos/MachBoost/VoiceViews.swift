import AVFoundation
import MachBoostDaemonClient
import SwiftUI

/// Everything about talking to MachBoost and hearing it back.
@MainActor
@Observable
final class VoiceModel {
    enum Setting {
        static let sendsRightAway = "machboost.voice.sends-right-away.v1"
        static let readsReplies = "machboost.voice.reads-replies.v1"
        static let usesLargerModel = "machboost.voice.uses-larger-model.v1"
        static let voiceID = "machboost.voice.voice-id.v1"
    }

    let input: VoiceInput
    let speaker: ReplySpeaker
    let correction = VoiceCorrection()
    /// The message box that is being talked to.
    fileprivate var owner: UUID?

    init(input: VoiceInput? = nil, voice: (any SpeechVoice)? = nil, defaults: UserDefaults = .standard) {
        let input = input ?? VoiceInput()
        self.input = input
        speaker = ReplySpeaker(
            voice: voice ?? SystemSpeechVoice { defaults.string(forKey: Setting.voiceID) ?? "" },
            isAllowed: { [weak input] in defaults.bool(forKey: Setting.readsReplies) && input?.isActive == false }
        )
    }

    static func standard() -> VoiceModel {
#if DEBUG
        if let fixture = UITestVoice.model() { return fixture }
#endif
        return VoiceModel()
    }
}

/// Click to talk and again to stop, or hold while talking. Words go into the message
/// box, where only its owner decides what happens to them.
struct VoiceButton: View {
    @Environment(AppState.self) private var appState
    @AppStorage(VoiceModel.Setting.sendsRightAway) private var sendsRightAway = false
    @AppStorage(VoiceModel.Setting.readsReplies) private var readsReplies = false
    @AppStorage(VoiceModel.Setting.usesLargerModel) private var usesLargerModel = false
    @State private var id = UUID()
    @State private var press = VoicePress()
    @State private var spoken = SpokenDraft("")
    @Binding var text: String
    let submit: () -> Void

    private var voice: VoiceModel { appState.voice }
    /// The same in every window, because there is only one microphone.
    private var isOn: Bool { voice.input.isActive }
    private var isMine: Bool { voice.owner == id && isOn }

    var body: some View {
        Button { perform(press.clicked(isActive: isOn)) } label: {
            Image(systemName: isOn ? "waveform" : "mic")
                .font(.system(size: 13, weight: .semibold))
        }
        .buttonStyle(VoiceButtonStyle(isListening: isOn) { isPressed in
            perform(isPressed ? press.down(isActive: isOn) : press.up())
            voice.input.isHeld = isPressed && isOn
        })
        .keyboardShortcut("d", modifiers: [.command, .shift])
        .accessibilityLabel(isOn ? "Stop talking" : "Talk")
        .accessibilityIdentifier("voice-button")
        .help(isOn ? "Stop talking" : "Talk (⇧⌘D). Click, or hold while you speak.")
        .contextMenu {
            Toggle("Send when I stop talking", isOn: $sendsRightAway)
            Toggle("Read replies aloud", isOn: $readsReplies)
        }
        .onChange(of: text) { _, changed in
            // Typing takes over from talking.
            guard isMine, spoken.wasEdited(changed) else { return }
            voice.input.cancel()
        }
        .onChange(of: readsReplies) { _, reads in
            if !reads { voice.speaker.stop() }
        }
        .onDisappear {
            if isMine { voice.input.cancel() }
        }
#if DEBUG
        .onAppear {
            if UITestVoice.talksByItself { perform(.start) }
        }
#endif
    }

    private func perform(_ action: VoicePress.Action?) {
        switch action {
        case .start:
            voice.speaker.stop()
            voice.owner = id
            spoken = SpokenDraft(text)
            voice.input.start(correct: usesLargerModel ? VoiceCorrection.transcriber(for: appState) : nil, hear)
        case .finish: voice.input.finish()
        case nil: break
        }
    }

    private func hear(_ update: VoiceInput.Update) {
        switch update {
        case let .words(words):
            if spoken.isAlone { MacVoiceCommand.holdEarly(words, on: appState.bots.mac) }
            write(words)
        case let .finished(words):
            if spoken.isAlone, let command = MacVoiceCommand(words), command.perform(on: appState.bots.mac) {
                text = spoken.removed(from: text)
                return
            }
            guard write(words), sendsRightAway, !words.isEmpty else { return }
            submit()
        case .interrupted: break
        case .cancelled: text = spoken.removed(from: text)
        }
    }

    @discardableResult
    private func write(_ words: String) -> Bool {
        guard let updated = spoken.adding(words, to: text) else { return false }
        text = updated
        return true
    }
}

private struct VoiceButtonStyle: ButtonStyle {
    let isListening: Bool
    let pressed: (Bool) -> Void

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .foregroundStyle(isListening ? Color.white : AppStyle.ink)
            .frame(width: 32, height: 32)
            .background(isListening ? AppStyle.red : AppStyle.inset, in: Circle())
            .contentShape(Circle())
            .onChange(of: configuration.isPressed) { _, isPressed in pressed(isPressed) }
    }
}

/// Shows that the microphone is on, what went wrong, or that a reply is being read.
/// It sits at the top of a message box and takes no room otherwise.
struct VoiceStatus: View {
    @Environment(AppState.self) private var appState
    @Environment(\.openURL) private var openURL
    @State private var isDownloading = false

    private var voice: VoiceModel { appState.voice }

    var body: some View {
        Group {
            if voice.input.isActive {
                row {
                    VoiceMeter(level: voice.input.level)
                    label(listeningText)
                } action: {
                    Button("Cancel") { voice.input.cancel() }
                        .keyboardShortcut(.cancelAction)
                }
                .accessibilityIdentifier("voice-listening")
            } else if let problem = voice.input.problem {
                row {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(AppStyle.amber)
                        .accessibilityHidden(true)
                    label(problem.message)
                } action: {
                    fix(for: problem)
                    Button("Dismiss") { voice.input.problem = nil }
                }
                .accessibilityIdentifier("voice-problem")
            } else if voice.speaker.isSpeaking {
                row {
                    Image(systemName: "speaker.wave.2.fill")
                        .foregroundStyle(AppStyle.accent)
                        .accessibilityHidden(true)
                    label("Reading aloud. Press any key to stop.")
                } action: {
                    Button("Stop") { voice.speaker.stop() }
                }
                .accessibilityIdentifier("voice-reading")
            }
        }
        .onChange(of: voice.input.phase) { _, phase in
            if phase == .listening { AccessibilityNotification.Announcement("Listening").post() }
        }
    }

    private var listeningText: String {
        switch voice.input.phase {
        case .starting: "Starting the microphone…"
        case .finishing: "Finishing…"
        default: voice.input.isHeld ? "Listening. Let go when you are done." : "Listening. Pause when you are done."
        }
    }

    private func label(_ text: String) -> some View {
        Text(text)
            .foregroundStyle(AppStyle.ink)
            .fixedSize(horizontal: false, vertical: true)
    }

    private func row(@ViewBuilder _ content: () -> some View, @ViewBuilder action: () -> some View) -> some View {
        HStack(spacing: 10) {
            content()
            Spacer(minLength: 0)
            action().buttonStyle(.appGhost).controlSize(.small)
        }
        .font(.system(size: 12))
        .padding(.leading, 18)
        .padding(.trailing, 10)
        .padding(.top, 10)
        .accessibilityElement(children: .contain)
    }

    @ViewBuilder
    private func fix(for problem: VoiceProblem) -> some View {
        if let url = problem.settingsURL {
            Button("Open System Settings") { openURL(url) }
        } else if case let .languageNotDownloaded(locale) = problem {
            Button(isDownloading ? "Downloading…" : "Download from Apple") {
                isDownloading = true
                Task {
                    defer { isDownloading = false }
                    do {
                        try await VoiceLanguage.download(locale)
                        voice.input.problem = nil
                    } catch {
                        appState.presentedError = error.localizedDescription
                    }
                }
            }
            .disabled(isDownloading)
        }
    }
}

/// Moves with the voice, so people can see that they are heard.
private struct VoiceMeter: View {
    private static let shape: [CGFloat] = [0.5, 0.8, 1, 0.7, 0.45]
    let level: Double

    var body: some View {
        HStack(spacing: 2.5) {
            ForEach(Self.shape.indices, id: \.self) { index in
                Capsule()
                    .fill(AppStyle.red)
                    .frame(width: 3, height: 4 + 12 * level * Self.shape[index])
            }
        }
        .frame(height: 16)
        .animation(.easeOut(duration: 0.1), value: level)
        .accessibilityHidden(true)
    }
}

/// Reads a reply aloud as it grows. It only follows replies that start while it is on
/// screen, so opening an old conversation stays quiet.
struct ReplyReader: ViewModifier {
    struct Reply: Equatable {
        let id: String
        /// Counts up when the text starts over, as it does after a bot used a tool.
        var part = 0
        let text: String

        /// The reply as it ended. Text that does not continue this one is a new part.
        func ending(with final: String) -> Reply {
            let continues = final.trimmingPrefix(while: \.isWhitespace)
                .hasPrefix(text.trimmingCharacters(in: .whitespacesAndNewlines))
            return Reply(id: id, part: continues ? part : part + 1, text: final)
        }
    }

    @Environment(AppState.self) private var appState
    let reply: Reply?
    /// How a reply ended, or nil if it was stopped.
    let ended: (Reply) -> Reply?

    func body(content: Content) -> some View {
        content
            .onChange(of: reply) { before, reply in
                let speaker = appState.voice.speaker
                if let before, before.id != reply?.id {
                    if let last = ended(before) {
                        speaker.update(reply: last.id, part: last.part, text: last.text)
                        speaker.finish()
                    } else {
                        speaker.stop()
                    }
                }
                if let reply { speaker.update(reply: reply.id, part: reply.part, text: reply.text) }
            }
            .onDisappear { appState.voice.speaker.stop() }
    }
}

struct VoiceSettings: View {
    @Environment(AppState.self) private var appState
    @AppStorage(VoiceModel.Setting.sendsRightAway) private var sendsRightAway = false
    @AppStorage(VoiceModel.Setting.readsReplies) private var readsReplies = false
    @AppStorage(VoiceModel.Setting.usesLargerModel) private var usesLargerModel = false
    @AppStorage(VoiceModel.Setting.voiceID) private var voiceID = ""
    @State private var voices: [AVSpeechSynthesisVoice] = []

    var body: some View {
        Toggle("Send a message as soon as I stop talking", isOn: $sendsRightAway)
            .accessibilityIdentifier("voice-sends-right-away")
        if VoiceCorrection.isSupported() { largerModel }
        Toggle("Read replies aloud", isOn: $readsReplies)
            .accessibilityIdentifier("voice-reads-replies")
            .onChange(of: readsReplies) { _, reads in
                if !reads { appState.voice.speaker.stop() }
            }
        LabeledContent("Voice") {
            HStack(spacing: 8) {
                Picker("Voice", selection: $voiceID) {
                    Text("Same as this Mac").tag("")
                    ForEach(voices, id: \.identifier) { Text(name(of: $0)).tag($0.identifier) }
                }
                .labelsHidden()
                .fixedSize()
                Button("Play") { appState.voice.speaker.sample("Hi. This is how I sound.") }
            }
        }
        Text("Your Mac listens and speaks by itself. Audio is never kept or sent anywhere. For better voices, open System Settings, Accessibility, Spoken Content.")
            .font(.caption)
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
            .task { voices = SystemSpeechVoice.choices() }
    }

    private var largerModel: some View {
        VStack(alignment: .leading, spacing: 8) {
            if VoiceCorrection.isDownloaded(appState) {
                Toggle("Check my words with a larger model", isOn: $usesLargerModel)
                    .accessibilityIdentifier("voice-larger-model")
            } else {
                HStack(spacing: 10) {
                    Text("Check my words with a larger model")
                    if let progress = appState.voice.correction.progress {
                        ProgressView(value: progress).frame(width: 120)
                    } else {
                        Button("Download \(VoiceCorrection.downloadSizeGB.formatted()) GB") {
                            Task {
                                await appState.voice.correction.download(using: appState)
                                usesLargerModel = VoiceCorrection.isDownloaded(appState)
                            }
                        }
                        .disabled(!appState.serverIsRunning)
                    }
                }
            }
            Text("Gets names and noisy speech right more often. It uses about 3 GB of memory while you talk and for a few minutes after.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func name(of voice: AVSpeechSynthesisVoice) -> String {
        switch voice.quality {
        case .premium: "\(voice.name) (premium)"
        case .enhanced: "\(voice.name) (enhanced)"
        default: voice.name
        }
    }
}
