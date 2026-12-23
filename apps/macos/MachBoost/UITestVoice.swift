#if DEBUG
import AVFoundation
import Foundation

/// A voice for UI tests and design review. It never opens the microphone or makes a sound.
@MainActor
enum UITestVoice {
    /// `listening`, `denied`, or `reading` opens that state, and `talking` starts to talk.
    /// Whoever talks is heard saying `phrase`.
    static let environmentKey = "MACHBOOST_UI_TEST_VOICE"
    static let phrase = "Which invoices are overdue?"

    private static let state: String? = {
        let environment = ProcessInfo.processInfo.environment
        return environment["MACHBOOST_UI_TESTING"] == "1" ? environment[environmentKey, default: ""] : nil
    }()
    static var talksByItself: Bool { state == "talking" }

    static func model() -> VoiceModel? {
        guard let state else { return nil }
        let model = VoiceModel(
            input: VoiceInput(
                input: SilentInput(isAllowed: state != "denied"),
                timing: .init(patience: .seconds(state == "listening" ? 600 : 8)),
                recognizer: { ScriptedRecognizer(phrase: state == "listening" ? "" : phrase) }
            ),
            voice: SilentVoice()
        )
        switch state {
        case "listening", "denied": model.input.start { _ in }
        case "reading": model.speaker.sample(phrase)
        default: break
        }
        return model
    }

    private final class SilentInput: AudioInput {
        private let allowed: Bool
        init(isAllowed: Bool) { allowed = isAllowed }
        func isAllowed() async -> Bool { allowed }
        func start(
            receive: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
            failed: @escaping @MainActor (VoiceProblem) -> Void
        ) {}
        func stop() {}
    }

    private final class SilentVoice: SpeechVoice {
        var onSilence: (() -> Void)?
        func say(_ sentence: String) {}
        func stop() {}
    }

    private final class ScriptedRecognizer: SpeechRecognizing {
        private let phrase: String
        private let output = Locked<AsyncThrowingStream<String, Error>.Continuation?>(nil)

        init(phrase: String) { self.phrase = phrase }

        func start() async throws -> AsyncThrowingStream<String, Error> {
            let (words, continuation) = AsyncThrowingStream<String, Error>.makeStream()
            output.withLock { $0 = continuation }
            if !phrase.isEmpty { continuation.yield(phrase) }
            return words
        }

        func append(_ buffer: AVAudioPCMBuffer) {}
        func finish() { output.withLock { $0?.finish() } }
        func cancel() { finish() }
    }
}
#endif
