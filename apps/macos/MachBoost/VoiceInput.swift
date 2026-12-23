import AVFoundation
import Observation

/// Why talking did not work, in words for the person who tried.
enum VoiceProblem: Error, Equatable {
    case microphoneDenied
    case recognitionDenied
    case noMicrophone
    case microphoneUnavailable
    case languageUnavailable(String)
    case languageNotDownloaded(Locale)
    case heardNothing
    case recognitionFailed

    var message: String {
        switch self {
        case .microphoneDenied: "MachBoost is not allowed to use the microphone."
        case .recognitionDenied: "MachBoost is not allowed to recognize speech."
        case .noMicrophone: "No microphone is connected."
        case .microphoneUnavailable: "The microphone could not be used. Another app may be holding it."
        case let .languageUnavailable(name): "This Mac cannot recognize \(name) without the internet."
        case let .languageNotDownloaded(locale):
            "\(VoiceLanguage.name(of: locale)) speech is not on this Mac yet."
        case .heardNothing: "Nothing was heard. Check the microphone in System Settings."
        case .recognitionFailed: "Speech recognition stopped. Your words so far were kept."
        }
    }

    /// The part of System Settings that solves this.
    var settingsURL: URL? {
        let page: String? = switch self {
        case .microphoneDenied: "com.apple.preference.security?Privacy_Microphone"
        case .recognitionDenied: "com.apple.preference.security?Privacy_SpeechRecognition"
        case .heardNothing, .noMicrophone: "com.apple.Sound-Settings.extension"
        default: nil
        }
        return page.flatMap { URL(string: "x-apple.systempreferences:\($0)") }
    }
}

/// Listens while someone talks. It produces words for a message box and nothing else:
/// it cannot send, approve, or change anything by itself.
@MainActor
@Observable
final class VoiceInput {
    enum Phase: Equatable { case idle, starting, listening, finishing }

    enum Update: Equatable {
        /// Everything heard so far.
        case words(String)
        case finished(String)
        /// Stopped by a problem. The words so far are worth keeping, but not sending.
        case interrupted
        /// Nothing should be left of it.
        case cancelled
    }

    struct Timing: Sendable {
        /// Silence that ends a message.
        var pause = Duration.seconds(1.6)
        /// How long to wait for the first word.
        var patience = Duration.seconds(8)
        /// A forgotten microphone turns itself off.
        var longest = Duration.seconds(300)
        /// How long the recognizer may take to settle the last words.
        var settling = Duration.seconds(5)
    }

    private(set) var phase = Phase.idle
    private(set) var level = 0.0
    var problem: VoiceProblem?
    /// While a button is held, a pause does not end the message.
    var isHeld = false

    @ObservationIgnored private let input: any AudioInput
    @ObservationIgnored private let makeRecognizer: @MainActor () -> any SpeechRecognizing
    @ObservationIgnored private let timing: Timing
    @ObservationIgnored private var recognizer: (any SpeechRecognizing)?
    @ObservationIgnored private var tasks: [Task<Void, Never>] = []
    @ObservationIgnored private var onUpdate: ((Update) -> Void)?
    @ObservationIgnored private var words = ""
    @ObservationIgnored private var session = 0

    init(
        input: any AudioInput = Microphone(),
        timing: Timing = Timing(),
        recognizer: @escaping @MainActor () -> any SpeechRecognizing = { SpeechRecognizers.make() }
    ) {
        self.input = input
        self.timing = timing
        makeRecognizer = recognizer
    }

    var isActive: Bool { phase != .idle }

    /// `correct` hears everything again once the person is done, if there is a better model.
    func start(correct: VoiceCorrection.Transcribe? = nil, _ onUpdate: @escaping (Update) -> Void) {
        guard phase == .idle else { return }
        session += 1
        let current = session
        phase = .starting
        problem = nil
        words = ""
        self.onUpdate = onUpdate
        tasks = [Task { await run(current, correct: correct) }]
    }

    /// Stop listening and settle what was heard.
    func finish() {
        switch phase {
        case .starting:
            end(.cancelled)
        case .listening:
            phase = .finishing
            level = 0
            input.stop()
            recognizer?.finish()
            let current = session
            tasks.append(Task {
                try? await Task.sleep(for: timing.settling)
                guard !Task.isCancelled, session == current, phase == .finishing else { return }
                end(.finished(words))
            })
        case .idle, .finishing: break
        }
    }

    func cancel() {
        end(.cancelled)
    }

    private func run(_ current: Int, correct: VoiceCorrection.Transcribe?) async {
        guard await input.isAllowed() else { return fail(.microphoneDenied, in: current) }
        guard isCurrent(current) else { return }
        let live = makeRecognizer()
        let recognizer = correct.map { CorrectedSpeechRecognizer(live: live, transcribe: $0) } ?? live
        do {
            let results = try await recognizer.start()
            guard isCurrent(current) else { return recognizer.cancel() }
            self.recognizer = recognizer
            let (levels, meter) = AsyncStream<Double>.makeStream(bufferingPolicy: .bufferingNewest(1))
            try input.start(
                receive: { buffer in
                    recognizer.append(buffer)
                    meter.yield(buffer.loudness)
                },
                failed: { [weak self] in self?.fail($0, in: current) }
            )
            phase = .listening
            tasks.append(Task {
                for await level in levels where phase == .listening { self.level = level }
            })
            watchForSilence(current)
            for try await text in results {
                guard isCurrent(current) else { return }
                if text != words {
                    words = text
                    if phase == .listening { watchForSilence(current) }
                    onUpdate?(.words(text))
                }
            }
            guard isCurrent(current) else { return }
            end(.finished(words))
        } catch let problem as VoiceProblem {
            recognizer.cancel()
            fail(problem, in: current)
        } catch {
            recognizer.cancel()
            fail(.recognitionFailed, in: current)
        }
    }

    @ObservationIgnored private var silence: Task<Void, Never>?

    /// New words restart this. Noise does not, because the recognizer ignores it.
    private func watchForSilence(_ current: Int) {
        let isFirst = words.isEmpty
        silence?.cancel()
        silence = Task {
            try? await Task.sleep(for: isFirst ? timing.patience : timing.pause)
            while isHeld, !Task.isCancelled { try? await Task.sleep(for: .milliseconds(100)) }
            guard !Task.isCancelled, isCurrent(current), phase == .listening else { return }
            if isFirst { fail(.heardNothing, in: current) } else { finish() }
        }
        guard isFirst else { return }
        tasks.append(Task {
            try? await Task.sleep(for: timing.longest)
            guard !Task.isCancelled, isCurrent(current) else { return }
            finish()
        })
    }

    private func isCurrent(_ current: Int) -> Bool {
        session == current && phase != .idle
    }

    private func fail(_ problem: VoiceProblem, in current: Int) {
        guard isCurrent(current) else { return }
        end(words.isEmpty ? .cancelled : .interrupted)
        self.problem = problem
    }

    private func end(_ update: Update) {
        guard phase != .idle else { return }
        phase = .idle
        level = 0
        isHeld = false
        input.stop()
        if update == .cancelled || update == .interrupted { recognizer?.cancel() }
        recognizer = nil
        silence?.cancel()
        tasks.forEach { $0.cancel() }
        tasks = []
        let report = onUpdate
        onUpdate = nil
        report?(update)
    }
}

/// Puts spoken words after what was already typed, and notices when the person types.
struct SpokenDraft: Equatable {
    private let original: String
    private let before: String
    private var written: String

    init(_ draft: String) {
        original = draft
        before = draft.isEmpty || draft.last?.isWhitespace == true ? draft : draft + " "
        written = draft
    }

    /// The draft as it was before talking, unless it was changed by hand since.
    func removed(from draft: String) -> String {
        wasEdited(draft) ? draft : original
    }

    /// Whether nothing was typed before talking.
    var isAlone: Bool { before.isEmpty }

    func wasEdited(_ draft: String) -> Bool { draft != written }

    /// Nil when the text was changed by hand, which is then left alone.
    mutating func adding(_ words: String, to draft: String) -> String? {
        guard !wasEdited(draft) else { return nil }
        let words = words.trimmingCharacters(in: .whitespacesAndNewlines)
        written = words.isEmpty ? written : before + words
        return written
    }
}

/// Tells a click, which starts and later stops, from a hold, which lasts while pressed.
struct VoicePress {
    enum Action: Equatable { case start, finish }

    static let holdSeconds: TimeInterval = 0.35
    /// A button also reports a click when a press ends. That click was already handled.
    private static let echoSeconds: TimeInterval = 0.2

    private var startedAt: Date?
    private var ignoresClicksUntil = Date.distantPast

    mutating func down(isActive: Bool, at now: Date = .now) -> Action? {
        guard !isActive else { return nil }
        startedAt = now
        return .start
    }

    mutating func up(at now: Date = .now) -> Action? {
        guard let startedAt else { return nil }
        self.startedAt = nil
        ignoresClicksUntil = now.addingTimeInterval(Self.echoSeconds)
        return now.timeIntervalSince(startedAt) >= Self.holdSeconds ? .finish : nil
    }

    mutating func clicked(isActive: Bool, at now: Date = .now) -> Action? {
        guard startedAt == nil, now >= ignoresClicksUntil else { return nil }
        return isActive ? .finish : .start
    }
}
