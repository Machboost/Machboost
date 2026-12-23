import AVFoundation
import Speech

/// Turns audio into words on this Mac. No implementation may send audio anywhere.
protocol SpeechRecognizing: Sendable {
    /// Gets ready for audio. Each value is everything heard so far, and may correct
    /// earlier words. The last one comes after `finish`.
    func start() async throws -> AsyncThrowingStream<String, Error>
    /// Called on the audio thread.
    func append(_ buffer: AVAudioPCMBuffer)
    func finish()
    func cancel()
}

enum SpeechRecognizers {
    static func make(locale: Locale = .current) -> any SpeechRecognizing {
        if #available(macOS 26, *), SpeechTranscriber.isAvailable {
            return AnalyzerSpeechRecognizer(locale: locale)
        }
        return DictationSpeechRecognizer(locale: locale)
    }
}

/// Apple's on-device model for macOS 26 and later. It has no network mode at all.
///
/// It listens twice. One analyzer guesses early, so that words appear while speaking.
/// The other waits for more context and is more accurate, so its words are the ones that
/// stay. Measured together in one analyzer, both turn out as inaccurate as the early one.
@available(macOS 26, *)
final class AnalyzerSpeechRecognizer: SpeechRecognizing {
    private let locale: Locale
    private let session = Locked(Session())

    private struct Session {
        var lines: [AnalyzerLine] = []
        var work: Task<Void, Never>?
    }

    init(locale: Locale) {
        self.locale = locale
    }

    func start() async throws -> AsyncThrowingStream<String, Error> {
        let language = try await Self.installedLanguage(for: locale)
        let early = SpeechTranscriber(
            locale: language, transcriptionOptions: [],
            reportingOptions: [.volatileResults, .fastResults], attributeOptions: []
        )
        let careful = SpeechTranscriber(
            locale: language, transcriptionOptions: [],
            reportingOptions: [], attributeOptions: []
        )
        guard let earlyLine = try await AnalyzerLine(early), let carefulLine = try await AnalyzerLine(careful) else {
            throw VoiceProblem.languageUnavailable(VoiceLanguage.name(of: locale))
        }
        let (words, output) = AsyncThrowingStream<String, Error>.makeStream()
        let work = Task {
            do {
                async let final = Self.finalText(of: careful)
                var settled = ""
                for try await result in early.results {
                    let text = String(result.text.characters)
                    output.yield(settled + text)
                    if result.isFinal { settled += text }
                }
                let text = try await final
                // Only the careful one takes loud static for words, about once in six times.
                output.yield(text.isEmpty || !settled.contains(where: \.isLetter) ? settled : text)
                output.finish()
            } catch {
                output.finish(throwing: error)
            }
        }
        session.withLock { $0 = Session(lines: [earlyLine, carefulLine], work: work) }
        return words
    }

    func append(_ buffer: AVAudioPCMBuffer) {
        session.withLock { $0.lines.forEach { $0.append(buffer) } }
    }

    func finish() {
        takeLines().forEach { $0.finish() }
    }

    func cancel() {
        session.withLock { $0.work?.cancel() }
        takeLines().forEach { $0.cancel() }
    }

    private func takeLines() -> [AnalyzerLine] {
        session.withLock { session in
            defer { session.lines = [] }
            return session.lines
        }
    }

    private static func finalText(of transcriber: SpeechTranscriber) async throws -> String {
        var text = ""
        for try await result in transcriber.results where result.isFinal {
            text += String(result.text.characters)
        }
        return text
    }

    private static func installedLanguage(for locale: Locale) async throws -> Locale {
        guard let supported = await SpeechTranscriber.supportedLocale(equivalentTo: locale) else {
            throw VoiceProblem.languageUnavailable(VoiceLanguage.name(of: locale))
        }
        let installed = await SpeechTranscriber.installedLocales.map { $0.identifier(.bcp47) }
        guard installed.contains(supported.identifier(.bcp47)) else {
            throw VoiceProblem.languageNotDownloaded(supported)
        }
        try await claim(supported)
        return supported
    }

    /// macOS wants an app to say which language it uses, and allows only a few at a time.
    private static func claim(_ language: Locale) async throws {
        let claimed = await AssetInventory.reservedLocales
        guard !claimed.contains(where: { $0.identifier(.bcp47) == language.identifier(.bcp47) }) else { return }
        for other in claimed { await AssetInventory.release(reservedLocale: other) }
        try await AssetInventory.reserve(locale: language)
    }
}

/// One analyzer and the audio going into it, used only while its owner holds a lock.
@available(macOS 26, *)
private final class AnalyzerLine: @unchecked Sendable {
    private let analyzer: SpeechAnalyzer
    private let input: AsyncStream<AnalyzerInput>.Continuation
    private let converter: AudioFormatConverter

    init?(_ transcriber: SpeechTranscriber) async throws {
        guard let format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber]) else {
            return nil
        }
        let (audio, input) = AsyncStream<AnalyzerInput>.makeStream()
        analyzer = SpeechAnalyzer(modules: [transcriber])
        self.input = input
        converter = AudioFormatConverter(to: format)
        try await analyzer.prepareToAnalyze(in: format)
        try await analyzer.start(inputSequence: audio)
    }

    func append(_ buffer: AVAudioPCMBuffer) {
        guard let converted = converter.convert(buffer) else { return }
        input.yield(AnalyzerInput(buffer: converted))
    }

    func finish() {
        input.finish()
        Task { [analyzer] in
            do {
                try await analyzer.finalizeAndFinishThroughEndOfInput()
            } catch {
                await analyzer.cancelAndFinishNow()
            }
        }
    }

    func cancel() {
        input.finish()
        Task { [analyzer] in await analyzer.cancelAndFinishNow() }
    }
}

/// The older recognizer, for macOS 14 and 15. It can use Apple's servers, so it is
/// told not to, and is not used at all where it could not work without them.
final class DictationSpeechRecognizer: SpeechRecognizing {
    private let locale: Locale
    private let session = Locked(Session())

    private struct Session {
        var request: SFSpeechAudioBufferRecognitionRequest?
        var task: SFSpeechRecognitionTask?
    }

    init(locale: Locale) {
        self.locale = locale
    }

    func start() async throws -> AsyncThrowingStream<String, Error> {
        guard await Self.isAuthorized() else { throw VoiceProblem.recognitionDenied }
        guard let recognizer = SFSpeechRecognizer(locale: locale), recognizer.supportsOnDeviceRecognition else {
            throw VoiceProblem.languageUnavailable(VoiceLanguage.name(of: locale))
        }
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.requiresOnDeviceRecognition = true
        request.shouldReportPartialResults = true
        request.addsPunctuation = true
        let (words, output) = AsyncThrowingStream<String, Error>.makeStream()
        let task = recognizer.recognitionTask(with: request) { result, error in
            if let result { output.yield(result.bestTranscription.formattedString) }
            if let error {
                output.finish(throwing: error)
            } else if result?.isFinal == true {
                output.finish()
            }
        }
        session.withLock { $0 = Session(request: request, task: task) }
        return words
    }

    func append(_ buffer: AVAudioPCMBuffer) {
        session.withLock { $0.request?.append(buffer) }
    }

    func finish() {
        session.withLock { $0.request?.endAudio() }
    }

    func cancel() {
        session.withLock { $0.task?.cancel() }
    }

    private static func isAuthorized() async -> Bool {
        switch SFSpeechRecognizer.authorizationStatus() {
        case .authorized: return true
        case .notDetermined:
            return await withCheckedContinuation { continuation in
                SFSpeechRecognizer.requestAuthorization { continuation.resume(returning: $0 == .authorized) }
            }
        default: return false
        }
    }
}

enum VoiceLanguage {
    static func name(of locale: Locale) -> String {
        Locale.current.localizedString(forIdentifier: locale.identifier) ?? locale.identifier
    }

    /// Gets a language from Apple. This is the only part of voice that uses the network.
    static func download(_ locale: Locale) async throws {
        guard #available(macOS 26, *) else { return }
        let module = SpeechTranscriber(locale: locale, preset: .transcription)
        try await AssetInventory.assetInstallationRequest(supporting: [module])?.downloadAndInstall()
    }
}

/// Changes audio to the format a recognizer wants. The source format can change at any
/// time, because people plug in headphones while they talk.
final class AudioFormatConverter {
    private let target: AVAudioFormat
    private var converter: AVAudioConverter?

    init(to target: AVAudioFormat) {
        self.target = target
    }

    func convert(_ buffer: AVAudioPCMBuffer) -> AVAudioPCMBuffer? {
        if converter?.inputFormat != buffer.format {
            converter = AVAudioConverter(from: buffer.format, to: target)
            converter?.primeMethod = .none
        }
        let ratio = target.sampleRate / buffer.format.sampleRate
        let capacity = AVAudioFrameCount((Double(buffer.frameLength) * ratio).rounded(.up)) + 1
        guard let converter, let output = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: capacity) else {
            return nil
        }
        let source = Once(buffer)
        var error: NSError?
        converter.convert(to: output, error: &error) { _, status in
            guard let next = source.take() else {
                status.pointee = .noDataNow
                return nil
            }
            status.pointee = .haveData
            return next
        }
        return error == nil && output.frameLength > 0 ? output : nil
    }
}

/// Hands over one buffer once. The converter asks for it on the calling thread.
private final class Once: @unchecked Sendable {
    private var buffer: AVAudioPCMBuffer?

    init(_ buffer: AVAudioPCMBuffer) {
        self.buffer = buffer
    }

    func take() -> AVAudioPCMBuffer? {
        defer { buffer = nil }
        return buffer
    }
}

/// State shared between the audio thread and the rest of the app.
final class Locked<Value>: @unchecked Sendable {
    private var value: Value
    private let lock = NSLock()

    init(_ value: Value) {
        self.value = value
    }

    func withLock<Result>(_ body: (inout Value) throws -> Result) rethrows -> Result {
        try lock.withLock { try body(&value) }
    }
}
