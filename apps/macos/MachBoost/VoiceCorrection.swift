import AVFoundation
import MachBoostDaemonClient
import Observation

/// The larger speech model people can download. It hears names and noisy speech better
/// than macOS does, but it gives no words while someone is still talking.
@MainActor
@Observable
final class VoiceCorrection {
    static let model = "mlx-community/parakeet-tdt-0.6b-v3"
    static let downloadSizeGB = 2.5
    private static let languages: Set<String> = [
        "bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu", "it",
        "lt", "lv", "mt", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk",
    ]
    private static let localHosts: Set<String> = ["127.0.0.1", "localhost", "::1"]

    typealias Transcribe = @Sendable (Data) async throws -> String

    /// Set while the model downloads, from 0 to 1.
    private(set) var progress: Double?

    static func isSupported(locale: Locale = .current) -> Bool {
        locale.language.languageCode.map { languages.contains($0.identifier) } ?? false
    }

    static func isDownloaded(_ appState: AppState) -> Bool {
        appState.catalog.contains { ($0.repository ?? $0.name) == model && $0.cached }
    }

    /// Nil unless the model can be used without audio leaving this Mac.
    static func transcriber(for appState: AppState) -> Transcribe? {
        guard isSupported(), isDownloaded(appState), appState.serverIsRunning,
              let host = appState.configuration.endpoint.host(), localHosts.contains(host),
              let api = appState.api as? any MachBoostSpeechAPI else { return nil }
        return { try await api.transcribe(wav: $0) }
    }

    func download(using appState: AppState) async {
        guard progress == nil else { return }
        progress = 0
        defer { progress = nil }
        do {
            let requestID = "pull-\(UUID().uuidString.lowercased())"
            for try await event in appState.api.streamPull(model: Self.model, requestID: requestID) {
                if let error = event.error { throw MachBoostAPIError.stream(error) }
                if let completed = event.completed, let total = event.total, total > 0 {
                    progress = min(1, Double(completed) / Double(total))
                }
            }
            await appState.refreshAll()
        } catch {
            appState.presentedError = error.localizedDescription
        }
    }
}

/// Shows words from one recognizer while someone talks, then has the larger model hear
/// it all again. The audio stays in memory for that long. If the model cannot answer,
/// the first words stand.
final class CorrectedSpeechRecognizer: SpeechRecognizing {
    private let live: any SpeechRecognizing
    private let transcribe: VoiceCorrection.Transcribe
    private let recording = Locked(SpeechRecording())

    init(live: any SpeechRecognizing, transcribe: @escaping VoiceCorrection.Transcribe) {
        self.live = live
        self.transcribe = transcribe
    }

    func start() async throws -> AsyncThrowingStream<String, Error> {
        let words = try await live.start()
        let (corrected, output) = AsyncThrowingStream<String, Error>.makeStream()
        let work = Task {
            do {
                var heard = ""
                for try await text in words {
                    heard = text
                    output.yield(text)
                }
                let wav = recording.withLock { $0.take() }
                // Without words there was only noise, in which a model may imagine some.
                if !heard.isEmpty, let text = try? await transcribe(wav), !text.isEmpty { output.yield(text) }
                output.finish()
            } catch {
                output.finish(throwing: error)
            }
        }
        output.onTermination = { _ in work.cancel() }
        return corrected
    }

    func append(_ buffer: AVAudioPCMBuffer) {
        live.append(buffer)
        recording.withLock { $0.append(buffer) }
    }

    func finish() { live.finish() }

    func cancel() {
        live.cancel()
        _ = recording.withLock { $0.take() }
    }
}

/// Speech in memory, as the 16-bit samples that speech models expect.
struct SpeechRecording {
    private static let format = AVAudioFormat(
        commonFormat: .pcmFormatInt16, sampleRate: 16_000, channels: 1, interleaved: true
    )!

    private let converter = AudioFormatConverter(to: format)
    private var samples = Data()

    mutating func append(_ buffer: AVAudioPCMBuffer) {
        guard let converted = converter.convert(buffer), let channel = converted.int16ChannelData?[0] else { return }
        samples.append(Data(bytes: channel, count: Int(converted.frameLength) * MemoryLayout<Int16>.size))
    }

    /// A WAV file of everything so far, which is then forgotten.
    mutating func take() -> Data {
        defer { samples = Data() }
        let rate = UInt32(Self.format.sampleRate)
        let width = UInt32(MemoryLayout<Int16>.size)
        var wav = Data("RIFF".utf8)
        wav.append(littleEndian: UInt32(36 + samples.count))
        wav.append(Data("WAVEfmt ".utf8))
        wav.append(littleEndian: UInt32(16))
        wav.append(littleEndian: UInt16(1))
        wav.append(littleEndian: UInt16(1))
        wav.append(littleEndian: rate)
        wav.append(littleEndian: rate * width)
        wav.append(littleEndian: UInt16(width))
        wav.append(littleEndian: UInt16(width * 8))
        wav.append(Data("data".utf8))
        wav.append(littleEndian: UInt32(samples.count))
        return wav + samples
    }
}

private extension Data {
    mutating func append(littleEndian value: some FixedWidthInteger) {
        Swift.withUnsafeBytes(of: value.littleEndian) { append(contentsOf: $0) }
    }
}
