import AVFoundation

/// Where audio comes from.
@MainActor
protocol AudioInput: AnyObject {
    /// Asks for permission the first time.
    func isAllowed() async -> Bool
    /// `receive` runs on the audio thread. `failed` reports audio that stopped by itself.
    func start(
        receive: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
        failed: @escaping @MainActor (VoiceProblem) -> Void
    ) throws
    func stop()
}

/// The Mac's current microphone. It is opened when someone starts to talk and closed
/// when they stop. Audio goes straight to the recognizer and is never stored.
@MainActor
final class Microphone: AudioInput {
    private static let bufferFrames: AVAudioFrameCount = 2_048
    /// A device that keeps failing must not be reopened forever.
    private static let maximumRestarts = 5

    private var engine: AVAudioEngine?
    private var restarts = 0
    private var changes: (any NSObjectProtocol)?

    func isAllowed() async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: true
        case .notDetermined: await AVCaptureDevice.requestAccess(for: .audio)
        default: false
        }
    }

    func start(
        receive: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
        failed: @escaping @MainActor (VoiceProblem) -> Void
    ) throws {
        stop()
        restarts = 0
        try open(receive: receive, failed: failed)
    }

    private func open(
        receive: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
        failed: @escaping @MainActor (VoiceProblem) -> Void
    ) throws {
        guard AVCaptureDevice.default(for: .audio) != nil else { throw VoiceProblem.noMicrophone }
        // An engine keeps the format of the device it first saw, so each start gets a new one.
        let engine = AVAudioEngine()
        let format = engine.inputNode.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else { throw VoiceProblem.noMicrophone }
        engine.inputNode.installTap(
            onBus: 0, bufferSize: Self.bufferFrames, format: nil, block: Self.tap(receive)
        )
        engine.prepare()
        do {
            try engine.start()
        } catch {
            engine.inputNode.removeTap(onBus: 0)
            throw VoiceProblem.microphoneUnavailable
        }
        self.engine = engine
        changes = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                // The engine stops itself when headphones are plugged in or removed.
                guard let self, self.engine?.isRunning == false else { return }
                self.stop()
                self.restarts += 1
                do {
                    guard self.restarts <= Self.maximumRestarts else { throw VoiceProblem.microphoneUnavailable }
                    try self.open(receive: receive, failed: failed)
                } catch {
                    failed(error as? VoiceProblem ?? .microphoneUnavailable)
                }
            }
        }
    }

    func stop() {
        if let changes { NotificationCenter.default.removeObserver(changes) }
        changes = nil
        engine?.inputNode.removeTap(onBus: 0)
        engine?.stop()
        engine = nil
    }

    /// Made outside the main actor, because the audio thread runs it.
    private nonisolated static func tap(
        _ receive: @escaping @Sendable (AVAudioPCMBuffer) -> Void
    ) -> AVAudioNodeTapBlock {
        { buffer, _ in receive(buffer) }
    }
}

extension AVAudioPCMBuffer {
    /// How loud this is, from 0 to 1, for a meter.
    var loudness: Double {
        guard let samples = floatChannelData?[0], frameLength > 0 else { return 0 }
        var sum: Float = 0
        for index in 0 ..< Int(frameLength) { sum += samples[index * stride] * samples[index * stride] }
        let decibels = 10 * log10(Double(sum) / Double(frameLength) + 1e-10)
        // Quiet rooms sit near -50 dB and close speech near -10 dB.
        return min(1, max(0, (decibels + 50) / 40))
    }
}
