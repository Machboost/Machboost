import AVFoundation
import XCTest
@testable import MachBoost

@MainActor
final class VoiceInputTests: XCTestCase {
    private let microphone = FakeMicrophone()
    private let recognizer = FakeRecognizer()
    private var updates: [VoiceInput.Update] = []

    private func makeInput(
        pause: Duration = .milliseconds(150), patience: Duration = .milliseconds(300), longest: Duration = .seconds(20)
    ) -> VoiceInput {
        let recognizer = recognizer
        return VoiceInput(
            input: microphone,
            timing: .init(pause: pause, patience: patience, longest: longest, settling: .milliseconds(200)),
            recognizer: { recognizer }
        )
    }

    private func start(_ input: VoiceInput) async {
        input.start { self.updates.append($0) }
        await wait { input.phase != .starting }
    }

    func testWordsAppearWhileSpeakingAndSilenceEndsThem() async {
        let input = makeInput()
        await start(input)
        XCTAssertEqual(input.phase, .listening)
        recognizer.hear("open the")
        recognizer.hear("open the folder")
        await wait { !input.isActive }
        XCTAssertEqual(updates, [.words("open the"), .words("open the folder"), .finished("open the folder")])
        XCTAssertFalse(microphone.isOpen)
        XCTAssertNil(input.problem)
    }

    func testAHeldButtonOutlastsAPause() async throws {
        let input = makeInput(pause: .milliseconds(50))
        await start(input)
        input.isHeld = true
        recognizer.hear("one")
        try await Task.sleep(for: .milliseconds(300))
        XCTAssertEqual(input.phase, .listening)
        input.finish()
        await wait { !input.isActive }
        XCTAssertEqual(updates.last, .finished("one"))
    }

    func testCorrectedWordsArriveAfterTheMicrophoneCloses() async {
        let input = makeInput(pause: .seconds(5))
        recognizer.lastWords = "Semaphore."
        await start(input)
        recognizer.hear("semi four")
        await wait { !self.updates.isEmpty }
        input.finish()
        XCTAssertFalse(microphone.isOpen)
        await wait { !input.isActive }
        XCTAssertEqual(updates.last, .finished("Semaphore."))
    }

    func testARecognizerThatNeverFinishesDoesNotHang() async {
        let input = makeInput(pause: .seconds(5))
        recognizer.ignoresFinish = true
        await start(input)
        recognizer.hear("hello")
        await wait { !self.updates.isEmpty }
        input.finish()
        await wait { !input.isActive }
        XCTAssertEqual(updates.last, .finished("hello"))
    }

    func testSilenceSaysThatNothingWasHeard() async {
        let input = makeInput()
        await start(input)
        await wait { !input.isActive }
        XCTAssertEqual(input.problem, .heardNothing)
        XCTAssertEqual(updates, [.cancelled])
        XCTAssertFalse(microphone.isOpen)
    }

    func testAForgottenMicrophoneTurnsItselfOff() async {
        let input = makeInput(pause: .seconds(20), longest: .milliseconds(200))
        await start(input)
        recognizer.hear("on and on")
        await wait { !input.isActive }
        XCTAssertEqual(updates.last, .finished("on and on"))
    }

    func testRefusedPermissionOpensNothing() async {
        microphone.allowed = false
        let input = makeInput()
        input.start { self.updates.append($0) }
        await wait { !input.isActive }
        XCTAssertEqual(input.problem, .microphoneDenied)
        XCTAssertNotNil(input.problem?.settingsURL)
        XCTAssertEqual(microphone.opened, 0)
        XCTAssertFalse(recognizer.wasStarted)
    }

    func testAMissingOrBusyMicrophoneIsExplained() async {
        for problem in [VoiceProblem.noMicrophone, .microphoneUnavailable] {
            microphone.problem = problem
            let input = makeInput()
            input.start { self.updates.append($0) }
            await wait { !input.isActive }
            XCTAssertEqual(input.problem, problem)
            XCTAssertTrue(recognizer.wasCancelled)
        }
    }

    func testAnUnavailableLanguageNeverOpensTheMicrophone() async {
        recognizer.problem = .languageUnavailable("Klingon")
        let input = makeInput()
        input.start { self.updates.append($0) }
        await wait { !input.isActive }
        XCTAssertEqual(input.problem, .languageUnavailable("Klingon"))
        XCTAssertEqual(microphone.opened, 0)
    }

    func testLosingTheMicrophoneKeepsTheWordsButDoesNotFinishThem() async {
        let input = makeInput(pause: .seconds(5))
        await start(input)
        recognizer.hear("send it to")
        await wait { !self.updates.isEmpty }
        microphone.fail(.noMicrophone)
        XCTAssertEqual(updates.last, .interrupted, "A cut-off sentence must not be sent")
        XCTAssertEqual(input.problem, .noMicrophone)
        XCTAssertFalse(input.isActive)
    }

    func testCancellingIsImmediateAndLateWordsAreDropped() async throws {
        let input = makeInput()
        await start(input)
        recognizer.hear("never mind")
        await wait { !self.updates.isEmpty }
        input.cancel()
        XCTAssertFalse(input.isActive)
        XCTAssertFalse(microphone.isOpen)
        recognizer.hear("never mind this")
        try await Task.sleep(for: .milliseconds(50))
        XCTAssertEqual(updates, [.words("never mind"), .cancelled])
    }

    func testCancellingBeforeTheMicrophoneOpensKeepsItClosed() async throws {
        let input = makeInput()
        input.start { self.updates.append($0) }
        input.finish()
        try await Task.sleep(for: .milliseconds(100))
        XCTAssertEqual(microphone.opened, 0)
        XCTAssertEqual(updates, [.cancelled])
    }

    func testALargerModelCorrectsTheWordsWhenTheyEnd() async {
        let input = makeInput(pause: .seconds(5))
        let sent = Locked<[Data]>([])
        input.start(correct: { wav in
            sent.withLock { $0.append(wav) }
            return "from Priya and draft"
        }) { self.updates.append($0) }
        await wait { input.phase == .listening }
        microphone.play(seconds: 0.5)
        recognizer.hear("from pre-draft")
        await wait { !self.updates.isEmpty }
        input.finish()
        await wait { !input.isActive }
        XCTAssertEqual(updates, [
            .words("from pre-draft"), .words("from Priya and draft"), .finished("from Priya and draft"),
        ])
        let wav = sent.withLock { $0.first } ?? Data()
        XCTAssertEqual(String(decoding: wav.prefix(4), as: UTF8.self), "RIFF")
        XCTAssertEqual(Double(wav.count - 44) / 32_000, 0.5, accuracy: 0.02)
    }

    func testWordsStandWhenTheLargerModelFailsOrIsSlow() async {
        struct Failure: Error {}
        let slow: VoiceCorrection.Transcribe = { _ in try await Task.sleep(for: .seconds(30)); return "late" }
        for correct in [{ @Sendable _ in throw Failure() }, slow] {
            updates = []
            let input = makeInput(pause: .seconds(5))
            input.start(correct: correct) { self.updates.append($0) }
            await wait { input.phase == .listening }
            recognizer.hear("good enough")
            await wait { !self.updates.isEmpty }
            input.finish()
            await wait { !input.isActive }
            XCTAssertEqual(updates.last, .finished("good enough"))
        }
    }

    func testNoiseIsNotGivenToTheLargerModel() async {
        let input = makeInput()
        let asked = Locked(false)
        input.start(correct: { _ in asked.withLock { $0 = true }; return "Thank you." }) { self.updates.append($0) }
        await wait { input.phase == .listening }
        microphone.play(seconds: 0.5)
        input.finish()
        await wait { !input.isActive }
        XCTAssertFalse(asked.withLock { $0 })
        XCTAssertEqual(updates, [.finished("")])
    }

    private func wait(_ condition: () -> Bool, line: UInt = #line) async {
        for _ in 0 ..< 400 where !condition() { try? await Task.sleep(for: .milliseconds(10)) }
        XCTAssertTrue(condition(), line: line)
    }
}

final class SpokenDraftTests: XCTestCase {
    func testWordsFollowWhatWasTyped() {
        var draft = SpokenDraft("Hi")
        XCTAssertEqual(draft.adding("the", to: "Hi"), "Hi the")
        XCTAssertEqual(draft.adding("there you", to: "Hi the"), "Hi there you")
        XCTAssertEqual(draft.removed(from: "Hi there you"), "Hi")
        var empty = SpokenDraft("")
        XCTAssertEqual(empty.adding(" Hello.", to: ""), "Hello.")
    }

    func testTypingWins() {
        var draft = SpokenDraft("")
        XCTAssertEqual(draft.adding("open the", to: ""), "open the")
        XCTAssertTrue(draft.wasEdited("open that"))
        XCTAssertNil(draft.adding("open the door", to: "open that"))
        XCTAssertEqual(draft.removed(from: "open that"), "open that")
    }
}

final class VoicePressTests: XCTestCase {
    private let start = Date(timeIntervalSince1970: 0)

    func testAClickStartsAndTheNextOneStops() {
        var press = VoicePress()
        XCTAssertEqual(press.down(isActive: false, at: start), .start)
        XCTAssertNil(press.up(at: start + 0.1))
        XCTAssertNil(press.clicked(isActive: true, at: start + 0.1))
        XCTAssertNil(press.down(isActive: true, at: start + 3))
        XCTAssertNil(press.up(at: start + 3.1))
        XCTAssertEqual(press.clicked(isActive: true, at: start + 3.1), .finish)
    }

    func testAHoldLastsWhilePressed() {
        var press = VoicePress()
        XCTAssertEqual(press.down(isActive: false, at: start), .start)
        XCTAssertEqual(press.up(at: start + 2), .finish)
        XCTAssertNil(press.clicked(isActive: true, at: start + 2))
    }

    func testAKeyOrVoiceOverHasNoPress() {
        var press = VoicePress()
        XCTAssertEqual(press.clicked(isActive: false, at: start), .start)
        XCTAssertEqual(press.clicked(isActive: true, at: start + 1), .finish)
    }
}

@MainActor
final class ReplySpeakerTests: XCTestCase {
    private let voice = FakeVoice()
    private var isAllowed = true
    private lazy var speaker = ReplySpeaker(voice: voice, isAllowed: { self.isAllowed })

    func testSentencesAreSaidAsTheyComplete() {
        speaker.update(reply: "a", text: "It is three. The ot")
        XCTAssertEqual(voice.said, ["It is three."])
        speaker.update(reply: "a", text: "It is three. The other is 4.5 percent. An")
        XCTAssertEqual(voice.said, ["It is three.", "The other is 4.5 percent."])
        speaker.update(reply: "a", text: "It is three. The other is 4.5 percent. And done")
        speaker.finish()
        XCTAssertEqual(voice.said.last, "And done")
        XCTAssertTrue(speaker.isSpeaking)
        voice.onSilence?()
        XCTAssertFalse(speaker.isSpeaking)
    }

    func testStoppingSilencesTheRestOfThisReplyOnly() {
        speaker.update(reply: "a", text: "One. Two. ")
        speaker.stop()
        XCTAssertEqual(voice.stops, 1)
        XCTAssertFalse(speaker.isSpeaking)
        speaker.update(reply: "a", text: "One. Two. Three. ")
        speaker.update(reply: "a", part: 1, text: "After a tool. ")
        speaker.finish()
        XCTAssertEqual(voice.said, ["One.", "Two."])
        speaker.update(reply: "b", text: "Four. ")
        XCTAssertEqual(voice.said.last, "Four.")
    }

    func testNothingIsSaidWhenOffOrWhileSomeoneTalks() {
        isAllowed = false
        speaker.update(reply: "a", text: "Secret. ")
        isAllowed = true
        speaker.update(reply: "a", text: "Secret. More. ")
        speaker.finish()
        XCTAssertEqual(voice.said, [])
    }

    func testPartsOfABotsReplyFollowEachOther() {
        speaker.update(reply: "run", part: 0, text: "Let me look")
        speaker.update(reply: "run", part: 1, text: "")
        speaker.update(reply: "run", part: 2, text: "\n\nFound it. ")
        speaker.finish()
        XCTAssertEqual(voice.said, ["Let me look", "Found it."])
    }

    func testTheEndOfAReplyIsNotSaidTwice() {
        let live = ReplyReader.Reply(id: "r", part: 2, text: "\nFound it. Two are")
        XCTAssertEqual(live.ending(with: "Found it. Two are late.").part, 2)
        XCTAssertEqual(live.ending(with: "Something else.").part, 3)
        speaker.update(reply: "r", part: 2, text: live.text)
        speaker.update(reply: "r", part: 2, text: "Found it. Two are late.")
        speaker.finish()
        XCTAssertEqual(voice.said, ["Found it.", "Two are late."])
    }

    func testTheSystemVoiceReportsSilenceOnceItsQueueEnds() async throws {
        let voice = SystemSpeechVoice(volume: 0) { "" }
        var silences = 0
        voice.onSilence = { silences += 1 }
        voice.say("One.")
        voice.say("Two.")
        voice.stop()
        voice.say("Three.")
        for _ in 0 ..< 50 where silences == 0 { try await Task.sleep(for: .milliseconds(100)) }
        XCTAssertEqual(silences, 1)
        try await Task.sleep(for: .milliseconds(300))
        XCTAssertEqual(silences, 1)
    }

    func testMarkdownSoundsLikeSpeech() {
        var sentences = SpokenSentences()
        let text = """
        ## Result
        Use **mutex** and `lock()` from [the docs](https://example.com/a?b=c). See https://example.com now.
        ```swift
        let a = 1. + 2
        ```
        - First item
        | A | B |
        |---|---|
        """
        XCTAssertEqual(sentences.take(from: text, isFinal: true), [
            "Result", "Use mutex and lock() from the docs.", "See link now.", "Code block.", "First item", ", A, B,",
        ])
    }

    func testCodeWaitsForItsEndAndIsNeverReadOut() {
        var sentences = SpokenSentences()
        XCTAssertEqual(sentences.take(from: "Here:\n``", isFinal: false), ["Here:"])
        XCTAssertEqual(sentences.take(from: "Here:\n```\nrm -rf x. \n", isFinal: false), [])
        XCTAssertEqual(sentences.take(from: "Here:\n```\nrm -rf x. \n```\nDone. ", isFinal: false), ["Code block.", "Done."])
    }

    func testLanguagesWithoutSpacesAndLongRepliesKeepUp() {
        var sentences = SpokenSentences()
        XCTAssertEqual(sentences.take(from: "你好。再见", isFinal: false), ["你好。"])
        var long = SpokenSentences()
        let text = String(repeating: "A short sentence here. ", count: 2_000)
        let started = Date.now
        XCTAssertEqual(long.take(from: text, isFinal: true).count, 2_000)
        XCTAssertLessThan(Date.now.timeIntervalSince(started), 5)
    }
}

@MainActor
private final class FakeMicrophone: AudioInput {
    var allowed = true
    var problem: VoiceProblem?
    private(set) var opened = 0
    private(set) var isOpen = false
    private var failed: ((VoiceProblem) -> Void)?
    private var receive: ((AVAudioPCMBuffer) -> Void)?

    func isAllowed() async -> Bool { allowed }

    func start(
        receive: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
        failed: @escaping @MainActor (VoiceProblem) -> Void
    ) throws {
        if let problem { throw problem }
        opened += 1
        isOpen = true
        self.failed = failed
        self.receive = receive
    }

    func play(seconds: Double) {
        let format = AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 1)!
        let frames = AVAudioFrameCount(4_800)
        for _ in 0 ..< Int((seconds * 10).rounded()) {
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames)!
            buffer.frameLength = frames
            receive?(buffer)
        }
    }

    func stop() { isOpen = false }
    func fail(_ problem: VoiceProblem) { failed?(problem) }
}

private final class FakeRecognizer: SpeechRecognizing, @unchecked Sendable {
    var problem: VoiceProblem?
    var lastWords: String?
    var ignoresFinish = false
    private(set) var wasStarted = false
    private(set) var wasCancelled = false
    private var output: AsyncThrowingStream<String, Error>.Continuation?

    func start() async throws -> AsyncThrowingStream<String, Error> {
        wasStarted = true
        if let problem { throw problem }
        let (words, output) = AsyncThrowingStream<String, Error>.makeStream()
        self.output = output
        return words
    }

    func append(_ buffer: AVAudioPCMBuffer) {}
    func hear(_ text: String) { output?.yield(text) }

    func finish() {
        guard !ignoresFinish else { return }
        if let lastWords { output?.yield(lastWords) }
        output?.finish()
    }

    func cancel() {
        wasCancelled = true
        output?.finish()
    }
}

@MainActor
private final class FakeVoice: SpeechVoice {
    var onSilence: (() -> Void)?
    private(set) var said: [String] = []
    private(set) var stops = 0
    func say(_ sentence: String) { said.append(sentence) }
    func stop() { stops += 1 }
}
