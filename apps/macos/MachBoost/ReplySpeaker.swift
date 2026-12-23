import AppKit
import AVFoundation
import Observation

/// Says sentences one after another.
@MainActor
protocol SpeechVoice: AnyObject {
    /// Called when everything that was queued has been said.
    var onSilence: (() -> Void)? { get set }
    func say(_ sentence: String)
    /// Stops in the middle of a word and forgets the rest.
    func stop()
}

/// The voices that come with macOS. They work offline and need no download.
@MainActor
final class SystemSpeechVoice: NSObject, SpeechVoice {
    var onSilence: (() -> Void)?
    private let synthesizer = AVSpeechSynthesizer()
    private let volume: Float
    private let voiceID: () -> String
    /// Sentences not finished yet. The synthesizer still says it is speaking when the last one ends.
    private var waiting: Set<Int> = []
    private var count = 0

    init(volume: Float = 1, voiceID: @escaping () -> String) {
        self.volume = volume
        self.voiceID = voiceID
        super.init()
        synthesizer.delegate = self
    }

    func say(_ sentence: String) {
        let utterance = NumberedUtterance(string: sentence)
        count += 1
        utterance.number = count
        waiting.insert(count)
        utterance.voice = AVSpeechSynthesisVoice(identifier: voiceID())
        utterance.volume = volume
        synthesizer.speak(utterance)
    }

    func stop() {
        waiting = []
        synthesizer.stopSpeaking(at: .immediate)
    }

    /// Voices for the Mac's language, best first, without the joke voices.
    static func choices(language: String = Locale.preferredLanguages.first ?? "en") -> [AVSpeechSynthesisVoice] {
        let code = Locale(identifier: language).language.languageCode?.identifier ?? "en"
        return AVSpeechSynthesisVoice.speechVoices()
            .filter { $0.language.hasPrefix(code) && !$0.voiceTraits.contains(.isNoveltyVoice) }
            .sorted { ($0.quality.rawValue, $1.name) > ($1.quality.rawValue, $0.name) }
    }
}

extension SystemSpeechVoice: AVSpeechSynthesizerDelegate {
    nonisolated func speechSynthesizer(_: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        guard let number = (utterance as? NumberedUtterance)?.number else { return }
        Task { @MainActor in
            // Stopped sentences are reported as finished too, sometimes after new ones began.
            if waiting.remove(number) != nil, waiting.isEmpty { onSilence?() }
        }
    }
}

private final class NumberedUtterance: AVSpeechUtterance, @unchecked Sendable {
    var number = 0
}

/// Reads a reply aloud while it is being written, and goes quiet the moment its
/// listener does something else.
@MainActor
@Observable
final class ReplySpeaker {
    private(set) var isSpeaking = false {
        didSet { if isSpeaking != oldValue { watchKeys() } }
    }

    @ObservationIgnored private let voice: any SpeechVoice
    @ObservationIgnored private let isAllowed: () -> Bool
    @ObservationIgnored private var replyID: String?
    @ObservationIgnored private var part = 0
    @ObservationIgnored private var text = ""
    @ObservationIgnored private var sentences = SpokenSentences()
    @ObservationIgnored private var silencedID: String?
    @ObservationIgnored private var keyMonitor: Any?

    init(voice: any SpeechVoice, isAllowed: @escaping () -> Bool) {
        self.voice = voice
        self.isAllowed = isAllowed
        voice.onSilence = { [weak self] in self?.isSpeaking = false }
    }

    /// The whole reply so far. Sentences are said once they are complete.
    func update(reply id: String, part: Int = 0, text: String) {
        guard id != silencedID else { return }
        guard isAllowed() else {
            // Starting to read in the middle would make no sense later.
            silencedID = id
            return
        }
        if id != replyID || part != self.part {
            finish()
            replyID = id
            self.part = part
            sentences = SpokenSentences()
        }
        self.text = String(text.trimmingPrefix(while: \.isWhitespace))
        say(sentences.take(from: self.text, isFinal: false))
    }

    /// Say what is left of the reply.
    func finish() {
        guard replyID != nil else { return }
        say(sentences.take(from: text, isFinal: true))
        replyID = nil
        text = ""
    }

    /// Something short to judge the voice by, even while replies are not read.
    func sample(_ sentence: String) {
        stop()
        say([sentence])
    }

    /// Go quiet now, and stay quiet for the rest of this reply.
    func stop() {
        if let replyID { silencedID = replyID }
        replyID = nil
        text = ""
        voice.stop()
        isSpeaking = false
    }

    private func say(_ sentences: [String]) {
        for sentence in sentences {
            isSpeaking = true
            voice.say(sentence)
        }
    }

    /// Any key means the listener has moved on. The key still does what it always does.
    private func watchKeys() {
        if isSpeaking {
            keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
                MainActor.assumeIsolated { self?.stop() }
                return event
            }
        } else if let keyMonitor {
            NSEvent.removeMonitor(keyMonitor)
            self.keyMonitor = nil
        }
    }
}

/// Splits growing text into sentences that sound right when spoken.
struct SpokenSentences {
    private static let fence = "```"
    private static let codeNote = "Code block."
    private static let endings: Set<Character> = [".", "!", "?", "…", ":", ";"]
    /// These languages put no space after a sentence.
    private static let wideEndings: Set<Character> = ["。", "！", "？"]

    private var taken = ""

    mutating func take(from text: String, isFinal: Bool) -> [String] {
        // A reply can be tidied up when it ends. What was said is not said again.
        var rest = text.hasPrefix(taken) ? text.dropFirst(taken.count) : text.dropFirst(min(taken.count, text.count))
        var sentences: [String] = []
        while let (sentence, length) = Self.next(in: rest, isFinal: isFinal) {
            let spoken = Self.spoken(sentence)
            if spoken.contains(where: { $0.isLetter || $0.isNumber }) { sentences.append(spoken) }
            rest = rest.dropFirst(length)
        }
        taken = String(text.dropLast(rest.count))
        return sentences
    }

    /// The next complete piece and how many characters it uses up.
    private static func next(in text: Substring, isFinal: Bool) -> (String, Int)? {
        guard !text.isEmpty else { return nil }
        if text.hasPrefix(fence) {
            if let end = text.dropFirst(fence.count).range(of: fence) {
                return (codeNote, text.distance(from: text.startIndex, to: end.upperBound))
            }
            return isFinal ? (codeNote, text.count) : nil
        }
        // The rest of a fence may still be on its way.
        if !isFinal, text.count < fence.count, text.allSatisfy({ $0 == "`" }) { return nil }
        var index = text.startIndex
        while index < text.endIndex {
            let character = text[index]
            let after = text.index(after: index)
            if character.isNewline || wideEndings.contains(character) {
                return (String(text[..<after]), text.distance(from: text.startIndex, to: after))
            }
            if endings.contains(character), after < text.endIndex, text[after].isWhitespace {
                return (String(text[..<after]), text.distance(from: text.startIndex, to: after))
            }
            index = after
        }
        return isFinal ? (String(text), text.count) : nil
    }

    /// Text without the marks that only make sense on a screen.
    static func spoken(_ text: String) -> String {
        var text = text
        for (pattern, replacement) in marks {
            text = text.replacingOccurrences(of: pattern, with: replacement, options: .regularExpression)
        }
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static let marks = [
        (#"!?\[([^\]]*)\]\([^)]*\)"#, "$1"),
        (#"https?://\S+"#, "link"),
        (#"^\s*(#{1,6}|>|[-*+])\s+"#, ""),
        (#"[*_]{1,3}(?=\S)|(?<=\S)[*_]{1,3}(?=\W|$)"#, ""),
        (#"`"#, ""),
        (#"\s*\|\s*"#, ", "),
    ]
}
