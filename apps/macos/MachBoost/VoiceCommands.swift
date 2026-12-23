import Foundation

/// Words that steer a bot while it uses the Mac. They can halt it or let it go on with
/// what it was already allowed to do. No word starts a session or approves an action.
enum MacVoiceCommand: String, CaseIterable {
    case stop, pause, `continue`

    /// Only when nothing else was said, so "stop by the store" stays a message.
    init?(_ words: String) {
        self.init(rawValue: words.trimmingCharacters(in: .punctuationCharacters.union(.whitespacesAndNewlines)).lowercased())
    }

    /// Whether this did something. Without a session the words are an ordinary message.
    @MainActor
    func perform(on mac: MacControl) -> Bool {
        guard let session = mac.session else { return false }
        switch self {
        case .stop: mac.stop()
        case .pause: mac.pause()
        case .continue:
            // A bot that was not invited waits for a click, whatever is said near this Mac.
            guard session.pause == .person else { return false }
            mac.resume()
        }
        return true
    }

    /// Holds the bot as soon as a word sounds like it should, before the sentence is over.
    @MainActor
    static func holdEarly(_ words: String, on mac: MacControl) {
        switch MacVoiceCommand(words) {
        case .stop, .pause: mac.pause()
        case .continue, nil: break
        }
    }
}
