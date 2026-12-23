import Foundation

/// Notices a model that repeats itself without end, as `machboost/repetition.py` does.
/// Nothing else stops it when no output limit is set.
struct RepetitionGuard {
    private static let window = 4_000
    private static let minimumRepeatedBytes = 1_200
    private static let minimumRepeats = 6
    private static let checkInterval = 400

    private var tail: [UInt8] = []
    private var unchecked = 0

    /// Feed it text as it arrives. It reports once the end is one block over and over.
    mutating func feed(_ text: String) -> Bool {
        tail.append(contentsOf: text.utf8)
        if tail.count > Self.window { tail.removeFirst(tail.count - Self.window) }
        unchecked += text.utf8.count
        guard unchecked >= Self.checkInterval else { return false }
        unchecked = 0
        return Self.isLooping(tail)
    }

    static func isLooping(_ bytes: [UInt8]) -> Bool {
        guard bytes.count >= minimumRepeatedBytes else { return false }
        for period in 1 ... bytes.count / minimumRepeats {
            let span = max(minimumRepeatedBytes, period * minimumRepeats)
            guard span <= bytes.count else { continue }
            let start = bytes.count - span
            guard (start ..< bytes.count - period).allSatisfy({ bytes[$0] == bytes[$0 + period] }) else {
                continue
            }
            // A table border or a run of spaces is not a loop.
            let block = String(decoding: bytes[start ..< start + period], as: UTF8.self)
            return Set(block.split(whereSeparator: \.isWhitespace)).count > 1
        }
        return false
    }
}
