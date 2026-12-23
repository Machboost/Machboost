import MachBoostDaemonClient
import SwiftUI

/// How a bot looks right now.
enum BotMood: Equatable {
    case calm, thinking, asking, asleep, stuck

    init(_ presence: BotPresence) {
        switch presence {
        case .ready: self = .calm
        case .working: self = .thinking
        case .needsAnswer: self = .asking
        case .paused: self = .asleep
        case .problem: self = .stuck
        }
    }
}

/// A small character drawn from a bot's name, so the same bot always looks the same.
struct BotFace: View {
    private struct Coat {
        let top: UInt32
        let bottom: UInt32
    }

    private static let coats = [
        Coat(top: 0x4ADE80, bottom: 0x15803D), Coat(top: 0xFDBA5C, bottom: 0xE0651B),
        Coat(top: 0x7DB8FF, bottom: 0x2A62D8), Coat(top: 0xC4A3FF, bottom: 0x7A43DB),
        Coat(top: 0xFF9FB2, bottom: 0xD93A63), Coat(top: 0x5EE0D0, bottom: 0x0E8478),
        Coat(top: 0xFFE07A, bottom: 0xD79A0B), Coat(top: 0xA9B8B1, bottom: 0x4A5F56),
    ]
    private static let glances: [CGFloat] = [-1, -1, 0, 1, 1, 0]
    private static let glanceSeconds = 0.42
    private static let eyeColor = AppStyle.adaptive(light: 0x07130E, dark: 0x07130E)

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let name: String
    var size: CGFloat = 32
    var mood = BotMood.calm
    /// The main bot always wears the logo's green, whatever it is called.
    var isMain = false

    var body: some View {
        ZStack {
            Circle().fill(LinearGradient(
                colors: [color(coat.top), color(coat.bottom)], startPoint: .topLeading, endPoint: .bottomTrailing
            ))
            // A soft light from above keeps the shape round at small sizes.
            Circle()
                .strokeBorder(.white.opacity(0.28), lineWidth: max(1, size * 0.03))
                .mask(LinearGradient(colors: [.white, .clear], startPoint: .top, endPoint: .center))
            if mood == .thinking, !reduceMotion {
                TimelineView(.periodic(from: .now, by: Self.glanceSeconds)) { context in
                    let step = Int(context.date.timeIntervalSinceReferenceDate / Self.glanceSeconds)
                    let glance = Self.glances[step % Self.glances.count]
                    eyes
                        .offset(x: glance * size * 0.09, y: -size * 0.03)
                        .animation(.snappy(duration: 0.22), value: glance)
                }
            } else {
                eyes
            }
        }
        .frame(width: size, height: size)
        .saturation(mood == .asleep ? 0.35 : 1)
        .accessibilityHidden(true)
    }

    private var eyes: some View {
        HStack(spacing: size * (isWide ? 0.2 : 0.14)) {
            eye(isLeft: true)
            eye(isLeft: false)
        }
    }

    @ViewBuilder
    private func eye(isLeft: Bool) -> some View {
        let width = size * (mood == .asking ? 0.17 : 0.13)
        let height = size * openness(isLeft: isLeft)
        Capsule()
            .fill(Self.eyeColor)
            .frame(width: mood == .asleep ? size * 0.18 : width, height: height)
            .overlay(alignment: .top) {
                if height > size * 0.12 {
                    Circle().fill(.white.opacity(0.85))
                        .frame(width: width * 0.42, height: width * 0.42)
                        .offset(x: width * 0.12, y: height * 0.14)
                }
            }
    }

    private func openness(isLeft: Bool) -> CGFloat {
        switch mood {
        case .asleep: 0.04
        case .asking: 0.28
        case .stuck: isLeft ? 0.07 : 0.2
        case .calm, .thinking: isTall ? 0.27 : 0.17
        }
    }

    /// The color people know a bot by, for places that have no room for its face.
    static func color(name: String, isMain: Bool) -> Color {
        let face = BotFace(name: name, isMain: isMain)
        return face.color(face.coat.bottom)
    }

    // FNV-1a, folded: stable across launches, unlike a hash value, and well spread.
    private var seed: Int {
        let hash = name.lowercased().utf8.reduce(UInt32(2_166_136_261)) { ($0 ^ UInt32($1)) &* 16_777_619 }
        return Int((hash >> 16) ^ (hash & 0xFFFF))
    }
    private var coat: Coat { isMain ? Self.coats[0] : Self.coats[1 + seed % (Self.coats.count - 1)] }
    private var isTall: Bool { (seed / 8).isMultiple(of: 2) }
    private var isWide: Bool { (seed / 16).isMultiple(of: 2) }

    private func color(_ value: UInt32) -> Color { AppStyle.adaptive(light: value, dark: value) }
}

/// A bot's face, with a dot for its status where there is no room for words.
struct BotAvatar: View {
    let bot: BotSummary
    var size: CGFloat = 28
    var mood: BotMood?
    var status: Color? = nil

    var body: some View {
        BotFace(
            name: bot.name, size: size,
            mood: mood ?? BotMood(BotPresence(bot: bot, isPaused: false)), isMain: bot.lead == true
        )
            .overlay(alignment: .bottomTrailing) {
                if let status {
                    Circle()
                        .fill(status)
                        .frame(width: size * 0.26, height: size * 0.26)
                        .padding(2)
                        .background(AppStyle.sidebar, in: Circle())
                        .offset(x: 2, y: 2)
                }
            }
    }
}
