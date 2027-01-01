import Foundation

enum ReasoningLevel: String, CaseIterable, Identifiable {
    case off, low, medium, high

    var id: String { rawValue }

    var title: String {
        switch self {
        case .off: "Off"
        case .low: "Low"
        case .medium: "Medium"
        case .high: "High"
        }
    }
}

struct ReasoningOptions {
    let levels: [ReasoningLevel]

    init(supportsReasoning: Bool, requiresReasoning: Bool) {
        levels = supportsReasoning
            ? ReasoningLevel.allCases.filter { !requiresReasoning || $0 != .off }
            : []
    }

    /// Thinking makes every answer wait, so it starts off wherever the model allows that.
    var defaultLevel: ReasoningLevel? { [.off, .low].first(where: levels.contains) ?? levels.first }
    var isAvailable: Bool { !levels.isEmpty }

    func selection(_ storedValue: String) -> ReasoningLevel? {
        guard let level = ReasoningLevel(rawValue: storedValue), levels.contains(level) else {
            return defaultLevel
        }
        return level
    }

    func strength(_ storedValue: String) -> String? {
        guard let level = selection(storedValue), level != .off else { return nil }
        return level.rawValue
    }
}
