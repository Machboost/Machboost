import Foundation

enum CodingPermissionMode: String, CaseIterable, Identifiable, Sendable {
    case automatic
    case manual
    case acceptEdits
    case plan
    case bypass

    var id: String { rawValue }

    var title: String {
        switch self {
        case .automatic: "Auto"
        case .manual: "Manual"
        case .acceptEdits: "Accept edits"
        case .plan: "Plan"
        case .bypass: "Bypass permissions"
        }
    }

    var subtitle: String {
        switch self {
        case .automatic: "Approve small edits; ask before broader changes"
        case .manual: "Always ask before changing files"
        case .acceptEdits: "Automatically accept repository file edits"
        case .plan: "Inspect and propose changes without editing"
        case .bypass: "Approve every tool inside the selected repository"
        }
    }

    var icon: String {
        switch self {
        case .automatic: "wand.and.sparkles"
        case .manual: "hand.raised"
        case .acceptEdits: "checkmark.square"
        case .plan: "list.bullet.clipboard"
        case .bypass: "bolt.shield"
        }
    }

    /// What the model is told about this mode.
    var policy: String {
        let rule = switch self {
        case .plan: "This is a read-only planning session. Inspect the repository and propose a concrete plan. Do not claim that anything was changed."
        case .manual: "The user approves every change, command, and web page."
        case .automatic: "Small edits are approved automatically. The user approves everything else."
        case .acceptEdits: "File edits are approved automatically. The user approves commands and web pages."
        case .bypass: "Every tool is approved automatically."
        }
        return rule + " If an action is denied, explain what remains instead of requesting it again."
    }
}

enum CodingPermissionDecision: Equatable, Sendable {
    case allow
    case ask
    case deny(String)

    var isDenial: Bool {
        if case .deny = self { true } else { false }
    }
}

enum CodingPermissions {
    private static let smallEditLines = 80
    private static let smallEditCharacters = 8_000

    static func isDeniedInPlanMode(_ effect: CodingToolEffect) -> Bool {
        switch effect {
        case .edit, .command, .unknown: true
        case .read, .network: false
        }
    }

    static func decision(
        for prepared: PreparedToolCall,
        mode: CodingPermissionMode
    ) -> CodingPermissionDecision {
        if mode == .plan, isDeniedInPlanMode(prepared.effect) {
            return .deny("Plan mode does not allow changes or commands.")
        }
        if mode == .bypass { return .allow }
        guard !prepared.sensitive else { return .ask }
        switch (prepared.effect, mode) {
        case (.read, _), (.edit, .acceptEdits): return .allow
        case (.edit, .automatic): return isSmallEdit(prepared) ? .allow : .ask
        default: return .ask
        }
    }

    /// Judged by the change itself. New, replaced, and deleted files always ask.
    private static func isSmallEdit(_ prepared: PreparedToolCall) -> Bool {
        guard prepared.name == "replace_in_file" else { return false }
        let changed = prepared.description.split(separator: "\n").filter {
            ($0.hasPrefix("+") || $0.hasPrefix("-")) && !$0.hasPrefix("+++ ") && !$0.hasPrefix("--- ")
        }
        return changed.count <= smallEditLines
            && changed.reduce(0) { $0 + $1.count } <= smallEditCharacters
    }
}
