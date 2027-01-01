import Foundation

/// A coding agent that runs in Terminal and that `machboost launch` can start.
struct TerminalAgent: Identifiable, Equatable {
    /// What the command calls it.
    let id: String
    let title: String
    let subtitle: String
    let badge: String

    static let all = [
        TerminalAgent(id: "codex", title: "Codex CLI", subtitle: "OpenAI's coding agent", badge: "Verified"),
        TerminalAgent(id: "claude", title: "Claude Code", subtitle: "Anthropic's coding agent", badge: "Verified"),
        TerminalAgent(id: "opencode", title: "OpenCode", subtitle: "Open source coding agent", badge: "Verified"),
        TerminalAgent(id: "copilot", title: "Copilot CLI", subtitle: "GitHub's coding agent", badge: "Verified")
    ]

    /// The command that starts it on a saved device, or on this Mac if there is none.
    func command(device: String?, endpoint: URL) -> String {
        if let device { return "machboost launch \(id) --connection \(Self.quoted(device))" }
        let isUsual = endpoint.port == 11435 && ["127.0.0.1", "localhost"].contains(endpoint.host())
        return "machboost launch \(id)" + (isUsual ? "" : " --endpoint \(endpoint.absoluteString)")
    }

    /// A device chooses its own name, and the command is pasted into a shell.
    private static func quoted(_ name: String) -> String {
        "'" + name.filter { !$0.isNewline }.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }
}
