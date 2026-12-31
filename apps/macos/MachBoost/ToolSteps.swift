import SwiftUI

/// A part of an answer as it is shown: thinking, words, or work with tools.
enum AnswerPart: Identifiable {
    case reasoning(AssistantTimelineEntry)
    case words(AssistantTimelineEntry)
    case steps(id: UUID, [CodingToolActivity])

    var id: UUID {
        switch self {
        case let .reasoning(entry), let .words(entry): entry.id
        case let .steps(id, _): id
        }
    }

    /// Work that nothing was said in between belongs together, however many rounds it took.
    static func parts(_ timeline: [AssistantTimelineEntry], showsReasoning: Bool) -> [AnswerPart] {
        var parts: [AnswerPart] = []
        for entry in timeline {
            switch entry.kind {
            case .reasoning:
                if showsReasoning, !entry.text.isEmpty { parts.append(.reasoning(entry)) }
            case .content:
                if !CodingWorkspace.visibleAssistantText(entry.text).isEmpty { parts.append(.words(entry)) }
            case .tools:
                guard !entry.activities.isEmpty else { continue }
                if case let .steps(id, earlier) = parts.last {
                    parts[parts.count - 1] = .steps(id: id, earlier + entry.activities)
                } else {
                    parts.append(.steps(id: entry.id, entry.activities))
                }
            }
        }
        return parts
    }
}

enum ToolStepSummary {
    /// Several steps in a few words, such as "Read 3 files, ran a command".
    static func text(_ names: [String]) -> String {
        var order: [Kind] = []
        var counts: [Kind: Int] = [:]
        for kind in names.map(Kind.init(tool:)) {
            if counts[kind] == nil { order.append(kind) }
            counts[kind, default: 0] += 1
        }
        let words = order.map { $0.words(counts[$0] ?? 0) }.joined(separator: ", ")
        return words.prefix(1).uppercased() + words.dropFirst()
    }

    private enum Kind: Hashable {
        case read, listed, searched, edited, ran, browsed, opened, used

        init(tool: String) {
            self = switch tool {
            case "read_file": .read
            case "list_files", "git_diff": .listed
            case "search_code", "search_repository", "search_mcp_tools": .searched
            case "replace_in_file", "create_file", "write_file", "apply_patch", "delete_file": .edited
            case "run_command", "background_command": .ran
            case "web_search": .browsed
            case "read_web_page": .opened
            default: .used
            }
        }

        func words(_ count: Int) -> String {
            switch self {
            case .read: count == 1 ? "read a file" : "read \(count) files"
            case .listed: "looked around"
            case .searched: count == 1 ? "searched" : "searched \(count) times"
            case .edited: count == 1 ? "edited a file" : "made \(count) edits"
            case .ran: count == 1 ? "ran a command" : "ran \(count) commands"
            case .browsed: count == 1 ? "searched the web" : "searched the web \(count) times"
            case .opened: count == 1 ? "read a web page" : "read \(count) web pages"
            case .used: count == 1 ? "used a tool" : "used \(count) tools"
            }
        }
    }
}

/// Work with tools, in lines that stay out of the way of the answer.
struct ToolSteps<Details: View>: View {
    /// Fewer steps are shown as they are.
    private static var foldedFrom: Int { 3 }

    let activities: [CodingToolActivity]
    /// Whether more steps may still come.
    let isLive: Bool
    let title: (CodingToolActivity) -> String
    @ViewBuilder let details: (CodingToolActivity) -> Details
    @State private var isUnfolded = false
    @State private var expanded: Set<String> = []

    private var canFold: Bool { !isLive && activities.count >= Self.foldedFrom }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if canFold {
                line(
                    ToolStepSummary.text(activities.map(\.call.function.name)),
                    state: problems.isEmpty ? .succeeded : .failed,
                    note: problems.isEmpty ? "" : problems.count == 1 ? "1 problem" : "\(problems.count) problems",
                    isExpanded: isUnfolded
                ) { isUnfolded.toggle() }
                .accessibilityIdentifier("tool-steps")
            }
            if !canFold || isUnfolded {
                VStack(alignment: .leading, spacing: 0) {
                    ForEach(activities) { activity in step(activity) }
                }
                .padding(.leading, canFold ? 12 : 0)
                .overlay(alignment: .leading) {
                    if canFold { Rectangle().fill(AppStyle.line).frame(width: 1).padding(.vertical, 4) }
                }
            }
        }
    }

    private var problems: [CodingToolActivity] { activities.filter { $0.state == .failed || $0.state == .denied } }

    private func step(_ activity: CodingToolActivity) -> some View {
        let isExpanded = expanded.contains(activity.id)
        return VStack(alignment: .leading, spacing: 0) {
            line(title(activity), state: activity.state, note: Self.note(activity.state), isExpanded: isExpanded) {
                expanded.formSymmetricDifference([activity.id])
            }
            if isExpanded {
                details(activity)
                    .padding(12)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(AppStyle.inset.opacity(0.7), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .padding(.vertical, 4)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("tool-call-\(activity.call.function.name)")
    }

    private func line(
        _ text: String, state: CodingToolState, note: String, isExpanded: Bool, toggle: @escaping () -> Void
    ) -> some View {
        Button { withAnimation(.easeOut(duration: 0.14), toggle) } label: {
            HStack(spacing: 7) {
                if state == .running || state == .queued { ProgressView().controlSize(.mini) }
                Text(text)
                    .lineLimit(1)
                    .truncationMode(.middle)
                if !note.isEmpty { Text(note).foregroundStyle(state == .failed || state == .denied ? AppStyle.amber : AppStyle.inkFaint) }
                Image(systemName: "chevron.right")
                    .font(.system(size: 8.5, weight: .semibold))
                    .foregroundStyle(AppStyle.inkFaint)
                    .rotationEffect(.degrees(isExpanded ? 90 : 0))
                    .accessibilityHidden(true)
            }
            .font(.system(size: 13.5))
            .contentShape(Rectangle())
        }
        .buttonStyle(QuietLineStyle())
        .frame(minHeight: 28)
        .accessibilityValue(isExpanded ? "Expanded" : "Collapsed")
    }

    private static func note(_ state: CodingToolState) -> String {
        switch state {
        case .denied: "Denied"
        case .failed: "Failed"
        case .requested, .queued, .running, .succeeded: ""
        }
    }
}

/// A muted line that comes forward when someone points at it.
struct QuietLineStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View { Line(configuration: configuration) }

    private struct Line: View {
        let configuration: ButtonStyle.Configuration
        @State private var isHovered = false

        var body: some View {
            configuration.label
                .foregroundStyle(isHovered ? AppStyle.ink : AppStyle.inkMuted)
                .opacity(configuration.isPressed ? 0.7 : 1)
                .onHover { isHovered = $0 }
                .animation(.easeOut(duration: 0.1), value: isHovered)
        }
    }
}
