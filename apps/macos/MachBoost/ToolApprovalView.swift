import MachBoostDaemonClient
import SwiftUI

/// One question about a tool, with everything the answer covers.
struct ToolApproval: Identifiable, Equatable {
    let id = UUID()
    let title: String
    let action: String
    let detail: String
    var note: String?

    init(title: String, action: String, detail: String, note: String? = nil) {
        self.title = title
        self.action = action
        self.detail = detail
        self.note = note
    }

    init(connector call: APIToolCall) {
        self.init(
            title: "Allow connected tool?",
            action: "Allow Once",
            detail: CodingWorkspace.connectorDetail(of: call)
        )
    }

    init(_ prepared: PreparedToolCall) {
        let secret = prepared.sensitive
            ? "This file usually holds passwords or keys. Its contents go to the model." : nil
        switch prepared.effect {
        case .command:
            self.init(title: "Run this command?", action: "Run Command", detail: prepared.description, note: secret)
        case .edit:
            self.init(title: "Allow repository change?", action: "Apply Change", detail: prepared.description, note: secret)
        case .network where prepared.name == ChatWeb.searchTool:
            self.init(
                title: "Search the web?", action: "Search", detail: prepared.description,
                note: "The search service, DuckDuckGo, receives these words. Check that nothing in them is private."
            )
        case .network:
            self.init(
                title: "Read this web page?", action: "Read Page", detail: prepared.description,
                note: "The site receives this whole address. Check that nothing in it is private."
            )
        case .read, .unknown:
            self.init(title: "Allow this tool?", action: "Allow Once", detail: prepared.description, note: secret)
        }
    }
}

/// Asks before a tool runs. The detail scrolls, so nothing is cut off however long it is.
struct ToolApprovalView: View {
    let approval: ToolApproval
    let answer: (Bool) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(approval.title)
                .font(.system(size: 17, weight: .medium))
                .foregroundStyle(AppStyle.ink)
                .accessibilityAddTraits(.isHeader)
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    ForEach(Array(lines.enumerated()), id: \.offset) { _, line in
                        Text(verbatim: line.isEmpty ? " " : line)
                            .foregroundStyle(color(of: line))
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
                .font(.system(size: 12, design: .monospaced))
                .textSelection(.enabled)
                .padding(12)
            }
            .frame(maxHeight: 340)
            .fixedSize(horizontal: false, vertical: lines.count <= 12)
            .background(
                AppStyle.inset,
                in: RoundedRectangle(cornerRadius: AppStyle.controlRadius, style: .continuous)
            )
            .accessibilityIdentifier("tool-approval-detail")
            if let note = approval.note {
                Label(note, systemImage: "exclamationmark.triangle.fill")
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.amber)
                    .fixedSize(horizontal: false, vertical: true)
            }
            HStack(spacing: 8) {
                Spacer()
                Button("Deny") { answer(false) }
                    .keyboardShortcut(.cancelAction)
                Button(approval.action) { answer(true) }
                    .buttonStyle(.appPrimary)
                    .keyboardShortcut(.defaultAction)
            }
        }
        .padding(20)
        .frame(width: 620)
        .background(AppStyle.canvas)
        .appControlStyles()
    }

    private var lines: [String] {
        approval.detail.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
    }

    private func color(of line: String) -> Color {
        if line.hasPrefix("+++ ") || line.hasPrefix("--- ") || line.hasPrefix("@@") { return AppStyle.inkMuted }
        if line.hasPrefix("+") { return AppStyle.green }
        if line.hasPrefix("-") { return AppStyle.red }
        return AppStyle.ink
    }
}
