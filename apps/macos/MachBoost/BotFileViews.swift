import MachBoostDaemonClient
import SwiftUI

/// A file a bot changed, with the change itself and the way back.
struct BotFileChangeRow: View {
    @State private var isOpen = false
    let change: BotFileChange
    let undo: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                Image(systemName: "doc.text")
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(AppStyle.inkMuted)
                    .frame(width: 28, height: 28)
                VStack(alignment: .leading, spacing: 1) {
                    Text(verbatim: change.path)
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(AppStyle.ink)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Text(change.canUndo ? "Changed" : "Change undone")
                        .font(.system(size: 11.5))
                        .foregroundStyle(AppStyle.inkMuted)
                }
                Spacer(minLength: 12)
                if change.canUndo { Button("Undo", action: undo).buttonStyle(.appGhost) }
                Button(isOpen ? "Hide" : "Review") { isOpen.toggle() }
            }
            .controlSize(.small)
            if isOpen { BotPatchView(patch: change.patch) }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .frame(maxWidth: isOpen ? 620 : 380)
        .background(AppStyle.inset, in: RoundedRectangle(cornerRadius: 17, style: .continuous))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("bot-file-change")
    }
}

struct BotPatchView: View {
    let patch: String

    var body: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 0) {
                ForEach(Array(lines.enumerated()), id: \.offset) { _, line in
                    Text(verbatim: line.isEmpty ? " " : line)
                        .foregroundStyle(color(of: line))
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            .font(.system(size: 12, design: .monospaced))
            .textSelection(.enabled)
            .padding(10)
        }
        .frame(maxHeight: 280)
        .fixedSize(horizontal: false, vertical: lines.count <= 14)
        .background(AppStyle.surface, in: RoundedRectangle(cornerRadius: AppStyle.controlRadius, style: .continuous))
    }

    private var lines: [String] {
        BotFormat.visible(patch).split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
    }

    private func color(of line: String) -> Color {
        if line.hasPrefix("+++ ") || line.hasPrefix("--- ") || line.hasPrefix("@@") { return AppStyle.inkMuted }
        if line.hasPrefix("+") { return AppStyle.green }
        if line.hasPrefix("-") { return AppStyle.red }
        return AppStyle.ink
    }
}

/// What a bot may do in its folder, as choices in a menu.
struct BotFileAccessPicker: View {
    let access: BotFileAccess
    let asks: Bool
    let set: (BotFileAccess, Bool) -> Void
    /// Asks the person first, because of the risk.
    let stopAsking: () -> Void

    var body: some View {
        Picker("In this folder", selection: Binding(get: { access }, set: { set($0, true) })) {
            Text("Only read").tag(BotFileAccess.read)
            Text("Read and edit").tag(BotFileAccess.edit)
            Text("Edit and run commands").tag(BotFileAccess.run)
        }
        .pickerStyle(.inline)
        .labelsHidden()
        if access != .read {
            Toggle("Ask before each change", isOn: Binding(
                get: { asks },
                set: { if $0 { set(access, true) } else { stopAsking() } }
            ))
        }
    }
}

/// The same choice in the editor, where acting without asking can be turned on too.
struct BotFileAccessRow: View {
    @Binding var draft: BotDraft

    var body: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text("In this folder")
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(AppStyle.ink)
                Text(explanation)
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.inkMuted)
                    .fixedSize(horizontal: false, vertical: true)
                if access != .read {
                    Toggle("Ask me before every change\(access == .run ? " and command" : "")", isOn: Binding(
                        get: { draft.filesAsk ?? true },
                        set: { draft.filesAsk = $0 }
                    ))
                    .toggleStyle(.checkbox)
                    .font(.system(size: 12))
                    .padding(.top, 4)
                    .accessibilityIdentifier("bot-files-ask")
                }
            }
            Spacer()
            Picker("In this folder", selection: Binding(
                get: { access },
                set: { draft.files = $0; draft.filesAsk = true }
            )) {
                Text("Only read").tag(BotFileAccess.read)
                Text("Read and edit").tag(BotFileAccess.edit)
                Text("Edit and run").tag(BotFileAccess.run)
            }
            .labelsHidden()
            .frame(width: 180)
            .accessibilityIdentifier("bot-files")
        }
        .padding(14)
    }

    private var access: BotFileAccess { draft.files ?? .read }

    private var explanation: String {
        switch access {
        case .read: "It can never change your files. Files with passwords stay closed."
        case .edit: "You can review and undo every change it makes to a file."
        case .run: "Commands run in a sandbox. They can change this folder only, and reach package registries but no other sites. Only its own edits can be undone, not what a command changes."
        }
    }
}

/// What a bot wants to do to files, exactly as the approval covers it.
struct BotFileRequest: Equatable {
    let action: String
    let folder: String
    let change: String?
    /// Things the sandbox refused before, opened for this one command.
    let extra: [String]

    init?(_ call: BotApproval.Call) {
        guard call.serverID == BotFormat.filesServerID, case let .object(values) = call.arguments,
              case let .string(action) = values["action"], case let .string(folder) = values["folder"]
        else { return nil }
        self.action = action
        self.folder = folder
        var rest = values
        rest["action"] = nil
        rest["folder"] = nil
        if case let .string(change) = rest.removeValue(forKey: "change") { self.change = change } else { change = nil }
        // Whatever else a newer server adds is shown too, never left out.
        extra = rest.sorted { $0.key < $1.key }.map { "\($0.key): \(BotFormat.arguments($0.value))" }
    }
}

struct BotFileRequestView: View {
    let request: BotFileRequest

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(verbatim: "In \(BotFormat.visible(request.folder)), exactly this:")
                .font(.system(size: 12))
                .foregroundStyle(AppStyle.inkMuted)
                .fixedSize(horizontal: false, vertical: true)
            if request.change == nil || request.action.contains("\n") {
                Text(verbatim: BotFormat.visible(request.action))
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundStyle(AppStyle.ink)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(12)
                    .background(
                        AppStyle.inset,
                        in: RoundedRectangle(cornerRadius: AppStyle.controlRadius, style: .continuous)
                    )
            }
            if let change = request.change {
                BotPatchView(patch: change)
                    .padding(2)
                    .background(
                        AppStyle.inset,
                        in: RoundedRectangle(cornerRadius: AppStyle.controlRadius + 2, style: .continuous)
                    )
            }
            ForEach(request.extra, id: \.self) { line in
                Label(BotFormat.visible(line), systemImage: "lock.open")
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.amber)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}
