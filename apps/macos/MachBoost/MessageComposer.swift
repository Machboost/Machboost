import SwiftUI

/// Something the message box can do when someone types "/".
struct ComposerCommand: Identifiable {
    /// What is typed after the slash.
    let id: String
    let title: String
    let symbol: String
    let run: () -> Void

    /// The commands that a draft asks for: none unless it is a slash and part of one word.
    static func matching(_ draft: String, in commands: [ComposerCommand]) -> [ComposerCommand] {
        guard draft.hasPrefix("/"), !draft.dropFirst().contains(where: \.isWhitespace) else { return [] }
        let word = String(draft.dropFirst())
        return commands.filter { PaletteSearch.score($0.id, word) != nil || (PaletteSearch.score($0.title, word) ?? 0) > 1 }
    }
}

/// The message box of every conversation. What the message comes with sits on the left,
/// what answers it on the right.
struct MessageComposer<Top: View, Leading: View, Trailing: View>: View {
    private static var corner: CGFloat { 20 }

    let placeholder: String
    @Binding var text: String
    var isFocused: FocusState<Bool>.Binding
    let canSend: Bool
    var identifier: String?
    var commands: [ComposerCommand] = []
    /// Set while a reply is being written that has to end before the next message.
    var stop: (() -> Void)?
    /// Nil where files cannot be added.
    var drop: (([URL]) -> Void)?
    let submit: () -> Void
    @ViewBuilder let top: Top
    @ViewBuilder let leading: Leading
    @ViewBuilder let trailing: Trailing
    @State private var selected = 0
    @State private var isTargeted = false

    var body: some View {
        let matches = ComposerCommand.matching(text, in: commands)
        VStack(alignment: .leading, spacing: 0) {
            VoiceStatus()
            top
            field(matches)
            HStack(spacing: 4) {
                // Wraps in a small window, so that talking and sending stay in reach.
                AppFlowLayout(spacing: 4, rowSpacing: 4) { leading }
                    .frame(maxWidth: .infinity, alignment: .leading)
                trailing
                VoiceButton(text: $text, submit: submit)
                sendButton
            }
            .padding(.horizontal, 9)
            .padding(.bottom, 9)
        }
        .background {
            RoundedRectangle(cornerRadius: Self.corner, style: .continuous)
                .fill(AppStyle.composer)
                .onTapGesture { isFocused.wrappedValue = true }
        }
        .overlay {
            RoundedRectangle(cornerRadius: Self.corner, style: .continuous)
                .strokeBorder(isTargeted ? AppStyle.brand : AppStyle.line, lineWidth: isTargeted ? 1.5 : 1)
        }
        .shadow(color: .black.opacity(0.06), radius: 14, y: 5)
        .overlay(alignment: .topLeading) {
            if !matches.isEmpty {
                CommandList(commands: matches, selected: $selected, run: run)
                    .offset(y: -CommandList.height(of: matches.count) - 8)
            }
        }
        .dropDestination(for: URL.self) { urls, _ in
            let files = urls.filter(\.isFileURL)
            guard let drop, !files.isEmpty else { return false }
            drop(files)
            return true
        } isTargeted: { isTargeted = $0 && drop != nil }
        .onChange(of: text) { selected = 0 }
        .modifier(BotColumn())
        // The command list lies over what is around the box.
        .zIndex(1)
    }

    @ViewBuilder
    private func field(_ matches: [ComposerCommand]) -> some View {
        let field = TextField(placeholder, text: $text, axis: .vertical)
            .focused(isFocused)
            .textFieldStyle(.plain)
            .font(.system(size: 14.5))
            .lineLimit(1 ... 10)
            .padding(.horizontal, 16)
            .padding(.top, 14)
            .padding(.bottom, 10)
            .onSubmit {
                if matches.indices.contains(selected) { run(matches[selected]) } else if stop == nil { submit() }
            }
            .modifier(ListKeys(selected: $selected, count: matches.count))
        // An identifier would hide the placeholder that names the field.
        if let identifier { field.accessibilityIdentifier(identifier) } else { field }
    }

    private var sendButton: some View {
        ZStack {
            if let stop {
                RoundButton(title: "Stop generation", symbol: "stop.fill", kind: .stop, action: stop)
                    .keyboardShortcut(.escape, modifiers: [])
                    .accessibilityIdentifier("stop-generation")
                    .transition(.blurReplace)
            } else {
                RoundButton(title: "Send message", symbol: "arrow.up", kind: canSend ? .send : .idle, action: submit)
                    .disabled(!canSend)
                    .keyboardShortcut(.return, modifiers: .command)
                    .transition(.blurReplace)
            }
        }
        .animation(.easeOut(duration: 0.16), value: stop == nil)
    }

    private func run(_ command: ComposerCommand) {
        text = ""
        command.run()
    }
}

private struct CommandList: View {
    let commands: [ComposerCommand]
    private static let rowHeight: CGFloat = 32
    private static let inset: CGFloat = 6
    @Binding var selected: Int
    let run: (ComposerCommand) -> Void

    static func height(of count: Int) -> CGFloat { CGFloat(count) * rowHeight + 2 * inset }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ForEach(Array(commands.enumerated()), id: \.element.id) { index, command in
                Button { run(command) } label: {
                    HStack(spacing: 10) {
                        Image(systemName: command.symbol)
                            .font(.system(size: 12.5))
                            .foregroundStyle(AppStyle.inkMuted)
                            .frame(width: 20)
                            .accessibilityHidden(true)
                        Text(command.title).foregroundStyle(AppStyle.ink)
                        Spacer(minLength: 12)
                        Text("/\(command.id)").foregroundStyle(AppStyle.inkFaint)
                    }
                    .font(.system(size: 13))
                    .padding(.horizontal, 10)
                    .frame(height: Self.rowHeight)
                    .background(index == selected ? AppStyle.hover : .clear, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .onHover { if $0 { selected = index } }
                .accessibilityLabel(command.title)
                .accessibilityAddTraits(index == selected ? .isSelected : [])
            }
        }
        .padding(Self.inset)
        .frame(width: 380)
        .background(AppStyle.surface, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay { RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(AppStyle.line, lineWidth: 1) }
        .shadow(color: .black.opacity(0.16), radius: 22, y: 8)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("composer-commands")
    }
}

struct RoundButton: View {
    enum Kind { case send, idle, stop }

    let title: String
    let symbol: String
    let kind: Kind
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.system(size: kind == .stop ? 11 : 13, weight: .bold))
                .foregroundStyle(foreground)
                .frame(width: 30, height: 30)
                .background(background, in: Circle())
                .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .animation(.easeOut(duration: 0.14), value: kind)
        .accessibilityLabel(title)
        .help(title)
    }

    private var foreground: Color {
        switch kind {
        case .send: AppStyle.onBrand
        case .idle: AppStyle.inkFaint
        case .stop: AppStyle.onGraphite
        }
    }

    private var background: Color {
        switch kind {
        case .send: AppStyle.brand
        case .idle: AppStyle.hover
        case .stop: AppStyle.graphite
        }
    }
}

/// A small control in or under the message box: words on the box itself, with a plate
/// only while someone points at it.
struct ComposerPill: View {
    @State private var isHovered = false
    var text = ""
    /// Said after the text, in a softer tone.
    var detail = ""
    var symbol: String?
    var isWarning = false
    var isOn = false
    var showsArrow = false

    var body: some View {
        HStack(spacing: 5) {
            if let symbol {
                Image(systemName: symbol)
                    .font(.system(size: 12))
                    .foregroundStyle(isWarning ? AppStyle.amber : isOn ? AppStyle.accent : AppStyle.inkMuted)
            }
            if !text.isEmpty {
                Text(text)
                    .foregroundStyle(isWarning ? AppStyle.amber : AppStyle.ink)
                    .lineLimit(1)
            }
            if !detail.isEmpty {
                Text(detail).foregroundStyle(AppStyle.inkMuted).lineLimit(1)
            }
            if showsArrow {
                Image(systemName: "chevron.down")
                    .font(.system(size: 7.5, weight: .bold))
                    .foregroundStyle(AppStyle.inkFaint)
            }
        }
        .font(.system(size: 12.5))
        .padding(.horizontal, text.isEmpty ? 0 : 8)
        .frame(minWidth: 30, minHeight: 30)
        .background(isHovered ? AppStyle.hover : .clear, in: RoundedRectangle(cornerRadius: 9, style: .continuous))
        .contentShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
        .onHover { isHovered = $0 }
        .animation(.easeOut(duration: 0.1), value: isHovered)
        // In a menu, macOS would otherwise make a button of each picture and text.
        .accessibilityElement(children: .combine)
    }
}
