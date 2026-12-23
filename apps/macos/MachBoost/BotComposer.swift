import MachBoostDaemonClient
import SwiftUI

/// The message box for bots, with room for what a bot can use and for its actions.
struct BotComposer<Accessory: View, Trailing: View>: View {
    let placeholder: String
    @Binding var text: String
    var isFocused: FocusState<Bool>.Binding
    let canSend: Bool
    let submit: () -> Void
    @ViewBuilder let accessory: Accessory
    @ViewBuilder let trailing: Trailing

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            TextField(placeholder, text: $text, axis: .vertical)
                .focused(isFocused)
                .textFieldStyle(.plain)
                .font(AppStyle.prose)
                .lineLimit(1 ... 8)
                .padding(.horizontal, 16)
                .padding(.top, 14)
                .padding(.bottom, 10)
                .onSubmit(submit)
                .accessibilityIdentifier("bot-composer")
            HStack(spacing: 14) {
                accessory
                Spacer(minLength: 0)
                HStack(spacing: 8) {
                    trailing
                    BotRoundButton(title: "Send message", symbol: "arrow.up", filled: true, action: submit)
                        .opacity(canSend ? 1 : 0.3)
                        .disabled(!canSend)
                        .keyboardShortcut(.return, modifiers: .command)
                }
            }
            .padding(.leading, 16)
            .padding(.trailing, 10)
            .padding(.bottom, 10)
        }
        .background(AppStyle.surface, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 20, style: .continuous)
                .strokeBorder(isFocused.wrappedValue ? AppStyle.inkFaint : AppStyle.line, lineWidth: 1)
        }
        .shadow(color: .black.opacity(0.06), radius: 18, x: 0, y: 6)
        .padding(.horizontal, 22)
        .padding(.top, 10)
        .padding(.bottom, 18)
        .frame(maxWidth: 900)
        .frame(maxWidth: .infinity)
    }
}

extension BotComposer where Trailing == EmptyView {
    init(
        placeholder: String,
        text: Binding<String>,
        isFocused: FocusState<Bool>.Binding,
        canSend: Bool,
        submit: @escaping () -> Void,
        @ViewBuilder accessory: () -> Accessory
    ) {
        self.init(
            placeholder: placeholder, text: text, isFocused: isFocused,
            canSend: canSend, submit: submit, accessory: accessory, trailing: { EmptyView() }
        )
    }
}

struct BotRoundButton: View {
    let title: String
    let symbol: String
    let filled: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.system(size: filled ? 13 : 11, weight: .bold))
                .foregroundStyle(filled ? AppStyle.onGraphite : AppStyle.ink)
                .frame(width: 32, height: 32)
                .background(filled ? AppStyle.graphite : AppStyle.inset, in: Circle())
                .overlay(Circle().strokeBorder(filled ? .clear : AppStyle.line, lineWidth: 1))
                .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(title)
        .help(title)
    }
}

/// A quiet control in the message box.
struct BotComposerLabel: View {
    let text: String
    let symbol: String
    let isWarning: Bool

    init(_ text: String, symbol: String, isWarning: Bool = false) {
        self.text = text
        self.symbol = symbol
        self.isWarning = isWarning
    }

    var body: some View {
        HStack(spacing: 5) {
            Image(systemName: symbol)
                .foregroundStyle(isWarning ? AppStyle.amber : AppStyle.inkMuted)
            Text(text)
                .foregroundStyle(AppStyle.inkMuted)
                .lineLimit(1)
            Image(systemName: "chevron.down")
                .font(.system(size: 7, weight: .bold))
                .foregroundStyle(AppStyle.inkFaint)
        }
        .font(.system(size: 11.5))
        .contentShape(Rectangle())
    }
}

/// Gives a bot a folder or web pages without leaving the conversation.
struct BotAccessMenu<More: View>: View {
    let summary: String
    let isRisky: Bool
    let fileRoot: String?
    let web: BotWebAccess
    let setFileRoot: (String?) -> Void
    let setWeb: (BotWebAccess) -> Void
    @ViewBuilder let more: More

    var body: some View {
        Menu {
            Section("Folder it can read") {
                if let fileRoot {
                    Text(verbatim: fileRoot)
                    Button("Change folder…", action: choose)
                    Button("Remove folder") { setFileRoot(nil) }
                } else {
                    Button("Choose folder…", action: choose)
                }
            }
            Section("Web pages") {
                Picker("Web pages", selection: Binding(get: { web }, set: setWeb)) {
                    Text("Off").tag(BotWebAccess.off)
                    Text("Ask each time").tag(BotWebAccess.ask)
                    // Riskier, so it is turned on only in the editor, which explains why.
                    if web == .allow { Text("Allow").tag(BotWebAccess.allow) }
                }
                .pickerStyle(.inline)
                .labelsHidden()
            }
            more
        } label: {
            BotComposerLabel(
                summary, symbol: isRisky ? "exclamationmark.shield.fill" : "lock.shield", isWarning: isRisky
            )
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .accessibilityLabel("What this bot can use")
        .accessibilityValue(summary)
        .accessibilityIdentifier("bot-access")
        .help(isRisky ? "This access has a risk" : "Choose what this bot can use")
    }

    private func choose() {
        if let folder = BotFolderPanel.choose() { setFileRoot(folder) }
    }
}

/// Places a notice right above the message box.
struct BotComposerNotice: ViewModifier {
    func body(content: Content) -> some View {
        content
            .padding(.horizontal, 14)
            .padding(.vertical, 9)
            .background(AppStyle.inset, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            .padding(.horizontal, 22)
            .frame(maxWidth: 900)
            .frame(maxWidth: .infinity)
    }
}
