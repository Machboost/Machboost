import SwiftUI

/// Everything a chat or a bot can use, in plain words, with its setting beside it.
struct ToolsPanel<Rows: View, Footer: View>: View {
    private static var maximumHeight: CGFloat { 460 }

    let title: String
    @ViewBuilder let rows: Rows
    @ViewBuilder let footer: Footer

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text(title)
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(AppStyle.ink)
                .padding(.horizontal, 16)
                .padding(.top, 14)
                .padding(.bottom, 6)
                .accessibilityAddTraits(.isHeader)
            ScrollView {
                VStack(alignment: .leading, spacing: 0) { rows }
                    .padding(.horizontal, 16)
            }
            .frame(maxHeight: Self.maximumHeight)
            .fixedSize(horizontal: false, vertical: true)
            footer
                .font(.system(size: 12))
                .foregroundStyle(AppStyle.inkMuted)
                .padding(.horizontal, 16)
                .padding(.vertical, 12)
        }
        .frame(width: 400)
        .background(AppStyle.surface)
        .appControlStyles()
    }
}

/// One thing that can be used: what it is, what it means, and how it is set.
struct ToolRow<Control: View>: View {
    let title: String
    let detail: String
    let symbol: String
    var isOn = false
    @ViewBuilder let control: Control

    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            Image(systemName: symbol)
                .font(.system(size: 14))
                .foregroundStyle(isOn ? AppStyle.accent : AppStyle.inkMuted)
                .frame(width: 22)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(AppStyle.ink)
                Text(detail)
                    .font(.system(size: 11.5))
                    .foregroundStyle(AppStyle.inkMuted)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 8)
            control
        }
        .padding(.vertical, 9)
        .accessibilityElement(children: .contain)
    }
}

/// A switch at the end of a row that already says what it is for.
struct ToolSwitch: View {
    let title: String
    @Binding var isOn: Bool

    var body: some View {
        Toggle(title, isOn: $isOn)
            .toggleStyle(.switch)
            .labelsHidden()
            .controlSize(.small)
            .tint(AppStyle.brand)
    }
}

/// A choice between a few settings, small enough to sit at the end of a row.
struct ToolChoice<Value: Hashable>: View {
    let label: String
    let selection: Value
    let options: [(value: Value, title: String)]
    let select: (Value) -> Void

    var body: some View {
        Menu {
            Picker(label, selection: Binding(get: { selection }, set: select)) {
                ForEach(options, id: \.value) { Text($0.title).tag($0.value) }
            }
            .pickerStyle(.inline)
            .labelsHidden()
            // The app's own switches only work in a window. In a menu they turn every choice grey.
            .toggleStyle(.automatic)
        } label: {
            ComposerPill(text: options.first { $0.value == selection }?.title ?? "Choose", showsArrow: true)
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .accessibilityLabel(label)
        .accessibilityValue(options.first { $0.value == selection }?.title ?? "")
    }
}
