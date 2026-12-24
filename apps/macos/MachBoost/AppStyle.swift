import AppKit
import SwiftUI

// Design tokens for the whole app. Views read colors, radii, and type from
// here so a palette change never needs a sweep through individual screens.
enum AppStyle {
    // Neutrals carry a little of the logo's green, so surfaces read as one material.
    // Depth comes from tone; lines are only for edges that tone cannot show.
    static let ink = adaptive(light: 0x10201A, dark: 0xE9F1ED)
    static let inkMuted = adaptive(light: 0x55675E, dark: 0x98AAA1)
    static let inkFaint = adaptive(light: 0x8A9A92, dark: 0x66796F)
    static let canvas = adaptive(light: 0xFCFDFC, dark: 0x0C1311)
    static let sidebar = adaptive(light: 0xF2F6F3, dark: 0x080D0B)
    static let surface = adaptive(light: 0xFFFFFF, dark: 0x141D1A)
    static let inset = adaptive(light: 0xEDF2EE, dark: 0x1A2521)
    static let line = adaptive(light: 0xE0E7E2, dark: 0x22302B)
    static let hover = adaptive(light: 0xE5ECE7, dark: 0x202D28)
    /// The selected part of a segmented control.
    static let thumb = adaptive(light: 0xFFFFFF, dark: 0x2C3D36)

    // Primary controls invert with the appearance.
    static let graphite = adaptive(light: 0x14261E, dark: 0xE4F2EA)
    static let onGraphite = adaptive(light: 0xFFFFFF, dark: 0x0A1511)

    // Brand: the green of the logo, and a tone of it that is legible as text.
    static let brand = adaptive(light: 0x22C55E, dark: 0x3DDC84)
    static let onBrand = adaptive(light: 0x04140C, dark: 0x04140C)
    static let accent = adaptive(light: 0x15803D, dark: 0x4ADE80)
    /// What the owner says, in every conversation.
    static let ownBubble = adaptive(light: 0x1B4332, dark: 0x1E5A41)
    static let onOwnBubble = adaptive(light: 0xFFFFFF, dark: 0xF2FBF6)

    // Status.
    static let green = adaptive(light: 0x1FA35B, dark: 0x3DDC84)
    static let amber = adaptive(light: 0xB86A0B, dark: 0xF2B34C)
    static let red = adaptive(light: 0xCF3B34, dark: 0xFF7468)

    static let prose = Font.system(size: 15)
    static let bubble = Font.system(size: 14)
    static let cardRadius: CGFloat = 14
    static let controlRadius: CGFloat = 9

    static func display(_ size: CGFloat) -> Font {
        .system(size: size, weight: .regular)
    }

    /// Names from before the green palette, for views that still use them.
    static let coral = brand
    static let onCoral = onBrand

    static func adaptive(light: UInt32, dark: UInt32) -> Color {
        Color(nsColor: NSColor(name: nil) { appearance in
            let value = appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
                ? dark : light
            return NSColor(
                srgbRed: CGFloat((value >> 16) & 0xFF) / 255,
                green: CGFloat((value >> 8) & 0xFF) / 255,
                blue: CGFloat(value & 0xFF) / 255,
                alpha: 1
            )
        })
    }
}

// MARK: - Surfaces

struct AppCardModifier: ViewModifier {
    var padding: CGFloat? = 18
    var radius: CGFloat = AppStyle.cardRadius
    var fill: Color = AppStyle.surface

    func body(content: Content) -> some View {
        content
            .padding(padding ?? 0)
            .background(fill, in: RoundedRectangle(cornerRadius: radius, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: radius, style: .continuous)
                    .strokeBorder(AppStyle.line, lineWidth: 1)
            }
            .shadow(color: .black.opacity(0.035), radius: 10, y: 3)
    }
}

extension View {
    /// A white, hairline-bordered card with a soft lift.
    func appCard(padding: CGFloat? = 18, radius: CGFloat = AppStyle.cardRadius, fill: Color = AppStyle.surface) -> some View {
        modifier(AppCardModifier(padding: padding, radius: radius, fill: fill))
    }
}

struct AppIconTile: View {
    let symbol: String
    var color: Color = AppStyle.accent
    var size: CGFloat = 36

    var body: some View {
        Image(systemName: symbol)
            .font(.system(size: size * 0.42, weight: .medium))
            .foregroundStyle(color)
            .frame(width: size, height: size)
            .background(color.opacity(0.12), in: RoundedRectangle(cornerRadius: size * 0.3, style: .continuous))
            .accessibilityHidden(true)
    }
}

struct AppPageHeading: View {
    let title: String
    var subtitle: String? = nil

    init(_ title: String, subtitle: String? = nil) {
        self.title = title
        self.subtitle = subtitle
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title)
                .font(AppStyle.display(30))
                .kerning(-0.8)
                .foregroundStyle(AppStyle.ink)
            if let subtitle {
                Text(subtitle)
                    .font(.system(size: 13))
                    .foregroundStyle(AppStyle.inkMuted)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: 560, alignment: .leading)
            }
        }
    }
}

/// Small uppercase label that introduces a group of controls.
struct AppSectionLabel: View {
    let text: String

    init(_ text: String) {
        self.text = text
    }

    var body: some View {
        Text(text)
            .textCase(.uppercase)
            .font(.system(size: 10, weight: .semibold))
            .kerning(0.8)
            .foregroundStyle(AppStyle.inkFaint)
    }
}

struct AppBadge: View {
    let text: String
    var symbol: String? = nil
    var color: Color = .secondary

    init(_ text: String, symbol: String? = nil, color: Color = .secondary) {
        self.text = text
        self.symbol = symbol
        self.color = color
    }

    var body: some View {
        HStack(spacing: 4) {
            if let symbol { Image(systemName: symbol) }
            Text(text)
        }
        .font(.system(size: 10, weight: .medium))
        .foregroundStyle(color)
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(color.opacity(0.1), in: Capsule())
        .fixedSize()
    }
}

/// A status pill with a colored dot, e.g. "● Running".
struct AppStatusChip: View {
    let text: String
    var color: Color = AppStyle.green

    init(_ text: String, color: Color = AppStyle.green) {
        self.text = text
        self.color = color
    }

    var body: some View {
        HStack(spacing: 6) {
            Circle().fill(color).frame(width: 6, height: 6)
            Text(text)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(AppStyle.ink)
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 4)
        .background(AppStyle.inset, in: Capsule())
        .overlay(Capsule().strokeBorder(AppStyle.line, lineWidth: 1))
        .fixedSize()
    }
}

// MARK: - Buttons

enum AppButtonKind {
    case primary, secondary, accent, ghost, destructive
}

/// Pill buttons used everywhere in place of the bordered system defaults.
struct AppButtonStyle: ButtonStyle {
    var kind: AppButtonKind = .secondary

    func makeBody(configuration: Configuration) -> some View {
        Pill(configuration: configuration, kind: kind)
    }

    private struct Pill: View {
        let configuration: ButtonStyle.Configuration
        let kind: AppButtonKind
        @Environment(\.isEnabled) private var isEnabled
        @Environment(\.controlSize) private var controlSize
        @State private var isHovered = false

        var body: some View {
            configuration.label
                .font(.system(size: fontSize, weight: .medium))
                .lineLimit(1)
                .padding(.horizontal, horizontalPadding)
                .frame(minHeight: height)
                .foregroundStyle(foreground)
                .background(background, in: Capsule())
                .overlay {
                    if kind == .secondary {
                        Capsule().strokeBorder(AppStyle.line, lineWidth: 1)
                    }
                }
                .shadow(color: .black.opacity(kind == .primary || kind == .accent ? 0.12 : 0), radius: 3, y: 1)
                .scaleEffect(configuration.isPressed ? 0.97 : 1)
                .opacity(isEnabled ? 1 : 0.4)
                .contentShape(Capsule())
                .onHover { isHovered = $0 }
                .animation(.easeOut(duration: 0.12), value: isHovered)
                .animation(.easeOut(duration: 0.08), value: configuration.isPressed)
        }

        private var height: CGFloat {
            switch controlSize {
            case .mini: 22
            case .small: 26
            case .large, .extraLarge: 38
            default: 32
            }
        }

        private var fontSize: CGFloat {
            controlSize == .small || controlSize == .mini ? 11.5 : 12.5
        }

        private var horizontalPadding: CGFloat {
            controlSize == .small || controlSize == .mini ? 11 : 15
        }

        private var foreground: Color {
            switch kind {
            case .primary: AppStyle.onGraphite
            case .accent: AppStyle.onBrand
            case .destructive: AppStyle.red
            case .secondary, .ghost: AppStyle.ink
            }
        }

        private var background: Color {
            let hovering = isHovered && isEnabled
            switch kind {
            case .primary: return AppStyle.graphite.opacity(hovering ? 0.86 : 1)
            case .accent: return AppStyle.brand.opacity(hovering ? 0.88 : 1)
            case .secondary: return hovering ? AppStyle.hover : AppStyle.surface
            case .ghost: return hovering ? AppStyle.hover : .clear
            case .destructive: return AppStyle.red.opacity(hovering ? 0.16 : 0.1)
            }
        }
    }
}

extension ButtonStyle where Self == AppButtonStyle {
    static var appPrimary: AppButtonStyle { AppButtonStyle(kind: .primary) }
    static var appSecondary: AppButtonStyle { AppButtonStyle(kind: .secondary) }
    static var appAccent: AppButtonStyle { AppButtonStyle(kind: .accent) }
    static var appGhost: AppButtonStyle { AppButtonStyle(kind: .ghost) }
    static var appDestructive: AppButtonStyle { AppButtonStyle(kind: .destructive) }
}

struct AppIconButtonStyle: ButtonStyle {
    var selected = false
    var prominent = false

    func makeBody(configuration: Configuration) -> some View {
        StyledLabel(configuration: configuration, selected: selected, prominent: prominent)
    }

    private struct StyledLabel: View {
        let configuration: ButtonStyle.Configuration
        let selected: Bool
        let prominent: Bool
        @Environment(\.isEnabled) private var isEnabled
        @State private var isHovered = false

        var body: some View {
            configuration.label
                .font(.system(size: 13, weight: .medium))
                .frame(minWidth: 30, minHeight: 30)
                .foregroundStyle(prominent ? AppStyle.onGraphite : selected ? AppStyle.ink : AppStyle.inkMuted)
                .background(background, in: RoundedRectangle(cornerRadius: AppStyle.controlRadius, style: .continuous))
                .overlay {
                    if selected && !prominent {
                        RoundedRectangle(cornerRadius: AppStyle.controlRadius, style: .continuous)
                            .strokeBorder(AppStyle.line, lineWidth: 1)
                    }
                }
                .scaleEffect(configuration.isPressed ? 0.94 : 1)
                .opacity(isEnabled ? 1 : 0.35)
                .contentShape(Rectangle())
                .onHover { isHovered = $0 }
                .animation(.easeOut(duration: 0.12), value: isHovered)
        }

        private var background: Color {
            if prominent { return AppStyle.graphite.opacity(isHovered ? 0.85 : 1) }
            if selected { return AppStyle.surface }
            return isHovered ? AppStyle.hover : .clear
        }
    }
}

struct AppRowButtonStyle: ButtonStyle {
    var selected = false

    func makeBody(configuration: Configuration) -> some View {
        StyledLabel(configuration: configuration, selected: selected)
    }

    private struct StyledLabel: View {
        let configuration: ButtonStyle.Configuration
        let selected: Bool
        @State private var isHovered = false

        var body: some View {
            configuration.label
                .background(
                    selected ? AppStyle.inset
                        : isHovered ? AppStyle.hover.opacity(0.7) : Color.clear,
                    in: RoundedRectangle(cornerRadius: 10, style: .continuous)
                )
                .opacity(configuration.isPressed ? 0.75 : 1)
                .onHover { isHovered = $0 }
                .animation(.easeOut(duration: 0.12), value: isHovered)
        }
    }
}

// MARK: - Toggles

/// Capsule switch. Keeps a native switch as its accessibility representation so
/// VoiceOver and UI tests still see a standard switch.
/// The system's own control, too faint to see, lying over the drawn one.
///
/// VoiceOver and other accessibility tools use this one. Offering it only as an
/// accessibility representation is not enough: macOS 15 then reports a spot of two by two
/// points outside the window, which nothing can press.
private struct NativeControl<Style: ToggleStyle>: View {
    let configuration: ToggleStyleConfiguration
    let style: Style

    /// SwiftUI leaves out views that are fully transparent.
    private static var barelyVisible: Double { 0.011 }

    var body: some View {
        Toggle(configuration)
            .toggleStyle(style)
            .labelsHidden()
            .opacity(Self.barelyVisible)
            // The mouse uses the whole drawn row.
            .allowsHitTesting(false)
    }
}

struct AppSwitchToggleStyle: ToggleStyle {
    func makeBody(configuration: Configuration) -> some View {
        SwitchBody(configuration: configuration)
    }

    private struct SwitchBody: View {
        let configuration: ToggleStyle.Configuration
        @Environment(\.isEnabled) private var isEnabled

        var body: some View {
            HStack(spacing: 10) {
                configuration.label
                    .font(.system(size: 13))
                    .foregroundStyle(AppStyle.ink)
                    .accessibilityHidden(true)
                Capsule()
                    .fill(configuration.isOn ? AppStyle.graphite : AppStyle.line)
                    .frame(width: 34, height: 20)
                    .overlay(alignment: configuration.isOn ? .trailing : .leading) {
                        Circle()
                            .fill(configuration.isOn ? AppStyle.onGraphite : Color.white)
                            .shadow(color: .black.opacity(0.18), radius: 1.5, y: 1)
                            .padding(2.5)
                    }
                    .animation(.snappy(duration: 0.2), value: configuration.isOn)
                    .accessibilityHidden(true)
                    .overlay { NativeControl(configuration: configuration, style: .switch) }
            }
            .opacity(isEnabled ? 1 : 0.45)
            .contentShape(Rectangle())
            .onTapGesture {
                guard isEnabled else { return }
                configuration.isOn.toggle()
            }
        }
    }
}

struct AppCheckboxToggleStyle: ToggleStyle {
    func makeBody(configuration: Configuration) -> some View {
        CheckboxBody(configuration: configuration)
    }

    private struct CheckboxBody: View {
        let configuration: ToggleStyle.Configuration
        @Environment(\.isEnabled) private var isEnabled

        var body: some View {
            HStack(spacing: 8) {
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .fill(configuration.isOn ? AppStyle.graphite : AppStyle.surface)
                    .frame(width: 16, height: 16)
                    .overlay {
                        if configuration.isOn {
                            Image(systemName: "checkmark")
                                .font(.system(size: 9, weight: .bold))
                                .foregroundStyle(AppStyle.onGraphite)
                        } else {
                            RoundedRectangle(cornerRadius: 5, style: .continuous)
                                .strokeBorder(AppStyle.inkFaint, lineWidth: 1)
                        }
                    }
                    .accessibilityHidden(true)
                    .overlay { NativeControl(configuration: configuration, style: .checkbox) }
                configuration.label
                    .font(.system(size: 13))
                    .foregroundStyle(AppStyle.ink)
                    .accessibilityHidden(true)
            }
            .opacity(isEnabled ? 1 : 0.45)
            .contentShape(Rectangle())
            .onTapGesture {
                guard isEnabled else { return }
                configuration.isOn.toggle()
            }
        }
    }
}

// MARK: - Text fields

struct AppTextFieldStyle: TextFieldStyle {
    func _body(configuration: TextField<Self._Label>) -> some View {
        configuration.modifier(AppFieldChrome())
    }
}

private struct AppFieldChrome: ViewModifier {
    @FocusState private var focused: Bool
    @Environment(\.controlSize) private var controlSize

    nonisolated init() {}

    func body(content: Content) -> some View {
        content
            .textFieldStyle(.plain)
            .font(.system(size: controlSize == .small ? 12 : 13))
            .focused($focused)
            .padding(.horizontal, 11)
            .padding(.vertical, controlSize == .small ? 5 : 7)
            .frame(minHeight: controlSize == .small ? 26 : 32)
            .background(AppStyle.surface, in: RoundedRectangle(cornerRadius: AppStyle.controlRadius, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: AppStyle.controlRadius, style: .continuous)
                    .strokeBorder(focused ? AppStyle.brand : AppStyle.line, lineWidth: focused ? 1.5 : 1)
            }
            .animation(.easeOut(duration: 0.12), value: focused)
    }
}

// MARK: - Segmented control

/// Pill segmented control with a sliding graphite thumb. Each segment is a
/// button that reports the selected trait.
struct AppSegmentedPicker<Value: Hashable>: View {
    struct Option: Identifiable {
        let value: Value
        let title: String
        var symbol: String? = nil
        /// Marks a segment that has something new.
        var badge: String? = nil
        var id: String { title }
    }

    let label: String
    @Binding var selection: Value
    let options: [Option]
    @Namespace private var thumb
    @Environment(\.controlSize) private var controlSize
    @Environment(\.isEnabled) private var isEnabled

    init(_ label: String, selection: Binding<Value>, options: [Option]) {
        self.label = label
        _selection = selection
        self.options = options
    }

    var body: some View {
        HStack(spacing: 2) {
            ForEach(options) { option in
                segment(option)
            }
        }
        .padding(3)
        .background(AppStyle.inset, in: Capsule())
        .opacity(isEnabled ? 1 : 0.45)
        .accessibilityElement(children: .contain)
        .accessibilityLabel(label)
    }

    private func segment(_ option: Option) -> some View {
        let selected = option.value == selection
        return Button {
            withAnimation(.snappy(duration: 0.24)) {
                selection = option.value
            }
        } label: {
            HStack(spacing: 5) {
                if let symbol = option.symbol {
                    Image(systemName: symbol)
                }
                Text(option.title)
                    .lineLimit(1)
                if option.badge != nil {
                    Circle().fill(AppStyle.brand).frame(width: 6, height: 6)
                }
            }
            .font(.system(size: controlSize == .small ? 11 : 12, weight: .medium))
            .padding(.horizontal, 12)
            .frame(maxWidth: .infinity)
            .frame(height: controlSize == .small ? 22 : 26)
            .foregroundStyle(selected ? AppStyle.ink : AppStyle.inkMuted)
            .background {
                if selected {
                    Capsule()
                        .fill(AppStyle.thumb)
                        .shadow(color: .black.opacity(0.12), radius: 2, y: 1)
                        .matchedGeometryEffect(id: "thumb", in: thumb)
                }
            }
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(option.title)
        .accessibilityValue(option.badge ?? "")
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

// MARK: - Defaults

extension View {
    /// App-wide control defaults: pill buttons and capsule switches wherever a
    /// view does not choose its own style.
    func appControlStyles() -> some View {
        self
            .buttonStyle(.appSecondary)
            .toggleStyle(AppSwitchToggleStyle())
            .tint(AppStyle.accent)
    }
}

// MARK: - Layout

// Wrap compact controls and metadata without letting them widen the chat column.
struct AppFlowLayout: Layout {
    var spacing: CGFloat = 8
    var rowSpacing: CGFloat = 8

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        arrangement(width: proposal.width, subviews: subviews).size
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let layout = arrangement(width: bounds.width, subviews: subviews)
        for (index, origin) in layout.origins.enumerated() {
            subviews[index].place(
                at: CGPoint(x: bounds.minX + origin.x, y: bounds.minY + origin.y),
                proposal: ProposedViewSize(layout.sizes[index])
            )
        }
    }

    private func arrangement(width: CGFloat?, subviews: Subviews)
        -> (size: CGSize, origins: [CGPoint], sizes: [CGSize]) {
        let availableWidth = width.flatMap { $0.isFinite ? max(0, $0) : nil }
        let limit = availableWidth ?? .greatestFiniteMagnitude
        var origins: [CGPoint] = []
        var sizes: [CGSize] = []
        var x: CGFloat = 0
        var y: CGFloat = 0
        var rowHeight: CGFloat = 0
        var usedWidth: CGFloat = 0
        for view in subviews {
            let ideal = view.sizeThatFits(.unspecified)
            let size = view.sizeThatFits(ProposedViewSize(width: min(ideal.width, limit), height: nil))
            if x > 0, x + size.width > limit {
                x = 0
                y += rowHeight + rowSpacing
                rowHeight = 0
            }
            origins.append(CGPoint(x: x, y: y))
            sizes.append(size)
            usedWidth = max(usedWidth, x + size.width)
            rowHeight = max(rowHeight, size.height)
            x += size.width + spacing
        }
        return (CGSize(width: availableWidth ?? usedWidth, height: y + rowHeight), origins, sizes)
    }
}
