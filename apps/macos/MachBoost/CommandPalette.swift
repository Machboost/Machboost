import SwiftUI

/// One thing the command palette can do or open.
struct PaletteItem: Identifiable {
    enum Section: String, CaseIterable {
        case actions = "Actions"
        case chats = "Chats"
        case bots = "Bots"
        case pages = "Go to"
    }

    let id: String
    let section: Section
    let title: String
    var detail = ""
    let symbol: String
    var shortcut = ""
    let run: () -> Void
}

/// Finds what someone means from a few letters.
enum PaletteSearch {
    static let sectionLimit = 6

    /// How well a title answers a query, or nil if it does not. Higher is better.
    static func score(_ title: String, _ query: String) -> Int? {
        let title = title.lowercased(), query = query.lowercased()
        if query.isEmpty { return 0 }
        if title.hasPrefix(query) { return 4 }
        if title.split(whereSeparator: { !$0.isLetter && !$0.isNumber }).contains(where: { $0.hasPrefix(query) }) { return 3 }
        if title.contains(query) { return 2 }
        // Letters in order, so that "nc" finds "New chat".
        var rest = Substring(title)
        for letter in query where letter != " " {
            guard let found = rest.firstIndex(of: letter) else { return nil }
            rest = rest[rest.index(after: found)...]
        }
        return 1
    }

    /// The items that match, by section, with the best answers first in each.
    static func results(_ items: [PaletteItem], _ query: String) -> [(section: PaletteItem.Section, items: [PaletteItem])] {
        let query = query.trimmingCharacters(in: .whitespaces)
        return PaletteItem.Section.allCases.compactMap { section in
            let scored = items.filter { $0.section == section }.enumerated().compactMap { offset, item in
                max(score(item.title, query), score(item.detail, query).map { min($0, 1) }).map { (item, $0, offset) }
            }
            let best = scored.sorted { $0.1 != $1.1 ? $0.1 > $1.1 : $0.2 < $1.2 }.prefix(sectionLimit)
            return best.isEmpty ? nil : (section, best.map(\.0))
        }
    }

    private static func max(_ one: Int?, _ other: Int?) -> Int? {
        guard let one, let other else { return one ?? other }
        return Swift.max(one, other)
    }
}

/// Opens anything in the app from the keyboard.
struct CommandPalette: View {
    private static let width: CGFloat = 580
    private static let maximumListHeight: CGFloat = 380

    let items: [PaletteItem]
    let close: () -> Void
    @State private var query = ""
    @State private var selected = 0
    @FocusState private var isFocused: Bool

    var body: some View {
        let sections = PaletteSearch.results(items, query)
        let flat = sections.flatMap(\.items)
        ZStack(alignment: .top) {
            Color.black.opacity(0.28)
                .ignoresSafeArea()
                .onTapGesture(perform: close)
                .accessibilityHidden(true)
            VStack(spacing: 0) {
                HStack(spacing: 10) {
                    Image(systemName: "magnifyingglass")
                        .font(.system(size: 14, weight: .medium))
                        .foregroundStyle(AppStyle.inkMuted)
                        .accessibilityHidden(true)
                    TextField("Search chats, bots and actions", text: $query)
                        .textFieldStyle(.plain)
                        .font(.system(size: 16))
                        .focused($isFocused)
                        .onSubmit { run(flat) }
                        .modifier(ListKeys(selected: $selected, count: flat.count))
                        .accessibilityIdentifier("palette-search")
                }
                .padding(.horizontal, 18)
                .frame(height: 54)
                Rectangle().fill(AppStyle.line).frame(height: 1)
                if flat.isEmpty {
                    Text("Nothing matches “\(query)”")
                        .font(.system(size: 13))
                        .foregroundStyle(AppStyle.inkMuted)
                        .frame(maxWidth: .infinity, minHeight: 90)
                } else {
                    list(sections, flat)
                }
            }
            .frame(width: Self.width)
            .background(AppStyle.surface, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
            .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(AppStyle.line, lineWidth: 1)
            }
            .shadow(color: .black.opacity(0.3), radius: 40, y: 18)
            .padding(.top, 84)
            .accessibilityElement(children: .contain)
            .accessibilityLabel("Command palette")
        }
        .onAppear { isFocused = true }
        .onExitCommand(perform: close)
        .onChange(of: query) { selected = 0 }
    }

    private func list(
        _ sections: [(section: PaletteItem.Section, items: [PaletteItem])], _ flat: [PaletteItem]
    ) -> some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: 1) {
                    ForEach(sections, id: \.section) { section, items in
                        Text(section.rawValue)
                            .font(.system(size: 11, weight: .medium))
                            .foregroundStyle(AppStyle.inkFaint)
                            .padding(.horizontal, 10)
                            .padding(.top, 10)
                            .padding(.bottom, 4)
                        ForEach(items) { item in
                            row(item, isSelected: flat.indices.contains(selected) && flat[selected].id == item.id)
                                .id(item.id)
                                .onHover { inside in
                                    if inside, let index = flat.firstIndex(where: { $0.id == item.id }) { selected = index }
                                }
                        }
                    }
                }
                .padding(8)
            }
            .frame(maxHeight: Self.maximumListHeight)
            .fixedSize(horizontal: false, vertical: true)
            .onChange(of: selected) {
                if flat.indices.contains(selected) { proxy.scrollTo(flat[selected].id) }
            }
        }
    }

    private func row(_ item: PaletteItem, isSelected: Bool) -> some View {
        Button { run(item) } label: {
            HStack(spacing: 11) {
                Image(systemName: item.symbol)
                    .font(.system(size: 13))
                    .foregroundStyle(AppStyle.inkMuted)
                    .frame(width: 20)
                    .accessibilityHidden(true)
                Text(item.title)
                    .font(.system(size: 13.5))
                    .foregroundStyle(AppStyle.ink)
                    .lineLimit(1)
                Spacer(minLength: 12)
                Text(item.shortcut.isEmpty ? item.detail : item.shortcut)
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.inkFaint)
                    .lineLimit(1)
            }
            .padding(.horizontal, 10)
            .frame(height: 34)
            .background(isSelected ? AppStyle.hover : .clear, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }

    private func run(_ flat: [PaletteItem]) {
        if flat.indices.contains(selected) { run(flat[selected]) }
    }

    private func run(_ item: PaletteItem) {
        close()
        item.run()
    }
}

/// Moves through a list with the arrow keys while someone types.
struct ListKeys: ViewModifier {
    @Binding var selected: Int
    let count: Int

    func body(content: Content) -> some View {
        content
            .onKeyPress(.downArrow) { move(1) }
            .onKeyPress(.upArrow) { move(-1) }
    }

    private func move(_ step: Int) -> KeyPress.Result {
        guard count > 0 else { return .ignored }
        selected = (selected + step + count) % count
        return .handled
    }
}
