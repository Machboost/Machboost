import ApplicationServices
import MachBoostDaemonClient

/// Describes a window as numbered lines, within limits on its size and on the time taken.
struct MacOutline {
    private static let visitLimit = 3_000
    private static let elementLimit = 250
    private static let depthLimit = 60
    private static let textLimit = 9_000
    private static let timeLimit = Duration.seconds(4)
    private static let nameLimit = 120
    private static let valueLimit = 200
    private static let longValueLimit = 4_000

    private static let roles: [String: (role: String, kind: String)] = [
        kAXButtonRole: ("button", "button"), kAXMenuButtonRole: ("menu button", "button"),
        kAXPopUpButtonRole: ("menu", "button"), kAXDisclosureTriangleRole: ("disclosure", "button"),
        "AXLink": ("link", "button"), kAXMenuItemRole: ("menu item", "button"),
        kAXColorWellRole: ("color", "button"), kAXIncrementorRole: ("stepper", "other"),
        kAXCheckBoxRole: ("checkbox", "checkbox"), kAXRadioButtonRole: ("choice", "checkbox"),
        kAXTextFieldRole: ("text field", "field"), kAXComboBoxRole: ("text field", "field"),
        kAXTextAreaRole: ("text area", "area"), kAXRowRole: ("row", "row"),
        kAXSliderRole: ("slider", "other"), kAXImageRole: ("image", "button"), kAXCellRole: ("cell", "button"),
    ]
    /// Worth a number only when they can be pressed.
    private static let sometimesPressed: Set<String> = [kAXImageRole, kAXCellRole]
    private static let skipped: Set<String> = [kAXScrollBarRole, kAXSplitterRole, kAXGrowAreaRole, kAXMenuBarRole]
    private static let lists: Set<String> = [kAXTableRole, kAXOutlineRole, kAXListRole, kAXBrowserRole]
    private static let typed: Set<String> = ["field", "area"]
    /// Buttons that show what a private field holds.
    private static let reveals = ["show", "reveal", "copy", "view", "display"]

    private(set) var next: Int
    private(set) var references: [Int: AXUIElement] = [:]
    private(set) var elements: [String: BotMacElement] = [:]
    private var lines: [String] = []
    private var size = 0
    private var visits = 0
    private var isCut = false
    private let clock = ContinuousClock()
    private let start: ContinuousClock.Instant

    init(next: Int) {
        self.next = next
        start = clock.now
    }

    var text: String {
        let note = isCut ? ["(There is more in this window than fits here. Scroll, or search in the app.)"] : []
        return (lines + note).joined(separator: "\n")
    }

    mutating func read(_ window: AXUIElement) {
        let frame = window.frame ?? .infinite
        for child in window.elements(kAXChildrenAttribute) {
            visit(child, within: frame, depth: 0, isWeb: false, label: "", inRow: false)
        }
    }

    private mutating func visit(
        _ element: AXUIElement, within bounds: CGRect, depth: Int, isWeb: Bool, label: String, inRow: Bool
    ) {
        visits += 1
        guard visits <= Self.visitLimit, depth < Self.depthLimit, references.count < Self.elementLimit,
              size < Self.textLimit, clock.now - start < Self.timeLimit
        else {
            isCut = true
            return
        }
        let facts = MacFacts(element)
        guard !Self.skipped.contains(facts.role) else { return }
        // What has scrolled out of sight is left for later.
        if let frame = facts.frame, frame.width > 0, frame.height > 0, !frame.intersects(bounds) { return }
        let isWeb = isWeb || facts.role == "AXWebArea"
        var name = label
        var isRow = inRow

        if let described = Self.describe(element, facts: facts, isWeb: isWeb) {
            guard facts.frame.map({ $0.width > 0 && $0.height > 0 }) ?? true else { return }
            name = described.name
            isRow = isRow || described.kind == "row"
            add(element, described, facts: facts)
            // What is inside a button or field only repeats it.
            if !["row", "other"].contains(described.kind), facts.role != kAXPopUpButtonRole,
               facts.role != kAXCellRole, facts.role != kAXMenuButtonRole { return }
        } else if facts.role == kAXStaticTextRole || facts.role == "AXHeading" {
            let text = Self.clean(facts.value.isEmpty ? facts.title : facts.value, limit: Self.longValueLimit)
            if !text.isEmpty, text != label, !inRow { write(facts.role == "AXHeading" ? "# \(text)" : text) }
            if facts.role == kAXStaticTextRole { return }
        }
        for child in Self.children(element, role: facts.role) {
            visit(child, within: bounds, depth: depth + 1, isWeb: isWeb, label: name, inRow: isRow)
        }
    }

    private mutating func add(_ element: AXUIElement, _ described: BotMacElement, facts: MacFacts) {
        var notes: [String] = []
        if described.isProtected {
            notes.append("for your owner only")
        } else if Self.typed.contains(described.kind) {
            let limit = described.kind == "area" ? Self.longValueLimit : Self.valueLimit
            let value = Self.clean(facts.value, limit: limit, keepsLines: true)
            notes.append(value.isEmpty ? "empty" : "now “\(value)”")
        } else if described.kind == "checkbox" {
            notes.append(facts.number == 0 ? "off" : "on")
        } else if facts.role == kAXPopUpButtonRole || described.kind == "other" {
            let value = Self.clean(facts.value.isEmpty ? facts.number.map { "\($0)" } ?? "" : facts.value)
            if !value.isEmpty, value != described.name { notes.append("now “\(value)”") }
        }
        if facts.isSelected { notes.append("selected") }
        if facts.isFocused { notes.append("has the keyboard") }
        let note = notes.isEmpty ? "" : " (\(notes.joined(separator: "; ")))"
        let label = described.name.isEmpty ? described.role : "\(described.role) “\(described.name)”"
        guard facts.isEnabled else { return write("\(label) (unavailable)") }
        write("[\(next)] \(label)\(note)")
        references[next] = element
        elements[String(next)] = described
        next += 1
    }

    private mutating func write(_ line: String) {
        lines.append(line)
        size += line.count + 1
    }

    private static func children(_ element: AXUIElement, role: String) -> [AXUIElement] {
        if lists.contains(role) {
            for attribute in [kAXVisibleRowsAttribute, kAXVisibleChildrenAttribute] {
                let visible = element.elements(attribute)
                if !visible.isEmpty { return visible }
            }
        }
        return element.elements(kAXChildrenAttribute)
    }

    // MARK: Describing one thing

    /// Nil for text, layout, and anything else a bot cannot use.
    static func describe(_ element: AXUIElement) -> BotMacElement? {
        var isWeb = false
        var parent = element.element(kAXParentAttribute)
        for _ in 0 ..< depthLimit {
            guard let current = parent, !isWeb else { break }
            isWeb = current.text(kAXRoleAttribute) == "AXWebArea"
            parent = current.element(kAXParentAttribute)
        }
        return describe(element, facts: MacFacts(element), isWeb: isWeb)
    }

    private static func describe(_ element: AXUIElement, facts: MacFacts, isWeb: Bool) -> BotMacElement? {
        guard let (role, kind) = roles[facts.role] else { return nil }
        if sometimesPressed.contains(facts.role), !element.actions.contains(kAXPressAction) { return nil }
        var name = facts.title.isEmpty ? facts.label : facts.title
        if name.isEmpty, let title = element.element(kAXTitleUIElementAttribute) {
            name = title.text(kAXValueAttribute)
        }
        if name.isEmpty { name = facts.placeholder }
        if name.isEmpty, kind == "row" || facts.role == kAXCellRole { name = words(in: element) }
        if name.isEmpty { name = facts.help }
        name = clean(name)
        let isSecure = facts.subrole == kAXSecureTextFieldSubrole
        let shown = isSecure ? "password field" : facts.subrole == kAXSearchFieldSubrole ? "search field" : role
        let isPrivate = MacAppRules.isPrivate("\(name) \(facts.placeholder) \(facts.help)")
        let isRevealing = isPrivate && reveals.contains { name.lowercased().contains($0) }
        return BotMacElement(
            role: shown, name: name, kind: kind,
            isProtected: isSecure || isRevealing || isPrivate && typed.contains(kind), isWeb: isWeb
        )
    }

    /// The text of a row, which has no name of its own.
    private static func words(in element: AXUIElement, depth: Int = 0) -> String {
        guard depth < 6 else { return "" }
        var words: [String] = []
        for child in element.elements(kAXChildrenAttribute).prefix(12) {
            let facts = MacFacts(child)
            guard facts.subrole != kAXSecureTextFieldSubrole else { continue }
            let own = [kAXStaticTextRole, kAXTextFieldRole].contains(facts.role) ? facts.value : facts.title
            words.append(clean(own.isEmpty ? facts.label : own))
            words.append(self.words(in: child, depth: depth + 1))
            if words.reduce(0, { $0 + $1.count }) > nameLimit { break }
        }
        return words.filter { !$0.isEmpty }.joined(separator: ", ")
    }

    /// One line without characters that a person could not see.
    static func clean(_ text: String, limit: Int = nameLimit, keepsLines: Bool = false) -> String {
        var text = BotSharedPage.visible(String(text.prefix(limit * 2)))
        if !keepsLines { text = text.split(whereSeparator: \.isWhitespace).joined(separator: " ") }
        return text.count > limit ? "\(text.prefix(limit))…" : text
    }
}

/// What one element says about itself, asked for all at once because each question
/// is a trip to the other app.
struct MacFacts {
    private static let attributes = [
        kAXRoleAttribute, kAXSubroleAttribute, kAXTitleAttribute, kAXDescriptionAttribute, kAXValueAttribute,
        kAXPlaceholderValueAttribute, kAXHelpAttribute, kAXEnabledAttribute, kAXFocusedAttribute,
        kAXSelectedAttribute, kAXPositionAttribute, kAXSizeAttribute,
    ]
    private let values: [String: AnyObject]

    init(_ element: AXUIElement) {
        var found: CFArray?
        AXUIElementCopyMultipleAttributeValues(
            element, Self.attributes as CFArray, AXCopyMultipleAttributeOptions(), &found
        )
        values = Dictionary(
            uniqueKeysWithValues: zip(Self.attributes, (found as? [AnyObject]) ?? [])
        )
    }

    var role: String { text(kAXRoleAttribute) }
    var subrole: String { text(kAXSubroleAttribute) }
    var title: String { text(kAXTitleAttribute) }
    var label: String { text(kAXDescriptionAttribute) }
    var value: String { text(kAXValueAttribute) }
    var placeholder: String { text(kAXPlaceholderValueAttribute) }
    var help: String { text(kAXHelpAttribute) }
    var number: Double? { (values[kAXValueAttribute] as? NSNumber)?.doubleValue }
    var isEnabled: Bool { values[kAXEnabledAttribute] as? Bool ?? true }
    var isFocused: Bool { values[kAXFocusedAttribute] as? Bool ?? false }
    var isSelected: Bool { values[kAXSelectedAttribute] as? Bool ?? false }
    var frame: CGRect? { AXUIElement.frame(values[kAXPositionAttribute], values[kAXSizeAttribute]) }

    private func text(_ name: String) -> String {
        (values[name] as? String) ?? (values[name] as? NSAttributedString)?.string ?? ""
    }
}

extension AXUIElement {
    var pid: pid_t {
        var pid: pid_t = 0
        AXUIElementGetPid(self, &pid)
        return pid
    }

    var actions: [String] {
        var names: CFArray?
        AXUIElementCopyActionNames(self, &names)
        return names as? [String] ?? []
    }

    var frame: CGRect? { Self.frame(value(kAXPositionAttribute), value(kAXSizeAttribute)) }

    func text(_ attribute: String) -> String { value(attribute) as? String ?? "" }
    func flag(_ attribute: String) -> Bool? { value(attribute) as? Bool }
    func number(_ attribute: String) -> Double? { (value(attribute) as? NSNumber)?.doubleValue }
    func elements(_ attribute: String) -> [AXUIElement] { value(attribute) as? [AXUIElement] ?? [] }

    func element(_ attribute: String) -> AXUIElement? {
        guard let value = value(attribute), CFGetTypeID(value) == AXUIElementGetTypeID() else { return nil }
        return (value as! AXUIElement)
    }

    func canSet(_ attribute: String) -> Bool {
        var settable: DarwinBoolean = false
        return AXUIElementIsAttributeSettable(self, attribute as CFString, &settable) == .success && settable.boolValue
    }

    @discardableResult
    func set(_ attribute: String, _ value: CFTypeRef) -> AXError {
        AXUIElementSetAttributeValue(self, attribute as CFString, value)
    }

    @discardableResult
    func perform(_ action: String) -> AXError { AXUIElementPerformAction(self, action as CFString) }

    func select(_ range: Range<Int>) -> Bool {
        var range = CFRange(location: range.lowerBound, length: range.count)
        guard let value = AXValueCreate(.cfRange, &range) else { return false }
        return set(kAXSelectedTextRangeAttribute, value) == .success
    }

    /// Whether a field shows a text. Apps may change its line breaks.
    func holds(_ wanted: String) -> Bool {
        func plain(_ text: String) -> String {
            text.replacingOccurrences(of: "\r", with: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return plain(text(kAXValueAttribute)) == plain(wanted)
    }

    func nearest(role: String) -> AXUIElement? {
        var current: AXUIElement? = self
        for _ in 0 ..< 40 {
            guard let element = current, element.text(kAXRoleAttribute) != role else { return current }
            current = element.element(kAXParentAttribute)
        }
        return nil
    }

    /// The biggest one, which is what a person would mean by scrolling a window.
    func largest(role: String, depth: Int = 0) -> AXUIElement? {
        guard depth < 12 else { return nil }
        var best: (element: AXUIElement, area: CGFloat)?
        for child in elements(kAXChildrenAttribute).prefix(60) {
            let match = child.text(kAXRoleAttribute) == role ? child : child.largest(role: role, depth: depth + 1)
            guard let match, let frame = match.frame else { continue }
            let area = frame.width * frame.height
            if area > best?.area ?? 0 { best = (match, area) }
        }
        return best?.element
    }

    private func value(_ attribute: String) -> CFTypeRef? {
        var value: CFTypeRef?
        return AXUIElementCopyAttributeValue(self, attribute as CFString, &value) == .success ? value : nil
    }

    static func frame(_ position: AnyObject?, _ size: AnyObject?) -> CGRect? {
        var frame = CGRect.zero
        guard let position, let size, CFGetTypeID(position) == AXValueGetTypeID(),
              CFGetTypeID(size) == AXValueGetTypeID(),
              AXValueGetValue(position as! AXValue, .cgPoint, &frame.origin),
              AXValueGetValue(size as! AXValue, .cgSize, &frame.size)
        else { return nil }
        return frame
    }
}
