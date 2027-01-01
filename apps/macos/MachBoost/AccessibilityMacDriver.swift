import AppKit
import ApplicationServices
import Carbon.HIToolbox
import MachBoostDaemonClient

/// Works other apps through macOS Accessibility, the way VoiceOver does.
///
/// It performs an element's own action rather than moving the person's pointer. Calls
/// into another app can take a while, so they run away from the main thread.
actor AccessibilityMacDriver: MacDriver {
    func launch(_ appID: String) async throws { try await MacAppCatalog.launch(appID) }

    private struct Snapshot {
        let window: AXUIElement
        let elements: [Int: AXUIElement]
    }

    private static let answerSeconds: Float = 1
    private static let openLimit = Duration.seconds(8)
    private static let step = Duration.milliseconds(150)
    private static let typedAtOnce = 16
    private static let listedMenuItems = 60
    private static let scrolledShare = 0.85
    /// Marks key presses made here, so that they are never taken for the person's.
    static let eventMark: Int64 = 0x4D42_4F54

    private let queue: DispatchSerialQueue
    private let mayUse: @Sendable (String) -> Bool
    private var snapshots: [String: Snapshot] = [:]
    /// Numbers are never used twice, so an old one cannot come to mean something else.
    private var nextReference = 1

    nonisolated var unownedExecutor: UnownedSerialExecutor { queue.asUnownedSerialExecutor() }

    init(
        queue: DispatchSerialQueue = DispatchSerialQueue(label: "io.machboost.mac-driver"),
        mayUse: @escaping @Sendable (String) -> Bool = { !MacAppRules.isBlocked($0) }
    ) {
        self.queue = queue
        self.mayUse = mayUse
        AXUIElementSetMessagingTimeout(AXUIElementCreateSystemWide(), Self.answerSeconds)
    }

    // MARK: Looking

    func apps() -> [BotMacScreen.ListedApp] { MacAppCatalog.apps() }

    func open(_ appID: String, window: String?) async throws {
        guard let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: appID) else {
            throw MacProblem("That app is not on this Mac.")
        }
        let configuration = NSWorkspace.OpenConfiguration()
        configuration.promptsUserIfNeeded = false
        let opened = try await NSWorkspace.shared.openApplication(at: url, configuration: configuration)
        guard opened.bundleIdentifier == appID else { throw MacProblem("A different app opened instead.") }
        let clock = ContinuousClock()
        let start = clock.now
        while clock.now - start < Self.openLimit {
            if let app = try? application(appID), !app.elements(kAXWindowsAttribute).isEmpty {
                try bringForward(app, window: window)
                return
            }
            try await Task.sleep(for: Self.step)
        }
        throw MacProblem("The app opened, but has no window yet. Its menus may still work.")
    }

    private func bringForward(_ app: AXUIElement, window: String?) throws {
        app.set(kAXFrontmostAttribute, true as CFBoolean)
        guard let window else { return }
        let windows = app.elements(kAXWindowsAttribute)
        guard let match = windows.first(where: { MacOutline.clean($0.text(kAXTitleAttribute)) == window }) else {
            let titles = windows.map { "“\(MacOutline.clean($0.text(kAXTitleAttribute)))”" }.joined(separator: ", ")
            throw MacProblem("There is no window with that title. It has: \(titles).")
        }
        match.perform(kAXRaiseAction)
        match.set(kAXMainAttribute, true as CFBoolean)
    }

    func read(_ appID: String) throws -> BotMacScreen {
        let app = try application(appID)
        guard let window = window(of: app) else {
            snapshots[appID] = nil
            return BotMacScreen(app: appID, name: name(of: appID), text: "This app has no open window.")
        }
        var outline = MacOutline(next: nextReference)
        outline.read(window)
        nextReference = outline.next
        snapshots[appID] = Snapshot(window: window, elements: outline.references)
        return BotMacScreen(
            app: appID, name: name(of: appID), window: MacOutline.clean(window.text(kAXTitleAttribute)),
            text: outline.text, elements: outline.elements
        )
    }

    func frame(of target: MacTarget) throws -> CGRect { try element(target).element.frame ?? .zero }

    func frame(ofMenu name: String, in appID: String) throws -> CGRect {
        try item(name, in: menus(of: application(appID)), of: "The menu bar").frame ?? .zero
    }

    /// Finds what a number stands for, and makes sure it still is what was agreed to.
    private func element(_ target: MacTarget) throws -> (element: AXUIElement, described: BotMacElement) {
        guard let snapshot = snapshots[target.appID], let element = snapshot.elements[target.ref],
              let app = try? application(target.appID), let current = window(of: app),
              CFEqual(current, snapshot.window),
              MacOutline.clean(current.text(kAXTitleAttribute)) == target.expect.window,
              let described = MacOutline.describe(element),
              described.role == target.expect.role, described.name == target.expect.name
        else { throw MacProblem.changed }
        guard !described.isProtected else { throw MacProblem("Only your owner can use that.") }
        return (element, described)
    }

    // MARK: Acting

    func press(_ target: MacTarget) throws {
        let (element, described) = try element(target)
        guard element.flag(kAXEnabledAttribute) != false else { throw MacProblem("That is not available right now.") }
        if described.kind == "row", element.canSet(kAXSelectedAttribute) {
            return try check(element.set(kAXSelectedAttribute, true as CFBoolean))
        }
        if element.actions.contains(kAXPressAction) { return try check(element.perform(kAXPressAction)) }
        guard ["field", "area"].contains(described.kind), element.canSet(kAXFocusedAttribute) else {
            throw MacProblem("That cannot be pressed. Try its menu or a shortcut.")
        }
        try check(element.set(kAXFocusedAttribute, true as CFBoolean))
    }

    func type(_ text: String, into target: MacTarget, replacing: Bool) async throws -> String? {
        let (element, described) = try element(target)
        guard ["field", "area"].contains(described.kind) else { throw MacProblem("That is not a field.") }
        element.set(kAXFocusedAttribute, true as CFBoolean)
        let before = element.text(kAXValueAttribute)
        let wanted = replacing ? text : before + text
        // Inserting keeps the formatting of a document and lets the person undo it.
        let end = before.utf16.count
        if element.canSet(kAXSelectedTextAttribute), element.select(replacing ? 0 ..< end : end ..< end) {
            element.set(kAXSelectedTextAttribute, text as CFString)
            if element.holds(wanted) { return nil }
        }
        if element.text(kAXValueAttribute) == before, element.canSet(kAXValueAttribute) {
            element.set(kAXValueAttribute, wanted as CFString)
            if element.holds(wanted) { return nil }
        }
        guard element.text(kAXValueAttribute) == before else {
            return "The field now holds something other than what was typed. Check it before you go on."
        }
        guard !text.contains("\n"), !replacing || before.isEmpty else {
            throw MacProblem("This field does not accept text from a bot.")
        }
        try await typeKeys(text, in: target.appID)
        return element.holds(wanted) ? nil : "The text was typed, but the field does not show it. Check it before you go on."
    }

    private func typeKeys(_ text: String, in appID: String) async throws {
        let pid = try focused(appID)
        var rest = Array(text.utf16)[...]
        while !rest.isEmpty {
            // Stops between pieces when the person steps in.
            try Task.checkCancellation()
            guard !IsSecureEventInputEnabled() else { throw MacProblem("A password is being entered, so typing stopped.") }
            // A character made of two units must not be split.
            var length = min(Self.typedAtOnce, rest.count)
            if length < rest.count, UTF16.isLeadSurrogate(rest[rest.startIndex + length - 1]) { length -= 1 }
            try post(key: 0, flags: [], text: Array(rest.prefix(length)), to: pid)
            rest = rest.dropFirst(length)
            try await Task.sleep(for: .milliseconds(12))
        }
    }

    func choose(_ path: [String], in appID: String, window: String?) throws -> String? {
        let app = try application(appID)
        try checkWindow(of: app, is: window)
        var items = try menus(of: app)
        for (index, name) in path.enumerated() {
            let item = try item(name, in: items, of: index == 0 ? "The menu bar" : "“\(path[index - 1])”")
            let submenu = item.elements(kAXChildrenAttribute).first?.elements(kAXChildrenAttribute) ?? []
            if index == path.count - 1 {
                guard submenu.isEmpty else { return "“\(name)” has: \(Self.listed(submenu))." }
                guard item.flag(kAXEnabledAttribute) != false else {
                    throw MacProblem("“\(name)” is not available right now.")
                }
                try check(item.perform(kAXPressAction))
            }
            items = submenu
        }
        return nil
    }

    private func menus(of app: AXUIElement) throws -> [AXUIElement] {
        guard let bar = app.element(kAXMenuBarAttribute) else { throw MacProblem("This app has no menus.") }
        // The first menu belongs to the whole Mac.
        return Array(bar.elements(kAXChildrenAttribute).dropFirst())
    }

    private func item(_ name: String, in items: [AXUIElement], of place: String) throws -> AXUIElement {
        guard let item = items.first(where: { Self.sameTitle($0.text(kAXTitleAttribute), name) }) else {
            throw MacProblem("\(place) has no “\(name)”. It has: \(Self.listed(items)).")
        }
        return item
    }

    private static func sameTitle(_ first: String, _ second: String) -> Bool {
        func plain(_ title: String) -> String {
            MacOutline.clean(title).replacingOccurrences(of: "...", with: "…")
                .trimmingCharacters(in: CharacterSet(charactersIn: "… ")).lowercased()
        }
        return plain(first) == plain(second)
    }

    private static func listed(_ items: [AXUIElement]) -> String {
        let names = items.compactMap { item -> String? in
            let title = MacOutline.clean(item.text(kAXTitleAttribute))
            guard !title.isEmpty, title != "Services" else { return nil }
            if item.elements(kAXChildrenAttribute).first?.elements(kAXChildrenAttribute).isEmpty == false {
                return "\(title) (a menu)"
            }
            return item.flag(kAXEnabledAttribute) == false ? "\(title) (unavailable)" : title
        }
        return names.prefix(listedMenuItems).joined(separator: ", ")
    }

    func press(_ shortcut: MacShortcut, in appID: String, window: String?) async throws {
        try checkWindow(of: application(appID), is: window)
        guard let key = await MacKeyboard.code(for: shortcut.key) else {
            throw MacProblem("This keyboard has no key for that.")
        }
        let pid = try focused(appID)
        guard !IsSecureEventInputEnabled() else { throw MacProblem("A password is being entered. Only your owner can do that.") }
        let flags = shortcut.modifiers.reduce(into: CGEventFlags()) { flags, name in
            switch name {
            case "command": flags.insert(.maskCommand)
            case "shift": flags.insert(.maskShift)
            case "option": flags.insert(.maskAlternate)
            case "control": flags.insert(.maskControl)
            default: break
            }
        }
        try post(key: key, flags: flags, text: nil, to: pid)
    }

    /// The process that will get key presses, once its app is in front and nothing
    /// private has the focus.
    private func focused(_ appID: String) throws -> pid_t {
        let app = try application(appID)
        app.set(kAXFrontmostAttribute, true as CFBoolean)
        if let element = app.element(kAXFocusedUIElementAttribute), MacOutline.describe(element)?.isProtected == true {
            throw MacProblem("A private field has the focus. Only your owner can type there.")
        }
        return app.pid
    }

    private func post(key: CGKeyCode, flags: CGEventFlags, text: [UInt16]?, to pid: pid_t) throws {
        let source = CGEventSource(stateID: .privateState)
        for isDown in [true, false] {
            guard let event = CGEvent(keyboardEventSource: source, virtualKey: key, keyDown: isDown) else {
                throw MacProblem("The key could not be pressed.")
            }
            event.flags = flags
            event.setIntegerValueField(.eventSourceUserData, value: Self.eventMark)
            if let text { event.keyboardSetUnicodeString(stringLength: text.count, unicodeString: text) }
            // Sent to that app only, so it cannot land anywhere else.
            event.postToPid(pid)
        }
    }

    func scroll(_ appID: String, target: MacTarget?, up: Bool) throws {
        let area: AXUIElement?
        if let target {
            area = try element(target).element.nearest(role: kAXScrollAreaRole)
        } else {
            guard let window = window(of: try application(appID)) else { throw MacProblem.changed }
            area = window.largest(role: kAXScrollAreaRole)
        }
        guard let area else { throw MacProblem("Nothing here scrolls.") }
        guard let bar = area.element(kAXVerticalScrollBarAttribute), let place = bar.number(kAXValueAttribute),
              bar.canSet(kAXValueAttribute)
        else {
            // Web pages have no scroll bar to set.
            return try check(area.perform(up ? "AXScrollUpByPage" : "AXScrollDownByPage"))
        }
        guard up ? place > 0 : place < 1 else { throw MacProblem("It does not scroll any further that way.") }
        let shown = area.frame?.height ?? 0
        let whole = area.elements(kAXContentsAttribute).compactMap { $0.frame?.height }.max() ?? 0
        let page = whole > shown ? shown * Self.scrolledShare / (whole - shown) : 1
        try check(bar.set(kAXValueAttribute, min(1, max(0, place + (up ? -page : page))) as CFNumber))
    }

    // MARK: Finding

    private func application(_ appID: String) throws -> AXUIElement {
        guard mayUse(appID) else { throw MacProblem("No bot may use that app.") }
        guard let running = NSRunningApplication.runningApplications(withBundleIdentifier: appID).first,
              !running.isTerminated
        else { throw MacProblem("That app is not open. Open it first.") }
        let app = AXUIElementCreateApplication(running.processIdentifier)
        // Apps built from web pages describe themselves only when asked to.
        app.set("AXManualAccessibility", true as CFBoolean)
        return app
    }

    private func name(of appID: String) -> String {
        NSRunningApplication.runningApplications(withBundleIdentifier: appID).first?.localizedName ?? appID
    }

    private func window(of app: AXUIElement) -> AXUIElement? {
        app.element(kAXFocusedWindowAttribute) ?? app.element(kAXMainWindowAttribute)
            ?? app.elements(kAXWindowsAttribute).first
    }

    private func checkWindow(of app: AXUIElement, is expected: String?) throws {
        guard let expected else { return }
        guard MacOutline.clean(window(of: app)?.text(kAXTitleAttribute) ?? "") == expected else {
            throw MacProblem.changed
        }
    }

    private func check(_ result: AXError) throws {
        switch result {
        case .success: return
        // Opening a dialog can keep an app from answering, so this is not a failure.
        case .cannotComplete: throw MacProblem("The app did not answer, so this may or may not have happened. Read the window before trying again.")
        case .invalidUIElement: throw MacProblem.changed
        case .apiDisabled: throw MacProblem("MachBoost is not allowed to use other apps.")
        default: throw MacProblem("The app did not accept that.")
        }
    }
}

/// Where keys are on the person's keyboard, which differs between languages.
@MainActor
enum MacKeyboard {
    private static let named: [String: Int] = [
        "return": kVK_Return, "tab": kVK_Tab, "escape": kVK_Escape, "space": kVK_Space, "delete": kVK_Delete,
        "up": kVK_UpArrow, "down": kVK_DownArrow, "left": kVK_LeftArrow, "right": kVK_RightArrow,
        "pageup": kVK_PageUp, "pagedown": kVK_PageDown, "home": kVK_Home, "end": kVK_End,
    ]

    static func code(for key: String) -> CGKeyCode? {
        if let code = named[key] { return CGKeyCode(code) }
        guard let source = TISCopyCurrentASCIICapableKeyboardLayoutInputSource()?.takeRetainedValue(),
              let property = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData)
        else { return nil }
        let data = Unmanaged<CFData>.fromOpaque(property).takeUnretainedValue() as Data
        return data.withUnsafeBytes { bytes -> CGKeyCode? in
            guard let layout = bytes.bindMemory(to: UCKeyboardLayout.self).baseAddress else { return nil }
            return (0 ..< 128).map(CGKeyCode.init).first { code in
                var dead: UInt32 = 0
                var length = 0
                var characters = [UniChar](repeating: 0, count: 4)
                let result = UCKeyTranslate(
                    layout, code, UInt16(kUCKeyActionDown), 0, UInt32(LMGetKbdType()),
                    OptionBits(kUCKeyTranslateNoDeadKeysMask), &dead, characters.count, &length, &characters
                )
                return result == noErr && String(utf16CodeUnits: characters, count: length) == key
            }
        }
    }
}
