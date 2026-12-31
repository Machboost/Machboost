import AppKit
import MachBoostDaemonClient
import SwiftUI

struct BotEditor: View {
    @Environment(AppState.self) private var appState
    @Environment(\.dismiss) private var dismiss
    @State private var draft: BotDraft
    @State private var interval: BotInterval
    @State private var time: Date
    @State private var tools: BotToolsResponse?
    @State private var openConnectors: Set<String> = []
    @State private var toolError: String?
    @State private var isSaving = false
    let needsFolder: Bool
    let save: (BotDraft) async -> Bool

    init(editing: BotEditing, save: @escaping (BotDraft) async -> Bool) {
        let draft = editing.draft
        _draft = State(initialValue: draft)
        _interval = State(
            initialValue: draft.schedule.everySeconds.map(BotInterval.init(seconds:))
                ?? BotInterval(count: 1, unit: .hours)
        )
        _time = State(initialValue: BotClock.date(draft.schedule.at) ?? BotClock.morning)
        needsFolder = editing.needsFolder
        self.save = save
    }

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 24) {
                    if needsFolder { folderPrompt }
                    basics
                    schedule
                    access
                    if draft.teammates != nil { teammates }
                    if draft.notify != nil { notifications }
                    if draft.budget != nil { limits }
                }
                .padding(20)
            }
#if DEBUG
            .defaultScrollAnchor(UITestBotFixture.editorAnchor)
#endif
        }
        .frame(width: 620, height: 640)
        .background(AppStyle.canvas)
        .task {
            if draft.model.isEmpty { draft.model = appState.defaultBotModel ?? "" }
            offerNewerSettings()
        }
        .task(id: hasConnectors) { await loadTools() }
    }

    private var header: some View {
        HStack(spacing: 8) {
            Text(draft.id == nil ? "New bot" : "Edit bot")
                .font(.system(size: 17, weight: .medium))
                .foregroundStyle(AppStyle.ink)
            Spacer()
            Button("Cancel") { dismiss() }
                .keyboardShortcut(.cancelAction)
            Button(draft.id == nil ? "Create bot" : "Save", action: submit)
                .buttonStyle(.appPrimary)
                .keyboardShortcut(.defaultAction)
                .disabled(!isValid || isSaving)
                .accessibilityIdentifier("save-bot")
        }
        .padding(18)
    }

    private var folderPrompt: some View {
        HStack(spacing: 12) {
            AppIconTile(symbol: draft.fileRoot == nil ? "folder.badge.plus" : "folder")
            VStack(alignment: .leading, spacing: 3) {
                Text(draft.fileRoot == nil ? "Choose the folder to read" : "It will read this folder")
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(AppStyle.ink)
                Text(draft.fileRoot ?? "This example needs one. The bot only reads it.")
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.inkMuted)
                    .lineLimit(2)
                    .truncationMode(.middle)
            }
            Spacer()
            Button(draft.fileRoot == nil ? "Choose folder…" : "Change…", action: chooseFolder)
                .accessibilityIdentifier("example-folder")
        }
        .appCard(padding: 14)
    }

    private var basics: some View {
        VStack(alignment: .leading, spacing: 14) {
            field("Name") {
                TextField("Morning brief", text: $draft.name)
                    .textFieldStyle(AppTextFieldStyle())
                    .accessibilityIdentifier("bot-name")
            }
            field("What should it do?") {
                TextEditor(text: $draft.instructions)
                    .font(.system(size: 13))
                    .scrollContentBackground(.hidden)
                    .padding(8)
                    .frame(height: 120)
                    .background(
                        AppStyle.surface,
                        in: RoundedRectangle(cornerRadius: AppStyle.controlRadius, style: .continuous)
                    )
                    .overlay {
                        RoundedRectangle(cornerRadius: AppStyle.controlRadius, style: .continuous)
                            .strokeBorder(AppStyle.line, lineWidth: 1)
                    }
                    .accessibilityLabel("What should it do?")
                    .accessibilityIdentifier("bot-instructions")
            }
            field("Model") {
                if models.isEmpty {
                    note("Download a chat model in Models first.", warning: true)
                } else {
                    Picker("Model", selection: $draft.model) {
                        ForEach(models, id: \.self) { Text($0).tag($0) }
                    }
                    .labelsHidden()
                    .frame(maxWidth: 360, alignment: .leading)
                }
                if needsTools, let warning = selectedModel?.toolWarning {
                    note(warning, warning: true)
                }
            }
        }
    }

    private var schedule: some View {
        VStack(alignment: .leading, spacing: 12) {
            AppSectionLabel("When")
            AppSegmentedPicker(
                "When",
                selection: $draft.schedule.kind,
                options: [
                    .init(value: .manual, title: "When I run it"),
                    .init(value: .interval, title: "Repeating"),
                    .init(value: .daily, title: "At a time"),
                ]
            )
            switch draft.schedule.kind {
            case .manual:
                EmptyView()
            case .interval:
                HStack(spacing: 8) {
                    Text("Every")
                    TextField("Count", value: $interval.count, format: .number)
                        .textFieldStyle(AppTextFieldStyle())
                        .frame(width: 70)
                    Picker("Unit", selection: $interval.unit) {
                        ForEach(BotInterval.Unit.allCases) { Text($0.rawValue).tag($0) }
                    }
                    .labelsHidden()
                    .frame(width: 110)
                }
                .font(.system(size: 13))
            case .daily:
                HStack(spacing: 14) {
                    DatePicker("Time", selection: $time, displayedComponents: .hourAndMinute)
                        .labelsHidden()
                    HStack(spacing: 4) {
                        ForEach(BotFormat.weekdays.indices, id: \.self, content: dayButton)
                    }
                }
                note("Time zone: \(timezone)")
            }
            note("Bots run while MachBoost is open and your Mac is awake.")
        }
    }

    private func dayButton(_ day: Int) -> some View {
        let selected = draft.schedule.weekdays.contains(day)
        return Button {
            if selected {
                draft.schedule.weekdays.removeAll { $0 == day }
            } else {
                draft.schedule.weekdays = (draft.schedule.weekdays + [day]).sorted()
            }
        } label: {
            Text(BotFormat.weekdays[day])
                .font(.system(size: 11, weight: .medium))
                .frame(width: 38, height: 26)
                .foregroundStyle(selected ? AppStyle.onGraphite : AppStyle.inkMuted)
                .background(selected ? AppStyle.graphite : AppStyle.inset, in: Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }

    private var access: some View {
        VStack(alignment: .leading, spacing: 12) {
            AppSectionLabel("What it can use")
            VStack(alignment: .leading, spacing: 0) {
                HStack(spacing: 12) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text("Folder")
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(AppStyle.ink)
                        Text(draft.fileRoot ?? "No file access. A folder starts read only.")
                            .font(.system(size: 12))
                            .foregroundStyle(AppStyle.inkMuted)
                            .lineLimit(2)
                            .truncationMode(.middle)
                    }
                    Spacer()
                    if draft.fileRoot != nil {
                        Button("Remove") { setFolder(nil) }
                            .buttonStyle(.appGhost)
                    }
                    Button(draft.fileRoot == nil ? "Choose…" : "Change…", action: chooseFolder)
                        .accessibilityIdentifier("bot-folder")
                }
                .padding(14)
                if draft.fileRoot != nil, supportsFileAccess {
                    Divider()
                    BotFileAccessRow(draft: $draft)
                }
                if draft.web != nil {
                    Divider()
                    webRow
                }
                if draft.browser != nil {
                    Divider()
                    browserRow
                }
                if draft.mac != nil {
                    Divider()
                    BotMacRow(draft: $draft)
                }
                if draft.images != nil {
                    Divider()
                    imagesRow
                }
                ForEach(connectors) { connector in
                    Divider()
                    BotConnectorRow(connector: connector, grants: $draft.grants, isOpen: Binding(
                        get: { openConnectors.contains(connector.id) },
                        set: { isOpen in
                            if isOpen { openConnectors.insert(connector.id) } else { openConnectors.remove(connector.id) }
                        }
                    ))
                    ForEach(rows.filter { shows($0, in: connector) }) { row in
                        Divider()
                        toolRow(row).padding(.leading, 17)
                    }
                }
                ForEach(rows.filter { $0.tool == nil }) { row in
                    Divider()
                    toolRow(row)
                }
            }
            .appCard(padding: nil)
            if let toolError {
                note(toolError, warning: true)
            } else if tools == nil, hasConnectors {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    note("Checking your connectors…")
                }
            } else if rows.isEmpty {
                note("Add connectors in Extensions to offer more tools.")
            }
            ForEach(tools?.errors.values.sorted() ?? [], id: \.self) { note($0, warning: true) }
            if let risk = BotRisk.files(draft) {
                note(risk, warning: true)
                    .accessibilityIdentifier("files-risk")
            }
            if let risk = BotRisk.web(draft, teammates: chosenTeammates) {
                note(risk, warning: true)
                    .accessibilityIdentifier("web-risk")
            }
            if let risk = BotRisk.browser(draft, teammates: chosenTeammates) {
                note(risk, warning: true)
                    .accessibilityIdentifier("browser-risk")
            }
            if draft.fileRoot != nil, draft.grants.contains(where: { $0.mode == "allow" }) {
                note(
                    "Text in this folder could trick the bot into sending file contents to a tool "
                        + "that runs without asking. Use “Ask me every time” if the files are private.",
                    warning: true
                )
            }
        }
    }

    private var browserRow: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text("Browser")
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(AppStyle.ink)
                Text("Uses web pages beside the conversation, where you can watch and take over. Passwords and card details are always left to you.")
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.inkMuted)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer()
            Picker("Browser", selection: Binding(
                get: { draft.browser ?? .off },
                set: { draft.browser = $0 }
            )) {
                Text("Off").tag(BotBrowserAccess.off)
                Text("Ask before it acts").tag(BotBrowserAccess.ask)
                Text("Act by itself").tag(BotBrowserAccess.act)
            }
            .labelsHidden()
            .frame(width: 180)
            .accessibilityIdentifier("bot-browser")
        }
        .padding(14)
    }

    private var imagesRow: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text("Pictures")
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(AppStyle.ink)
                Text(appState.canMakeImages
                    ? "Makes pictures on this Mac when you ask for them. Each takes about a minute."
                    : "Needs an image model. Download one in Models first.")
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.inkMuted)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer()
            Toggle("", isOn: Binding(get: { draft.images == true }, set: { draft.images = $0 }))
                .disabled(!appState.canMakeImages && draft.images != true)
                .accessibilityLabel("Can make pictures")
                .accessibilityIdentifier("bot-images")
        }
        .padding(14)
    }

    private var webRow: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text("Web")
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(AppStyle.ink)
                Text("Searches with DuckDuckGo and reads public pages. It cannot sign in or fill in forms.")
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.inkMuted)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer()
            Picker("Web access", selection: Binding(
                get: { draft.web ?? .off },
                set: { draft.web = $0 }
            )) {
                Text("Off").tag(BotWebAccess.off)
                Text("Ask each time").tag(BotWebAccess.ask)
                Text("Ask about unknown pages").tag(BotWebAccess.known)
                Text("Allow").tag(BotWebAccess.allow)
            }
            .labelsHidden()
            .frame(width: 180)
            .accessibilityIdentifier("bot-web")
        }
        .padding(14)
    }

    private var teammates: some View {
        VStack(alignment: .leading, spacing: 12) {
            AppSectionLabel("Teammates")
            if otherBots.isEmpty {
                note("Make another bot, and this one can ask it for help.")
            } else {
                VStack(alignment: .leading, spacing: 0) {
                    ForEach(otherBots) { bot in
                        teammateRow(bot)
                        if bot.id != otherBots.last?.id { Divider() }
                    }
                }
                .appCard(padding: nil)
                note("It can send these bots a message and wait for the answer. Each one works with its own access and limits.")
            }
        }
    }

    private func teammateRow(_ bot: BotSummary) -> some View {
        Toggle(isOn: Binding(
            get: { draft.teammates?.contains(bot.id) == true },
            set: { isOn in
                draft.teammates?.removeAll { $0 == bot.id }
                if isOn { draft.teammates?.append(bot.id) }
            }
        )) {
            HStack(spacing: 10) {
                BotAvatar(bot: bot, size: 26)
                VStack(alignment: .leading, spacing: 2) {
                    Text(bot.name)
                        .font(.system(size: 13, weight: .medium))
                    Text(BotFormat.access(bot))
                        .font(.system(size: 12))
                        .foregroundStyle(AppStyle.inkMuted)
                }
                .lineLimit(1)
            }
        }
        .toggleStyle(AppCheckboxToggleStyle())
        .accessibilityLabel("Teammate \(bot.name)")
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var notifications: some View {
        VStack(alignment: .leading, spacing: 12) {
            AppSectionLabel("Notifications")
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 3) {
                    Text("Tell me when a run finishes or fails")
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(AppStyle.ink)
                    Text("You are always told when it needs approval, unless notifications are off in Settings.")
                        .font(.system(size: 12))
                        .foregroundStyle(AppStyle.inkMuted)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer()
                // The app's switch style always draws its label, so it is set for VoiceOver only.
                Toggle("", isOn: Binding(
                    get: { draft.notify == true },
                    set: { draft.notify = $0 }
                ))
                .accessibilityLabel("Tell me when a run finishes or fails")
                .accessibilityIdentifier("bot-notify")
            }
            .appCard(padding: 14)
            if draft.notify == true, appState.bots.notifier.isOn == false {
                note("Bot notifications are off for the whole app. Turn them on in Settings.", warning: true)
            }
        }
    }

    private struct ToolRow: Identifiable {
        let id: String
        let title: String
        let detail: String
        let tool: BotTool?
        let grant: BotToolGrant?
    }

    private var connectors: [BotConnector] { BotConnector.grouped(tools?.tools ?? []) }

    /// A tool that changed since it was allowed needs an answer, so it never stays hidden.
    private func shows(_ row: ToolRow, in connector: BotConnector) -> Bool {
        guard let tool = row.tool, tool.serverID == connector.id else { return false }
        return openConnectors.contains(connector.id) || (row.grant.map { $0.fingerprint != tool.fingerprint } ?? false)
    }

    /// Granted tools that no longer exist stay visible so they can be removed.
    private var rows: [ToolRow] {
        let listed = (tools?.tools ?? []).map { tool in
            ToolRow(
                id: tool.id,
                title: tool.tool,
                detail: tool.description ?? "",
                tool: tool,
                grant: draft.grants.first { $0.serverID == tool.serverID && $0.tool == tool.tool }
            )
        }
        let known = Set(listed.map(\.id))
        let missing = draft.grants
            .filter { tools != nil && !known.contains("\($0.serverID)/\($0.tool)") }
            .map { grant in
                ToolRow(
                    id: "\(grant.serverID)/\(grant.tool)",
                    title: grant.tool,
                    detail: "This tool is unavailable, so the bot cannot run.",
                    tool: nil,
                    grant: grant
                )
            }
        return listed + missing
    }

    private func toolRow(_ row: ToolRow) -> some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text(row.title)
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(AppStyle.ink)
                if !row.detail.isEmpty {
                    Text(row.detail)
                        .font(.system(size: 12))
                        .foregroundStyle(row.tool == nil ? AppStyle.amber : AppStyle.inkMuted)
                        .lineLimit(2)
                }
                if let tool = row.tool, let grant = row.grant, grant.fingerprint != tool.fingerprint {
                    note("Changed since you allowed it.", warning: true)
                }
            }
            Spacer()
            if let tool = row.tool, let grant = row.grant, grant.fingerprint != tool.fingerprint {
                Button("Allow new version") {
                    setGrant(BotToolAccess(grant: grant).grant(for: tool), for: row)
                }
                .controlSize(.small)
            }
            if let tool = row.tool {
                Picker("Access to \(row.title)", selection: Binding(
                    get: { BotToolAccess(grant: row.grant) },
                    set: { setGrant($0.grant(for: tool), for: row) }
                )) {
                    ForEach(BotToolAccess.allCases) { Text($0.rawValue).tag($0) }
                }
                .labelsHidden()
                .frame(width: 180)
            } else {
                Button("Remove") { setGrant(nil, for: row) }
                    .controlSize(.small)
            }
        }
        .padding(14)
    }

    private var limits: some View {
        VStack(alignment: .leading, spacing: 12) {
            AppSectionLabel("Limits")
            HStack(alignment: .top, spacing: 12) {
                limit("Steps per run", \.maxSteps)
                limit("Tool calls per run", \.maxToolCalls)
                limit("Tokens per day", \.maxTokensPerDay)
            }
        }
    }

    private func limit(_ title: String, _ path: WritableKeyPath<BotBudget, Int>) -> some View {
        field(title) {
            TextField(title, value: Binding(
                get: { draft.budget?[keyPath: path] ?? 0 },
                set: { draft.budget?[keyPath: path] = $0 }
            ), format: .number.grouping(.never))
                .textFieldStyle(AppTextFieldStyle())
        }
    }

    private func field(_ title: String, @ViewBuilder content: () -> some View) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(AppStyle.ink)
            content()
        }
    }

    private func note(_ text: String, warning: Bool = false) -> some View {
        Text(text)
            .font(.system(size: 12))
            .foregroundStyle(warning ? AppStyle.amber : AppStyle.inkMuted)
            .fixedSize(horizontal: false, vertical: true)
    }

    private var models: [String] {
        let names = appState.botModels.map(\.name)
        return draft.model.isEmpty || names.contains(draft.model) ? names : [draft.model] + names
    }

    private var selectedModel: CatalogModel? {
        appState.botModels.first { $0.name == draft.model }
    }

    private var needsTools: Bool {
        draft.fileRoot != nil || !draft.grants.isEmpty || (draft.web ?? .off) != .off
            || draft.teammates?.isEmpty == false
    }
    private var otherBots: [BotSummary] {
        (appState.bots.overview?.bots ?? []).filter { $0.id != draft.id }
    }
    private var chosenTeammates: [BotSummary] {
        otherBots.filter { draft.teammates?.contains($0.id) == true }
    }
    private var hasConnectors: Bool { appState.mcpServers.contains(where: \.enabled) }
    private var timezone: String { draft.schedule.timezone ?? TimeZone.current.identifier }

    private var isValid: Bool {
        !draft.name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && !draft.instructions.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && !draft.model.isEmpty
            && (!needsFolder || draft.fileRoot != nil)
            && (draft.schedule.kind != .interval || interval.count > 0)
            && (draft.schedule.kind != .daily || !draft.schedule.weekdays.isEmpty)
    }

    /// Settings an older server would reject stay nil, which hides them and leaves
    /// them out when saving.
    private func offerNewerSettings() {
        guard draft.id == nil, appState.bots.notifier.isSupported == true else { return }
        draft.teammates = draft.teammates ?? []
        draft.web = draft.web ?? .off
        draft.notify = draft.notify ?? true
        guard appState.bots.overview?.settings.supportsBrowser == true else { return }
        draft.browser = draft.browser ?? .off
        draft.thinking = draft.thinking ?? .off
        if appState.imageModel != nil { draft.images = draft.images ?? false }
        guard appState.bots.overview?.settings.supportsMac == true else { return }
        draft.mac = draft.mac ?? .off
    }

    private func setGrant(_ grant: BotToolGrant?, for row: ToolRow) {
        draft.grants.removeAll { "\($0.serverID)/\($0.tool)" == row.id }
        if let grant { draft.grants.append(grant) }
    }

    private func loadTools() async {
        guard hasConnectors || !draft.grants.isEmpty else {
            tools = BotToolsResponse()
            return
        }
        do {
            tools = try await appState.bots.tools(using: appState.api)
        } catch is CancellationError {
        } catch {
            toolError = error.localizedDescription
        }
    }

    private func chooseFolder() {
        if let folder = BotFolderPanel.choose() { setFolder(folder) }
    }

    private func setFolder(_ folder: String?) {
        guard folder != draft.fileRoot else { return }
        draft.fileRoot = folder
        // What was allowed for one folder says nothing about another.
        draft.files = nil
        draft.filesAsk = nil
    }

    /// A bot that is saved already says so. For a new one, any other bot does.
    private var supportsFileAccess: Bool {
        appState.bots.overview?.bots.contains { $0.files != nil } == true
    }

    private func submit() {
        var result = draft
        // A teammate that has since been deleted would make the server refuse the bot.
        if draft.teammates != nil { result.teammates = chosenTeammates.map(\.id) }
        switch draft.schedule.kind {
        case .manual:
            result.schedule = BotSchedule()
        case .interval:
            result.schedule = BotSchedule(kind: .interval, everySeconds: interval.seconds)
        case .daily:
            result.schedule = BotSchedule(
                kind: .daily,
                at: BotClock.text(time),
                weekdays: draft.schedule.weekdays,
                timezone: timezone
            )
        }
        isSaving = true
        Task {
            _ = await save(result)
            isSaving = false
        }
    }
}

/// Plain warnings about access that is riskier than it looks.
enum BotRisk {
    private static let longPath = 60
    private static let longHost = 40

    /// Opening an address tells its site everything in it, so a misled bot can leak
    /// text through one that looks harmless.
    static func address(_ address: String) -> String? {
        let parts = URLComponents(string: address)
        let isPlain = parts.map {
            ($0.percentEncodedQuery ?? "").isEmpty
                && $0.percentEncodedPath.count <= longPath
                && ($0.percentEncodedHost ?? "").count <= longHost
        }
        guard isPlain != true else { return nil }
        return "This address carries extra text, and the site receives all of it. "
            + "Read it to the end, and deny it if any part could come from your files, notes, or messages."
    }

    static func files(_ draft: BotDraft) -> String? {
        guard draft.fileRoot != nil, let files = draft.files, files != .read, draft.filesAsk == false else { return nil }
        let act = files == .run ? "change files and run commands" : "change files"
        return "Text it reads can contain hidden instructions, and it will \(act) in this folder without asking you. "
            + "Use this for folders you have a copy of."
    }

    static func web(_ draft: BotDraft, teammates: [BotSummary] = []) -> String? {
        guard let web = draft.web, web != .off else { return nil }
        let asks = web != .allow
        if draft.fileRoot != nil {
            return asks
                ? "A page can contain hidden instructions, and a web address can carry text from your files. "
                    + "Before you approve a page, check that its address contains nothing private."
                : "A page can contain hidden instructions that get this bot to put text from your files "
                    + "in a web address, which sends it to a stranger. Choose “Ask each time” if the files are private."
        }
        if !draft.grants.isEmpty {
            return "A page can contain hidden instructions that get this bot to misuse the tools you allow. "
                + "Keep tools that touch anything private on “Ask me every time”."
        }
        let exposed = teammates.filter { $0.fileRoot != nil || !$0.grants.isEmpty }.map(\.name)
        guard !exposed.isEmpty else { return nil }
        return "A page can contain hidden instructions that this bot passes on. "
            + "\(exposed.formatted(.list(type: .and))) can use files or tools."
    }
}

/// Converts between the server's HH:MM and the date a time picker edits.
enum BotClock {
    static let morning = date("08:30") ?? .now

    static func date(_ text: String?) -> Date? {
        let parts = (text ?? "").split(separator: ":").compactMap { Int($0) }
        guard parts.count == 2 else { return nil }
        return Calendar.current.date(
            bySettingHour: parts[0], minute: parts[1], second: 0, of: .now
        )
    }

    static func text(_ date: Date) -> String {
        let parts = Calendar.current.dateComponents([.hour, .minute], from: date)
        return String(format: "%02d:%02d", parts.hour ?? 0, parts.minute ?? 0)
    }
}
