import AppKit
import SwiftData
import SwiftUI
import UniformTypeIdentifiers

@MainActor
private final class ToolApprovalCoordinator: ObservableObject {
    @Published private(set) var approval: ToolApproval?
    private var continuation: CheckedContinuation<Bool, Never>?

    func request(_ approval: ToolApproval) async -> Bool {
        await withCheckedContinuation { continuation in
            self.continuation = continuation
            self.approval = approval
        }
    }

    func resolve(_ approved: Bool) {
        guard let continuation else {
            approval = nil
            return
        }
        self.continuation = nil
        approval = nil
        continuation.resume(returning: approved)
    }
}

private typealias CodingTools = (service: any CodingToolService, toolbox: CodingToolbox)

struct ChatView: View {
    private static let loopRequest = "You were repeating the same text, so it was stopped. Do not go over it again. Make the next tool call that moves the work forward, or give your final answer."
    private static let maximumLoopRetries = 2
    /// How often the output of a running command is shown.
    private static let outputInterval: TimeInterval = 0.2
    private static let maximumLiveOutput = 20_000
    /// Asking again and again about one command would wear a person down.
    private static let maximumSandboxQuestions = 5
    private static let bottomAnchor = "machboost-chat-bottom"

    @Environment(AppState.self) private var appState
    @Environment(\.modelContext) private var modelContext
    @Bindable var conversation: Conversation

    @State private var draft = ""
    @State private var generationTask: Task<Void, Never>?
    @State private var activeRequestID: String?
    @State private var activeAssistant: ChatMessage?
    @State private var isImporting = false
    @State private var isAddingWorkspace = false
    @State private var showsGenerationControls = false
    @State private var showsReasoningControls = false
    @State private var showsModelBrowser = false
    @State private var modelSearch = ""
    @State private var modelFilter = ModelBrowserFilter.all
    @State private var hubModels: [CatalogModel] = []
    @State private var isSearchingHub = false
    @State private var hubSearchTask: Task<Void, Never>?
    @State private var pendingModelDownload: CatalogModel?
    @StateObject private var toolApproval = ToolApprovalCoordinator()
    @StateObject private var sandboxQuestions = SandboxQuestions()
    @State private var sandboxStatus: CodingSandboxStatus?
    @State private var pendingPermissionMode: CodingPermissionMode?
    @State private var isCompactingContext = false
    @State private var showsContextSummary = false
    @State private var showsWorkspaceChanges = false
    @State private var workspaceChangeScope = WorkspaceChangeScope.conversation
    @State private var workspaceChanges = WorkspaceChangeSet.empty
    @State private var isRefreshingWorkspaceChanges = false
    @State private var workspaceChangesTask: Task<Void, Never>?
    @State private var isPreparingCodingPrefix = false
    @State private var codingPrefixRequestID: String?
    @State private var codingToolbox: CodingToolbox?
    @State private var maxTokensDraft = ""
    @State private var summaryThresholdDraft = "90"
    @FocusState private var composerIsFocused: Bool
    @AppStorage("machboost.chat.maxTokens") private var maxTokens = 0
    @AppStorage("machboost.chat.optionalOutputLimitMigrated") private var optionalOutputLimitMigrated = false
    @AppStorage("machboost.chat.temperature") private var temperature = 0.2
    @AppStorage("machboost.chat.reasoningStrength") private var reasoningStrength = "auto"
    @AppStorage("machboost.chat.extensionToolsEnabled") private var extensionToolsEnabled = false
    @AppStorage("machboost.chat.picturesEnabled") private var picturesEnabled = false
    @AppStorage("machboost.chat.repositoryContextEnabled") private var repositoryContextEnabled = false
    @AppStorage("machboost.chat.showReasoning") private var showReasoning = true
    @AppStorage("machboost.chat.autoSummarize") private var autoSummarize = true
    @AppStorage("machboost.chat.summaryThreshold") private var summaryThreshold = 90
    @AppStorage("machboost.chat.codingMode") private var codingMode = true
    @AppStorage("machboost.chat.permissionMode") private var permissionModeValue =
        CodingPermissionMode.automatic.rawValue
    @AppStorage("machboost.chat.routeMode") private var routeModeValue =
        ChatRouteMode.localOnly.rawValue
    @AppStorage("machboost.chat.providerID") private var providerID = ""
    @AppStorage("machboost.chat.providerModel") private var providerModel = ""

    var body: some View {
        responsiveChatSurface
        .fileImporter(
            isPresented: $isImporting,
            allowedContentTypes: [.image, .plainText, .sourceCode, .folder, .commaSeparatedText, .html]
                + AttachmentStore.documentTypes,
            allowsMultipleSelection: true,
            onCompletion: importAttachments
        )
        .confirmationDialog(
            "Download model?",
            isPresented: Binding(
                get: { pendingModelDownload != nil },
                set: { if !$0 { pendingModelDownload = nil } }
            )
        ) {
            Button("Download") {
                guard let model = pendingModelDownload else { return }
                pendingModelDownload = nil
                Task { await appState.pull(model: model.name) }
            }
            Button("Cancel", role: .cancel) {
                pendingModelDownload = nil
            }
        } message: {
            if let model = pendingModelDownload {
                Text(downloadMessage(for: model))
            }
        }
        .sheet(item: Binding(
            get: { toolApproval.approval },
            set: { if $0 == nil { resolveToolApproval(false) } }
        )) { approval in
            ToolApprovalView(approval: approval, answer: resolveToolApproval)
        }
        .sheet(item: Binding(
            get: { sandboxQuestions.question },
            set: { if $0 == nil { sandboxQuestions.answer(nil) } }
        )) { question in
            SandboxQuestionView(question: question, answer: sandboxQuestions.answer)
        }
        .confirmationDialog(
            "Bypass repository permissions?",
            isPresented: Binding(
                get: { pendingPermissionMode == .bypass },
                set: { if !$0 { pendingPermissionMode = nil } }
            )
        ) {
            Button("Enable Bypass", role: .destructive) {
                permissionModeValue = CodingPermissionMode.bypass.rawValue
                pendingPermissionMode = nil
            }
            Button("Cancel", role: .cancel) {
                pendingPermissionMode = nil
            }
        } message: {
            Text("MachBoost will approve every tool automatically: file changes, commands, and web pages. File tools and commands stay inside the selected repository, unless you turned the sandbox off. Then a command can do anything you can do in Terminal.")
        }
        .onAppear {
            migrateOptionalOutputLimit()
            summaryThreshold = ConversationCompaction.clampedThreshold(summaryThreshold)
            selectAvailableModelIfNeeded()
            selectAvailableProviderIfNeeded()
            activateSelectedInferenceHost()
#if DEBUG
            if let mode = ProcessInfo.processInfo.environment["MACHBOOST_UI_TEST_PERMISSION_MODE"],
               CodingPermissionMode(rawValue: mode) != nil {
                permissionModeValue = mode
            }
#endif
        }
        .onChange(of: selectableModels.map(\.name)) {
            selectAvailableModelIfNeeded()
        }
        .onChange(of: modelSearch) { _, value in
            scheduleHubSearch(value)
        }
        .onChange(of: appState.providers.map { "\($0.id):\($0.models.joined(separator: ",")):\($0.hasSecret)" }) {
            selectAvailableProviderIfNeeded()
        }
        .onChange(of: conversation.workspaceID) {
            workspaceChangeScope = .conversation
            workspaceChanges = .empty
            if showsWorkspaceChanges {
                refreshWorkspaceChanges()
            }
        }
        .onChange(of: reasoningOptions.isAvailable) {
            if !reasoningOptions.isAvailable {
                showsReasoningControls = false
            }
        }
        .onChange(of: workspaceChangeScope) {
            if showsWorkspaceChanges {
                refreshWorkspaceChanges()
            }
        }
        .onDisappear {
            stop()
            cancelCodingPrefixPreparation()
            workspaceChangesTask?.cancel()
            hubSearchTask?.cancel()
        }
        .task(id: selectedWorkspace?.path) {
            codingToolbox = nil
            guard codingSessionAvailable, let selectedWorkspace else { return }
            // Problems are reported when the tools are needed.
            _ = try? await openCodingTools(selectedWorkspace)
        }
        .task(id: codingWarmupKey) {
            await prepareCodingPrefixIfNeeded()
        }
    }

    private var responsiveChatSurface: some View {
        GeometryReader { geometry in
            HStack(spacing: 0) {
                chatSurface
                    .frame(minWidth: 0, maxWidth: .infinity)

                if showsWorkspaceChanges, geometry.size.width >= 920 {
                    Divider()
                    workspaceChangesPanel
                        .frame(width: min(400, geometry.size.width * 0.36))
                        .transition(.move(edge: .trailing))
                }
            }
            .sheet(isPresented: Binding(
                get: { showsWorkspaceChanges && geometry.size.width < 920 },
                set: { if !$0 { showsWorkspaceChanges = false } }
            )) {
                workspaceChangesPanel
                    .frame(width: 560, height: 620)
            }
        }
        .animation(.easeInOut(duration: 0.18), value: showsWorkspaceChanges)
    }

    @ViewBuilder
    private var workspaceChangesPanel: some View {
        if let workspace = selectedWorkspace {
            WorkspaceChangesView(
                snapshot: workspaceChanges,
                workspaceRoot: workspace.path,
                isRefreshing: isRefreshingWorkspaceChanges,
                scope: $workspaceChangeScope,
                onRefresh: { refreshWorkspaceChanges() },
                onClose: { showsWorkspaceChanges = false }
            )
        } else {
            ContentUnavailableView(
                "No repository selected",
                systemImage: "folder.badge.questionmark"
            )
        }
    }

    private var chatSurface: some View {
        VStack(spacing: 0) {
            header
            messageList
            contextStrip
            composer
        }
        .background(AppStyle.canvas)
    }

    private var header: some View {
        GeometryReader { geometry in
            let compact = geometry.size.width < 980
            let narrow = geometry.size.width < 640
            HStack(spacing: compact ? 8 : 12) {
                Button {
                    showsModelBrowser.toggle()
                } label: {
                    HStack(spacing: 9) {
                        AppIconTile(symbol: showsPaidModelSelection ? "cloud" : modelIcon(selectedModel), size: 32)
                        VStack(alignment: .leading, spacing: 1) {
                            Text(showsPaidModelSelection ? effectiveProviderModel : (selectedModel?.displayName ?? conversation.model))
                                .font(.system(size: 13, weight: .semibold))
                                .lineLimit(1)
                            if showsPaidModelSelection, let selectedProvider {
                                Text("\(selectedProvider.name) \u{00b7} Paid API")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                            } else if let selectedModel {
                                Text(modelSubtitle(selectedModel))
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                            }
                        }
                        Spacer(minLength: 4)
                        Image(systemName: "chevron.down")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(.secondary)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(AppRowButtonStyle(selected: showsModelBrowser))
                .padding(.horizontal, 8)
                .frame(
                    width: narrow ? min(220, geometry.size.width * 0.48) : (compact ? 270 : 320),
                    height: 48
                )
                .background(AppStyle.surface, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                .overlay {
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .strokeBorder(showsModelBrowser ? AppStyle.inkFaint : AppStyle.line, lineWidth: 1)
                }
                .accessibilityIdentifier("chat-model-picker")
                .popover(isPresented: $showsModelBrowser, arrowEdge: .bottom) {
                    modelBrowser
                }

                workspaceMenu(compact: narrow)
                    .frame(maxWidth: narrow ? 40 : 200)

                Spacer(minLength: 0)

                if !compact, isCompactingContext {
                    ProgressView().controlSize(.small)
                        .help("Summarizing conversation")
                } else if !compact, isPreparingCodingPrefix {
                    ProgressView().controlSize(.small)
                        .help("Preparing Dev mode")
                }

                inferenceHostMenu(compact: compact)
                    .frame(maxWidth: compact ? 34 : 170)

                routeMenu(compact: compact)

                Button {
                    showsGenerationControls.toggle()
                } label: {
                    Image(systemName: "slider.horizontal.3")
                }
                .buttonStyle(AppIconButtonStyle(selected: showsGenerationControls))
                .accessibilityLabel("Generation controls")
                .help("Generation controls")
                .popover(isPresented: $showsGenerationControls, arrowEdge: .bottom) {
                    generationControls
                }

                if codingSessionAvailable {
                    Divider().frame(height: 20)
                    Button {
                        showsWorkspaceChanges.toggle()
                        if showsWorkspaceChanges {
                            refreshWorkspaceChanges()
                        }
                    } label: {
                        Image(systemName: "doc.text.magnifyingglass")
                    }
                    .buttonStyle(AppIconButtonStyle(selected: showsWorkspaceChanges))
                    .accessibilityLabel("Workspace changes")
                    .accessibilityIdentifier("workspace-changes-toggle")
                    .help(showsWorkspaceChanges ? "Hide changes panel" : "Review workspace changes")
                }
            }
            .padding(.horizontal, compact ? 10 : 16)
            .frame(maxHeight: .infinity)
        }
        .frame(height: 68)
        .background(AppStyle.canvas)
    }

    private var modelBrowser: some View {
        VStack(spacing: 0) {
            HStack {
                Text("Choose a model")
                    .font(AppStyle.display(20))
                    .kerning(-0.4)
                Spacer()
                AppBadge("\(browsableModels.count + browsablePaidModels.count) models")
            }
            .padding(.horizontal, 16)
            .padding(.top, 16)
            HStack(spacing: 8) {
                ModelSearchField(
                    text: $modelSearch,
                    placeholder: "Search models",
                    accessibilityIdentifier: "model-search-field"
                )
                .frame(height: 30)
                if isSearchingHub || (modelFilter == .online && appState.isRefreshingProviders) {
                    ProgressView()
                        .controlSize(.small)
                } else {
                    Button {
                        Task {
                            await appState.refreshProviders()
                            if modelFilter != .online { await appState.refreshAll() }
                        }
                        scheduleHubSearch(modelSearch)
                    } label: {
                        Image(systemName: "arrow.clockwise")
                    }
                    .buttonStyle(AppIconButtonStyle())
                    .help("Refresh model catalog")
                }
            }
            .padding(14)

            AppSegmentedPicker(
                "Model filter",
                selection: $modelFilter,
                options: ModelBrowserFilter.allCases.map { .init(value: $0, title: $0.title) }
            )
            .controlSize(.small)
            .padding(.horizontal, 14)
            .padding(.bottom, 12)

            Divider()

            if browsableModels.isEmpty && browsablePaidModels.isEmpty {
                if modelFilter == .online {
                    ContentUnavailableView {
                        Label(appState.isRefreshingProviders ? "Loading online models" : "No online models", systemImage: "cloud")
                    } description: {
                        Text(appState.providerError ?? (modelSearch.isEmpty ? "No configured provider models." : "No matching online models."))
                    } actions: {
                        Button("Refresh") { Task { await appState.refreshProviders() } }
                    }
                    .frame(maxWidth: .infinity, minHeight: 260)
                } else {
                    ContentUnavailableView.search(text: modelSearch)
                        .frame(maxWidth: .infinity, minHeight: 260)
                }
            } else {
                ScrollView {
                    LazyVStack(spacing: 4) {
                        if !browsablePaidModels.isEmpty {
                            AppSectionLabel("Paid API")
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(8)
                            ForEach(browsablePaidModels) { choice in
                                paidModelBrowserRow(choice)
                            }
                        }
                        if !browsableModels.isEmpty {
                            AppSectionLabel("Local & connected models")
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(8)
                        }
                        ForEach(browsableModels) { model in
                            modelBrowserRow(model)
                        }
                    }
                    .padding(8)
                }
            }

            Divider()
            HStack {
                Label(
                    modelFilter == .online ? "\(browsablePaidModels.count) online models" : "\(browsableModels.filter(\.cached).count) ready on \(appState.inferenceLabel)",
                    systemImage: modelFilter == .online ? "cloud" : "checkmark.circle"
                )
                .font(.caption)
                .foregroundStyle(.secondary)
                Spacer()
                AppStatusChip(
                    modelFilter == .online ? "API providers" : (hubModels.isEmpty ? "MLX" : "Hugging Face"),
                    color: modelFilter == .online ? AppStyle.coral : AppStyle.green
                )
            }
            .padding(.horizontal, 12)
            .frame(height: 38)
        }
        .frame(width: 480, height: 520)
        .background(AppStyle.canvas)
        .task {
            if routeMode == .externalOnly || routeMode == .externalFirst { modelFilter = .online }
            await appState.refreshProviders()
        }
        .onChange(of: modelFilter) { _, value in
            if value == .online {
                hubSearchTask?.cancel()
                hubModels = []
                isSearchingHub = false
                modelSearch = ""
                Task { await appState.refreshProviders() }
            }
        }
    }

    private var showsPaidModelSelection: Bool {
        routeMode.usesExternal && selectedProvider != nil
    }

    private var browsablePaidModels: [PaidModelChoice] {
        guard modelFilter == .all || modelFilter == .ready || modelFilter == .online else { return [] }
        return appState.providers.filter(\.enabled).flatMap { provider in
            provider.models.filter { $0 != "*" }.map {
                PaidModelChoice(providerID: provider.id, providerName: provider.name, model: $0, hasSecret: provider.hasSecret)
            }
        }.filter { $0.matches(modelSearch) }
    }

    private func paidModelBrowserRow(_ choice: PaidModelChoice) -> some View {
        Button {
            providerID = choice.providerID
            providerModel = choice.model
            if !routeMode.usesExternal {
                routeModeValue = ChatRouteMode.externalOnly.rawValue
            }
            showsModelBrowser = false
        } label: {
            HStack(spacing: 12) {
                AppIconTile(symbol: "cloud", size: 36)
                VStack(alignment: .leading, spacing: 4) {
                    Text(choice.model).font(.body.weight(.medium)).lineLimit(1)
                    Text(choice.providerName).font(.caption).foregroundStyle(.secondary)
                }
                Spacer(minLength: 8)
                if !choice.hasSecret {
                    Label("API key required", systemImage: "key")
                        .font(.caption)
                        .foregroundStyle(AppStyle.amber)
                } else if showsPaidModelSelection,
                   providerID == choice.providerID, effectiveProviderModel == choice.model {
                    Image(systemName: "checkmark.circle.fill").foregroundStyle(AppStyle.accent)
                }
            }
            .padding(10)
            .contentShape(Rectangle())
        }
        .buttonStyle(AppRowButtonStyle())
        .disabled(!choice.hasSecret)
        .accessibilityIdentifier("paid-model-\(choice.model)")
    }

    private func modelBrowserRow(_ model: CatalogModel) -> some View {
        let loaded = appState.activeLoadedModels.contains {
            $0.model == model.name || $0.model == model.repository
        }
        let download = appState.downloads[model.name]
        let downloading = download != nil
        let selected = model.name == conversation.model || model.repository == conversation.model

        return Button {
            if model.cached {
                if routeMode == .externalOnly {
                    routeModeValue = ChatRouteMode.localOnly.rawValue
                }
                conversation.model = model.name
                conversation.updatedAt = .now
                try? modelContext.save()
                showsModelBrowser = false
            } else if appState.inferenceMode == .local, !downloading {
                pendingModelDownload = model
            }
        } label: {
            HStack(spacing: 12) {
                AppIconTile(
                    symbol: modelIcon(model),
                    color: model.supportsVision ? .teal : AppStyle.accent,
                    size: 36
                )

                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 7) {
                        Text(model.displayName)
                            .font(.body.weight(.medium))
                            .lineLimit(1)
                        if model.recommended {
                            Text("Recommended")
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(AppStyle.green)
                        }
                    }
                    Text(modelSubtitle(model))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                    AppFlowLayout(spacing: 5, rowSpacing: 4) {
                        ForEach(model.capabilities, id: \.self) { capability in
                            AppBadge(capability.capitalized)
                        }
                        if let contextLength = model.contextLength {
                            AppBadge("\(contextLength.formatted()) ctx", color: .teal)
                        }
                    }
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
                }

                Spacer(minLength: 8)

                if let download {
                    VStack(alignment: .trailing, spacing: 4) {
                        if
                            let completed = download.completed,
                            let total = download.total,
                            total > 0
                        {
                            ProgressView(value: Double(completed), total: Double(total))
                                .frame(width: 90)
                            Text("\(Int((Double(completed) / Double(total) * 100).rounded()))%")
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                        } else {
                            ProgressView()
                                .controlSize(.small)
                            Text(download.status ?? "Preparing")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                    }
                    .accessibilityIdentifier("chat-model-download-progress")
                } else if loaded {
                    Label("Loaded", systemImage: "memorychip.fill")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(AppStyle.green)
                } else if selected {
                    Image(systemName: "checkmark")
                        .foregroundStyle(AppStyle.green)
                } else if model.cached {
                    Text("Ready")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                } else {
                    Image(systemName: "arrow.down.circle")
                        .foregroundStyle(.secondary)
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 10)
            .contentShape(Rectangle())
        }
        .buttonStyle(AppRowButtonStyle(selected: selected))
        .accessibilityLabel("\(model.displayName), \(model.cached ? "ready" : "download")")
    }

    private func workspaceMenu(compact: Bool) -> some View {
        Menu {
            Button {
                conversation.workspaceID = nil
                try? modelContext.save()
            } label: {
                Label("No Repository", systemImage: "minus.circle")
            }

            if !appState.workspaces.isEmpty {
                Divider()
                ForEach(appState.workspaces) { workspace in
                    Button {
                        conversation.workspaceID = workspace.id
                        try? modelContext.save()
                    } label: {
                        if conversation.workspaceID == workspace.id {
                            Label(workspace.name, systemImage: "checkmark")
                        } else {
                            Text(workspace.name)
                        }
                    }
                }
            }

            Divider()
            Button(action: chooseWorkspace) {
                Label("Open Repository...", systemImage: "folder.badge.plus")
            }

            if let workspace = selectedWorkspace {
                Button {
                    Task {
                        await appState.reindexWorkspace(id: workspace.id)
                    }
                } label: {
                    Label("Refresh Index", systemImage: "arrow.clockwise")
                }
                .disabled(appState.indexingWorkspaces.contains(workspace.id))

                Button {
                    conversation.workspaceID = nil
                    try? modelContext.save()
                    Task {
                        await appState.removeWorkspace(id: workspace.id)
                    }
                } label: {
                    Label("Remove Repository", systemImage: "trash")
                }
            }
        } label: {
            HStack(spacing: 6) {
                if isAddingWorkspace
                    || selectedWorkspace.map({
                        appState.indexingWorkspaces.contains($0.id)
                    }) == true {
                    ProgressView()
                        .controlSize(.small)
                } else {
                    Image(systemName: "folder")
                }
                if !compact {
                    Text(selectedWorkspace?.name ?? "Repository")
                        .lineLimit(1)
                    if let workspace = selectedWorkspace {
                        Text("\(workspace.fileCount)")
                            .foregroundStyle(AppStyle.inkMuted)
                            .monospacedDigit()
                    }
                    Image(systemName: "chevron.down")
                        .font(.system(size: 8, weight: .semibold))
                        .foregroundStyle(AppStyle.inkMuted)
                }
            }
            .font(.system(size: 12.5, weight: .medium))
            .foregroundStyle(AppStyle.ink)
            .padding(.horizontal, compact ? 9 : 13)
            .frame(height: 32)
            .background(AppStyle.surface, in: Capsule())
            .overlay(Capsule().strokeBorder(AppStyle.line, lineWidth: 1))
            .contentShape(Capsule())
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Repository picker")
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .accessibilityLabel("Repository picker")
        .accessibilityIdentifier("repository-picker")
        .frame(minWidth: 0)
        .help(workspaceHelp)
    }

    private var generationControls: some View {
        Form {
            LabeledContent("Request route", value: routeMode.title)
            if routeMode.usesExternal {
                if let selectedProvider {
                    LabeledContent("Paid API", value: selectedProvider.name)
                    LabeledContent("API model", value: effectiveProviderModel)
                } else if appState.teamIsConnected {
                    LabeledContent("Paid API", value: "Managed by host")
                }
            }
            Divider()
            LabeledContent("Maximum output tokens") {
                TextField("No limit", text: $maxTokensDraft)
                    .multilineTextAlignment(.trailing)
                    .font(.body.monospacedDigit())
                    .frame(width: 96)
                    .onSubmit(commitGenerationControlDrafts)
            }
            Text("Leave blank to stop at the model's end token or the context-window boundary.")
                .font(.caption)
                .foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 6) {
                LabeledContent(
                    "Temperature",
                    value: temperature.formatted(.number.precision(.fractionLength(2)))
                )
                Slider(value: $temperature, in: 0...1, step: 0.05)
            }
            if let contextLength = selectedModel?.contextLength {
                LabeledContent("Context window", value: contextLength.formatted())
            }
            Divider()
            LabeledContent("Estimated context") {
                Text(ConversationCompaction.usageLabel(
                    tokens: estimatedContextTokens,
                    contextLength: contextWindow
                ))
                .monospacedDigit()
            }
            .accessibilityElement(children: .combine)
            .accessibilityIdentifier("context-usage")
            if let promptTokens = effectiveContextMessages.last(where: {
                $0.role == .assistant && $0.promptTokens != nil
            })?.promptTokens {
                LabeledContent("Last request input", value: "\(promptTokens.formatted()) tokens")
            }
            Toggle("Summarize older turns automatically", isOn: $autoSummarize)
                .accessibilityIdentifier("automatic-summary")
            if autoSummarize {
                LabeledContent("Summarize at") {
                    HStack(spacing: 4) {
                        TextField("90", text: $summaryThresholdDraft)
                            .multilineTextAlignment(.trailing)
                            .font(.body.monospacedDigit())
                            .frame(width: 48)
                            .onSubmit(commitGenerationControlDrafts)
                        Text("%")
                            .foregroundStyle(.secondary)
                    }
                }
            }
            Button {
                summarizeNow()
            } label: {
                Label(isCompactingContext ? "Summarizing..." : "Summarize Now", systemImage: "text.append")
            }
            .accessibilityIdentifier("summarize-context")
            .disabled(isGenerating || manualCompactionCandidates.isEmpty)
            Divider()
            Button {
                resetGenerationControls()
            } label: {
                Label("Reset All to Defaults", systemImage: "arrow.counterclockwise")
            }
            .accessibilityIdentifier("reset-generation-defaults")
        }
        .formStyle(.grouped)
        .frame(width: 340)
        .padding(.vertical, 6)
        .onAppear(perform: synchronizeGenerationControlDrafts)
        .onDisappear(perform: commitGenerationControlDrafts)
    }

    private func routeMenu(compact: Bool) -> some View {
        Menu {
            Section("Request route") {
                ForEach(ChatRouteMode.allCases) { mode in
                    Button {
                        routeModeValue = mode.rawValue
                        selectAvailableProviderIfNeeded()
                    } label: {
                        if mode == routeMode {
                            Label(mode.title, systemImage: "checkmark")
                        } else {
                            Label(mode.title, systemImage: mode.icon)
                        }
                    }
                    .disabled(mode.usesExternal && !externalRoutingAvailable)
                }
            }

            if routeMode.usesExternal {
                Divider()
                if availableProviders.isEmpty && appState.teamIsConnected {
                    Text("Paid API configured by host")
                } else if availableProviders.isEmpty {
                    Text("Add an API in Server")
                } else {
                    Section("Paid API model") {
                        ForEach(availableProviders) { provider in
                            Menu(provider.name) {
                                let models = provider.models.filter { $0 != "*" }
                                if models.isEmpty {
                                    providerModelButton(
                                        provider: provider,
                                        model: conversation.model,
                                        title: "Same model name"
                                    )
                                } else {
                                    ForEach(models, id: \.self) { model in
                                        providerModelButton(
                                            provider: provider,
                                            model: model,
                                            title: model
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } label: {
            ChatControlLabel(
                title: routeMode.shortTitle,
                symbol: routeMode.icon,
                selected: routeMode.usesExternal,
                isMenu: true,
                compact: compact
            )
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .frame(height: 32)
        .accessibilityLabel("Inference route")
        .accessibilityValue(routeMode.title)
        .help(routeMode.help)
    }

    private func inferenceHostMenu(compact: Bool) -> some View {
        Menu {
            Section("Run this chat on") {
                ForEach(inferenceHostOptions) { option in
                    Button {
                        selectInferenceHost(option)
                    } label: {
                        if option.id == selectedInferenceHostID {
                            Label(option.name, systemImage: "checkmark")
                        } else {
                            Label(
                                option.name,
                                systemImage: option.id == InferenceHostOption.automaticID
                                    ? "arrow.triangle.branch"
                                    : "desktopcomputer"
                            )
                        }
                    }
                    .disabled(
                        option.id != InferenceHostOption.automaticID
                            && (!option.isOnline || option.detail == "Model unavailable")
                    )
                }
            }
            if let selected = selectedInferenceHostOption {
                Divider()
                Text(selected.detail)
            }
            Text("Falls back only if the preferred device fails before sending output.")
        } label: {
            ChatControlLabel(
                title: selectedInferenceHostOption?.name ?? "Automatic",
                symbol: selectedInferenceHostID == InferenceHostOption.automaticID
                    ? "point.3.connected.trianglepath.dotted" : "desktopcomputer",
                isMenu: true,
                compact: compact
            )
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .frame(height: 32)
        .accessibilityLabel("Preferred inference device")
        .help("Choose the first device for this chat")
    }

    private func providerModelButton(
        provider: ProviderSummary,
        model: String,
        title: String
    ) -> some View {
        Button {
            providerID = provider.id
            providerModel = model
        } label: {
            if provider.id == providerID && model == effectiveProviderModel {
                Label(title, systemImage: "checkmark")
            } else {
                Text(title)
            }
        }
    }

    private var messageList: some View {
        let messages: [ChatMessage] = conversation.orderedMessages
        let scrollSignal = [
            messages.last?.content ?? "",
            messages.last?.reasoningContent ?? "",
            messages.last?.toolCallsJSON ?? "",
            messages.last?.toolActivityJSON ?? "",
        ].joined(separator: "|")

        return ScrollViewReader { (proxy: ScrollViewProxy) in
            ScrollView(.vertical, showsIndicators: true) {
                VStack(alignment: .leading, spacing: 0) {
                    if messages.isEmpty {
                        VStack(spacing: 16) {
                            Image(nsImage: NSImage(named: NSImage.applicationIconName) ?? NSImage())
                                .resizable()
                                .scaledToFit()
                                .frame(width: 64, height: 64)
                                .accessibilityHidden(true)
                            Text("What are we working on?")
                                .font(AppStyle.display(34))
                                .kerning(-1)
                                .foregroundStyle(AppStyle.ink)
                            AppStatusChip(
                                selectedModel?.displayName ?? conversation.model,
                                color: AppStyle.coral
                            )
                            if let workspace = selectedWorkspace {
                                AppBadge(workspace.name, symbol: "folder", color: AppStyle.accent)
                            }
                        }
                        .padding(28)
                        .frame(maxWidth: .infinity, minHeight: 340)
                    } else {
                        ForEach(messages, id: \.id) { message in
                            MessageRow(
                                message: message,
                                showsReasoning: showReasoning,
                                isStreaming: activeAssistant?.id == message.id
                                    && generationTask != nil,
                                workspaceRoot: selectedWorkspace?.path,
                                onEdit: { edit(message) },
                                onRegenerate: regenerateAction(
                                    for: message,
                                    in: messages
                                )
                            )
                            .id(message.id)
                        }
                    }

                    Color.clear
                        .frame(height: 1)
                        .id(Self.bottomAnchor)
                        .accessibilityIdentifier("chat-scroll-bottom")
                }
                .padding(.vertical, 10)
            }
            .defaultScrollAnchor(messages.isEmpty ? .top : .bottom)
            .onAppear {
                proxy.scrollTo(Self.bottomAnchor, anchor: .bottom)
            }
            .onChange(of: conversation.id) {
                proxy.scrollTo(Self.bottomAnchor, anchor: .bottom)
            }
            .onChange(of: messages.count) {
                withAnimation(.easeOut(duration: 0.18)) {
                    proxy.scrollTo(Self.bottomAnchor, anchor: .bottom)
                }
            }
            .task(id: scrollSignal) {
                try? await Task.sleep(for: .milliseconds(100))
                guard !Task.isCancelled else { return }
                proxy.scrollTo(Self.bottomAnchor, anchor: .bottom)
            }
        }
    }

    @ViewBuilder
    private var contextStrip: some View {
        if !conversation.orderedAttachments.isEmpty || conversation.contextSummary != nil {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    if let summaryUpdatedAt = conversation.summaryUpdatedAt {
                        Button { showsContextSummary = true } label: {
                            Label(
                                "Context summarized \(summaryUpdatedAt.formatted(date: .omitted, time: .shortened))",
                                systemImage: "text.append"
                            )
                        }
                        .buttonStyle(.plain)
                        .accessibilityIdentifier("context-summary")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(AppStyle.green)
                        .padding(.horizontal, 10)
                        .frame(height: 28)
                        .background(AppStyle.green.opacity(0.1), in: Capsule())
                        .help("Older messages remain in chat history but the model receives this summary instead")
                        .popover(isPresented: $showsContextSummary) {
                            ScrollView {
                                Text(conversation.contextSummary ?? "")
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .padding(16)
                            }
                            .frame(width: 440, height: 320)
                        }
                    }
                    ForEach(attachedFiles.shown) { attachment in
                        AttachmentChip(attachment: attachment) { remove(attachment) }
                    }
                }
                .padding(.horizontal, 24)
                .padding(.top, 8)
            }
            .frame(maxWidth: 900)
            .frame(maxWidth: .infinity)
        }
    }

    private var composer: some View {
        VStack(alignment: .leading, spacing: 0) {
            VoiceStatus()
            TextField("Message MachBoost", text: $draft, axis: .vertical)
                    .focused($composerIsFocused)
                    .textFieldStyle(.plain)
                    .font(.system(size: 14.5))
                    .lineLimit(1...10)
                    .padding(.horizontal, 18)
                    .padding(.top, 16)
                    .padding(.bottom, 12)
                    .onSubmit {
                        guard !isGenerating else { return }
                        send()
                    }
                    .onAppear {
                        if ProcessInfo.processInfo.environment["MACHBOOST_UI_TESTING"] == "1" {
                            composerIsFocused = true
                        }
                    }

            HStack(alignment: .center, spacing: 8) {
                Button {
                    isImporting = true
                } label: {
                    Image(systemName: "paperclip")
                }
                .buttonStyle(AppIconButtonStyle())
                .accessibilityLabel("Attach files")
                .help("Attach documents, text, code, a folder, or images")

                AppFlowLayout(spacing: 4, rowSpacing: 4) {
                    developerModeButton
                    if codingSessionAvailable {
                        permissionMenu
                        if let sandboxStatus { sandboxMenu(sandboxStatus) }
                    }
                    if reasoningOptions.isAvailable {
                        reasoningButton
                    }
                    if appState.mcpServers.contains(where: \.enabled) {
                        extensionToolsButton
                    }
                    if picturesAvailable {
                        picturesButton
                    }
                    if selectedWorkspace != nil, !codingSessionAvailable {
                        repositoryContextButton
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)

                VoiceButton(text: $draft) { send() }
                Group {
                    if isGenerating {
                        Button {
                            stop()
                        } label: {
                            Image(systemName: "stop.fill")
                                .font(.system(size: 11, weight: .bold))
                                .foregroundStyle(AppStyle.ink)
                                .frame(width: 32, height: 32)
                                .background(AppStyle.inset, in: Circle())
                                .overlay(Circle().strokeBorder(AppStyle.line, lineWidth: 1))
                                .contentShape(Circle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Stop generation")
                        .accessibilityIdentifier("stop-generation")
                        .help("Stop generation")
                        .keyboardShortcut(.escape, modifiers: [])
                    } else {
                        Button {
                            send()
                        } label: {
                            Image(systemName: "arrow.up")
                                .font(.system(size: 13, weight: .bold))
                                .foregroundStyle(AppStyle.onBrand)
                                .frame(width: 32, height: 32)
                                .background(AppStyle.brand, in: Circle())
                                .contentShape(Circle())
                        }
                        .buttonStyle(.plain)
                        .opacity(draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? 0.3 : 1)
                        .disabled(
                            draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        )
                        .accessibilityLabel("Send message")
                        .help("Send")
                        .keyboardShortcut(.return, modifiers: .command)
                    }
                }
                .frame(width: 34, height: 34)
            }
            .padding(.horizontal, 10)
            .padding(.bottom, 10)
        }
        .background(AppStyle.surface, in: RoundedRectangle(cornerRadius: 22, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 22, style: .continuous)
                .strokeBorder(composerIsFocused ? AppStyle.brand.opacity(0.4) : AppStyle.line, lineWidth: 1)
        }
        .shadow(color: .black.opacity(0.07), radius: 20, x: 0, y: 8)
        .animation(.easeOut(duration: 0.15), value: composerIsFocused)
        .modifier(BotColumn())
        .modifier(ReplyReader(reply: replyToRead) { reply in
            let message = conversation.messages.first { $0.id.uuidString == reply.id }
            guard let message, !message.wasCancelled else { return nil }
            return reply.ending(with: message.content)
        })
        .padding(.top, 8)
        .padding(.bottom, 16)
        .background(AppStyle.canvas)
    }

    private var replyToRead: ReplyReader.Reply? {
        activeAssistant.map { .init(id: $0.id.uuidString, text: $0.content) }
    }

    private var reasoningButton: some View {
        Button {
            showsReasoningControls.toggle()
        } label: {
            ChatControlLabel(
                title: reasoningOptions.selection(reasoningStrength)?.title ?? "Off",
                symbol: "brain",
                selected: effectiveReasoningStrength != nil,
                isMenu: true
            )
        }
        .buttonStyle(.plain)
        .fixedSize()
        .accessibilityLabel("Reasoning effort")
        .accessibilityValue(reasoningOptions.selection(reasoningStrength)?.title ?? "Off")
        .accessibilityIdentifier("reasoning-effort-selector")
        .help("Reasoning effort")
        .popover(isPresented: $showsReasoningControls, arrowEdge: .top) {
            reasoningControls
        }
    }

    @ViewBuilder
    private var reasoningControls: some View {
        if reasoningOptions.isAvailable {
            VStack(spacing: 16) {
                HStack(alignment: .top, spacing: 12) {
                    Image(systemName: "brain")
                        .font(.system(size: 18, weight: .medium))
                        .foregroundStyle(AppStyle.accent)
                        .frame(width: 30, height: 30)
                    VStack(alignment: .leading, spacing: 4) {
                        Text(reasoningOptions.selection(reasoningStrength)?.title ?? "Off")
                            .font(.system(size: 18, weight: .semibold))
                        Text(selectedModel?.displayName ?? conversation.model)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(2)
                    }
                    Spacer(minLength: 0)
                    Button {
                        reasoningStrength = reasoningOptions.defaultLevel?.rawValue ?? "off"
                    } label: {
                        Image(systemName: "arrow.counterclockwise")
                    }
                    .buttonStyle(AppIconButtonStyle())
                    .accessibilityLabel("Reset reasoning effort")
                    .help("Reset reasoning effort")
                }

                VStack(spacing: 8) {
                    Slider(
                        value: reasoningSliderSelection,
                        in: 0...Double(reasoningOptions.levels.count - 1),
                        step: 1
                    )
                    .tint(AppStyle.green)
                    .accessibilityLabel("Reasoning level")
                    .accessibilityValue(reasoningOptions.selection(reasoningStrength)?.title ?? "Off")
                    .accessibilityIdentifier("reasoning-effort-slider")

                    HStack(spacing: 0) {
                        ForEach(reasoningOptions.levels) { level in
                            Button {
                                reasoningStrength = level.rawValue
                            } label: {
                                Text(level.title)
                                    .font(.system(size: 11, weight: .medium))
                                    .foregroundStyle(
                                        reasoningOptions.selection(reasoningStrength) == level
                                            ? AppStyle.accent : Color.secondary
                                    )
                                    .frame(maxWidth: .infinity, minHeight: 24)
                                    .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel("\(level.title) reasoning")
                            .accessibilityAddTraits(
                                reasoningOptions.selection(reasoningStrength) == level ? .isSelected : []
                            )
                        }
                    }
                }

                Divider()
                Toggle("Show reasoning", isOn: $showReasoning)
                    .controlSize(.small)
                    .font(.caption)
            }
            .padding(16)
            .frame(width: 300)
        }
    }

    private var developerModeButton: some View {
        Button {
            guard selectedWorkspace != nil else {
                codingMode = true
                chooseWorkspace()
                return
            }
            guard selectedModel?.supportsTools == true || uiTestCodingFixtureEnabled else {
                appState.presentedError = "Choose a model with tool support to use Dev mode."
                return
            }
            codingMode.toggle()
            if !codingMode {
                showsWorkspaceChanges = false
            }
        } label: {
            ChatControlLabel(title: "Dev mode", symbol: "terminal", selected: codingSessionAvailable)
        }
        .buttonStyle(.plain)
        .fixedSize()
        .accessibilityLabel("Developer mode")
        .accessibilityValue(codingSessionAvailable ? "On" : "Off")
        .help(
            selectedWorkspace == nil
                ? "Choose a repository and enable developer tools"
                : "Allow the model to inspect and edit the selected repository"
        )
    }

    private var extensionToolsButton: some View {
        Button {
            extensionToolsEnabled.toggle()
        } label: {
            ChatControlLabel(
                title: "Tools", symbol: "wrench.and.screwdriver",
                selected: extensionToolsEnabled, tint: .teal
            )
        }
        .buttonStyle(.plain)
        .fixedSize()
        .accessibilityLabel("Connected tools")
        .accessibilityValue(extensionToolsEnabled ? "On" : "Off")
        .help("Allow this chat to search and call enabled MCP connectors")
    }

    /// Pictures are made and kept on this Mac, so only its own models are offered the tool.
    private var picturesAvailable: Bool { appState.inferenceMode == .local && appState.canMakeImages }
    private var makesPictures: Bool { picturesEnabled && picturesAvailable }

    private var picturesButton: some View {
        Button {
            picturesEnabled.toggle()
        } label: {
            ChatControlLabel(title: "Pictures", symbol: "photo", selected: picturesEnabled, tint: .teal)
        }
        .buttonStyle(.plain)
        .fixedSize()
        .accessibilityLabel("Pictures")
        .accessibilityValue(picturesEnabled ? "On" : "Off")
        .accessibilityIdentifier("chat-pictures")
        .help("Let this chat make pictures on this Mac")
    }

    private var repositoryContextButton: some View {
        Button {
            repositoryContextEnabled.toggle()
        } label: {
            ChatControlLabel(
                title: "Repo context", symbol: "text.magnifyingglass",
                selected: repositoryContextEnabled, tint: .teal
            )
        }
        .buttonStyle(.plain)
        .fixedSize()
        .accessibilityLabel("Repository context")
        .accessibilityValue(repositoryContextEnabled ? "On" : "Off")
        .help("Retrieve relevant repository text for this chat")
    }

    private func sandboxMenu(_ status: CodingSandboxStatus) -> some View {
        CodingSandboxMenu(
            status: status,
            setActive: { active in
                guard let selectedWorkspace else { return }
                CodingSandboxChoices().setConfined(active, selectedWorkspace.path)
                Task { _ = try? await openCodingTools(selectedWorkspace) }
            },
            forget: {
                guard let selectedWorkspace else { return }
                Task { sandboxStatus = try? await openCodingTools(selectedWorkspace).service.forgetSandboxAccess() }
            }
        )
    }

    private var permissionMenu: some View {
        Menu {
            ForEach(CodingPermissionMode.allCases) { mode in
                Button {
                    selectPermissionMode(mode)
                } label: {
                    if mode == permissionMode {
                        Label(mode.title, systemImage: "checkmark")
                    } else {
                        Label(mode.title, systemImage: mode.icon)
                    }
                }
            }
        } label: {
            ChatControlLabel(
                title: permissionMode.title,
                symbol: permissionMode.icon,
                selected: permissionMode == .bypass,
                tint: .orange,
                isMenu: true
            )
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .frame(height: 32)
        .accessibilityLabel("Coding permission mode")
        .accessibilityValue(permissionMode.title)
        .accessibilityIdentifier("coding-permission-mode")
        .help("Choose how repository tool permissions are handled")
    }

    private var selectableModels: [CatalogModel] {
        appState.activeCatalog
            .filter {
                $0.cached
                    && $0.support == "ready"
                    && ($0.backend.hasPrefix("mlx") || $0.backend == "dflash")
            }
            .sorted { lhs, rhs in
                if lhs.recommended != rhs.recommended { return lhs.recommended }
                return lhs.displayName < rhs.displayName
            }
    }

    private var browsableModels: [CatalogModel] {
        let query = modelSearch.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        var seen: Set<String> = []
        let combined = (appState.activeCatalog + hubModels).filter { model in
            let identity = model.repository ?? model.name
            return seen.insert(identity).inserted
        }
        return combined
            .filter { model in
                guard
                    model.support == "ready" || model.support == "unverified",
                    model.backend.hasPrefix("mlx") || model.backend == "dflash"
                else {
                    return false
                }
                let matchesSearch = query.isEmpty
                    || model.name.lowercased().contains(query)
                    || model.displayName.lowercased().contains(query)
                    || (model.repository?.lowercased().contains(query) ?? false)
                guard matchesSearch else { return false }
                switch modelFilter {
                case .online:
                    return false
                case .all:
                    return true
                case .ready:
                    return model.cached
                case .loaded:
                    return appState.activeLoadedModels.contains {
                        $0.model == model.name || $0.model == model.repository
                    }
                case .vision:
                    return model.supportsVision
                case .tools:
                    return model.supportsTools
                }
            }
            .sorted { lhs, rhs in
                if lhs.cached != rhs.cached { return lhs.cached }
                if lhs.recommended != rhs.recommended { return lhs.recommended }
                return lhs.displayName.localizedCaseInsensitiveCompare(rhs.displayName)
                    == .orderedAscending
            }
    }

    private func scheduleHubSearch(_ value: String) {
        hubSearchTask?.cancel()
        let query = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard modelFilter != .online, query.count >= 2, appState.inferenceMode == .local else {
            hubModels = []
            isSearchingHub = false
            return
        }
        isSearchingHub = true
        hubSearchTask = Task {
            try? await Task.sleep(for: .milliseconds(300))
            guard !Task.isCancelled else { return }
            let models = await appState.searchHubModels(query: query)
            guard !Task.isCancelled else { return }
            hubModels = models
            isSearchingHub = false
        }
    }

    private var isGenerating: Bool { activeRequestID != nil }

    private var selectedInferenceHostID: String {
        conversation.preferredInferenceHostID ?? InferenceHostOption.automaticID
    }

    private var inferenceHostOptions: [InferenceHostOption] {
        appState.inferenceHostOptions(for: conversation.model)
    }

    private var selectedInferenceHostOption: InferenceHostOption? {
        inferenceHostOptions.first { $0.id == selectedInferenceHostID }
            ?? inferenceHostOptions.first
    }

    private var codingWarmupKey: String {
        guard codingSessionAvailable else { return "off" }
        return [
            conversation.model,
            permissionMode.rawValue,
            selectedInferenceHostID,
            appState.inferenceMode.rawValue,
        ].joined(separator: "|")
    }

    private var conversationAffinityKey: String {
        "conversation:\(conversation.id.uuidString.lowercased())"
    }

    private var routeMode: ChatRouteMode {
        ChatRouteMode(rawValue: routeModeValue) ?? .localOnly
    }

    private var availableProviders: [ProviderSummary] {
        appState.providers.filter { $0.enabled && $0.hasSecret }
    }

    private var selectedProvider: ProviderSummary? {
        availableProviders.first { $0.id == providerID }
    }

    private var externalRoutingAvailable: Bool {
        appState.teamIsConnected || !availableProviders.isEmpty
    }

    private var effectiveProviderModel: String {
        guard let selectedProvider else { return providerModel }
        if selectedProvider.models.contains(providerModel) { return providerModel }
        return selectedProvider.models.first { $0 != "*" } ?? conversation.model
    }

    private func requestExtensions(memory: String? = nil) -> ChatRequest.Extensions {
        let mode = routeMode.usesExternal && !externalRoutingAvailable
            ? ChatRouteMode.localOnly
            : routeMode
        let remote = appState.teamIsConnected && selectedProvider == nil
        return .init(
            route: .init(
                mode: mode.rawValue,
                providerID: remote || !mode.usesExternal ? nil : selectedProvider?.id,
                model: remote || !mode.usesExternal ? nil : effectiveProviderModel
            ),
            memory: memory,
            // The app sends its local reusable instructions explicitly so
            // they follow a request to whichever shared host wins routing.
            skills: "off"
        )
    }

    private var selectedModel: CatalogModel? {
        appState.model(
            named: conversation.model,
            preferredHostID: conversation.preferredInferenceHostID
        )
    }

    private var selectedModelRequiresReasoning: Bool {
        let identifiers = [
            conversation.model,
            selectedModel?.repository ?? "",
            selectedModel?.sourceRepository ?? "",
        ]
        return identifiers.contains { $0.lowercased().contains("muse-glimmer") }
    }

    private var reasoningOptions: ReasoningOptions {
        ReasoningOptions(
            supportsReasoning: selectedModel?.supportsReasoning == true
                && (routeMode == .localOnly || routeMode == .localFirst),
            requiresReasoning: selectedModelRequiresReasoning
        )
    }

    private var reasoningSliderSelection: Binding<Double> {
        Binding(
            get: {
                let level = reasoningOptions.selection(reasoningStrength)
                return Double(reasoningOptions.levels.firstIndex(where: { $0 == level }) ?? 0)
            },
            set: { value in
                guard value.isFinite else { return }
                let levels = reasoningOptions.levels
                guard !levels.isEmpty else { return }
                let index = Int(min(max(value.rounded(), 0), Double(levels.count - 1)))
                reasoningStrength = levels[index].rawValue
            }
        )
    }

    private var effectiveReasoningStrength: String? {
        reasoningOptions.strength(reasoningStrength)
    }

    private var selectedWorkspace: WorkspaceSummary? {
        appState.workspace(id: conversation.workspaceID)
    }

    private var permissionMode: CodingPermissionMode {
        CodingPermissionMode(rawValue: permissionModeValue) ?? .automatic
    }

    private var codingSessionAvailable: Bool {
        codingMode
            && selectedWorkspace != nil
            && (selectedModel?.supportsTools == true || uiTestCodingFixtureEnabled)
    }

    private var workspaceHelp: String {
        guard let workspace = selectedWorkspace else {
            return "Choose a repository for local code search"
        }
        let revision = workspace.revision.map { " at \($0)" } ?? ""
        return "\(workspace.fileCount) indexed files\(revision)"
    }

    private func selectAvailableModelIfNeeded() {
        guard
            !selectableModels.contains(where: {
                $0.name == conversation.model || $0.repository == conversation.model
            }),
            let model = selectableModels.first
        else {
            return
        }
        conversation.model = model.name
        conversation.updatedAt = .now
        try? modelContext.save()
    }

    private func selectPermissionMode(_ mode: CodingPermissionMode) {
        if mode == .bypass, permissionMode != .bypass {
            pendingPermissionMode = mode
        } else {
            permissionModeValue = mode.rawValue
        }
    }

    private func selectInferenceHost(_ option: InferenceHostOption) {
        conversation.preferredInferenceHostID = option.id == InferenceHostOption.automaticID
            ? nil
            : option.id
        conversation.updatedAt = .now
        try? modelContext.save()
        if option.id == InferenceHostOption.localID {
            appState.useLocalInference()
        } else if let id = UUID(uuidString: option.id),
                  let profile = appState.teamHosts.first(where: { $0.id == id }) {
            appState.selectTeamHost(profile)
        } else if option.id == InferenceHostOption.automaticID,
                  !appState.teamHosts.isEmpty {
            Task { await appState.useTeamInference() }
        }
    }

    private func activateSelectedInferenceHost() {
        guard let option = selectedInferenceHostOption else { return }
        if option.id == InferenceHostOption.localID {
            appState.useLocalInference()
        } else if let id = UUID(uuidString: option.id),
                  let profile = appState.teamHosts.first(where: { $0.id == id }) {
            appState.selectTeamHost(profile)
        } else if option.id == InferenceHostOption.automaticID,
                  !appState.teamHosts.isEmpty {
            Task { await appState.useTeamInference() }
        }
    }

    /// The tools for the selected repository, started if they are not running.
    private func openCodingTools(_ workspace: WorkspaceSummary) async throws -> CodingTools {
        let service = try appState.codingHosts.host(conversation: conversation.id, root: workspace.path)
        var toolbox = try await service.open()
        let confined = CodingSandboxChoices().isConfined(workspace.path)
        if toolbox.sandbox.available, toolbox.sandbox.active != confined {
            _ = try await service.setSandbox(active: confined)
            // The prompt says what commands can reach.
            toolbox = try await service.open()
        }
        codingToolbox = toolbox
        sandboxStatus = toolbox.sandbox
        return (service, toolbox)
    }

    private func prepareCodingPrefixIfNeeded() async {
        guard
            codingSessionAvailable,
            !isGenerating,
            conversation.orderedMessages.isEmpty,
            let selectedWorkspace,
            let toolbox = try? await openCodingTools(selectedWorkspace).toolbox,
            !Task.isCancelled
        else { return }
        let requestID = "coding-prefix-\(UUID().uuidString.lowercased())"
        codingPrefixRequestID = requestID
        isPreparingCodingPrefix = true
        defer {
            if codingPrefixRequestID == requestID {
                codingPrefixRequestID = nil
                isPreparingCodingPrefix = false
            }
        }
        let request = ChatRequest(
            requestID: requestID,
            model: conversation.model,
            messages: [
                APIChatMessage(
                    role: MessageRole.system.rawValue,
                    content: toolbox.prompt(for: permissionMode)
                ),
                APIChatMessage(role: MessageRole.user.rawValue, content: "Ready."),
            ],
            context: [],
            options: .init(
                maxTokens: 1,
                temperature: 0,
                affinityKey: conversationAffinityKey
            ),
            workspaceID: nil,
            workspaceTopK: nil,
            workspaceMaxChars: nil,
            reasoningStrength: effectiveReasoningStrength,
            tools: toolbox.definitions(for: permissionMode),
            machboost: .init(
                route: .init(mode: ChatRouteMode.localOnly.rawValue),
                memory: "off"
            )
        )
        do {
            for try await _ in try appState.streamChat(
                request,
                preferredHostID: conversation.preferredInferenceHostID
            ) {}
            _ = appState.consumeInferenceRoute(requestID: requestID)
        } catch is CancellationError {
            return
        } catch {
            // The visible request reports actionable connection errors.
        }
    }

    private func cancelCodingPrefixPreparation() {
        guard let requestID = codingPrefixRequestID else {
            isPreparingCodingPrefix = false
            return
        }
        codingPrefixRequestID = nil
        isPreparingCodingPrefix = false
        Task { _ = await appState.cancelInference(requestID: requestID) }
    }

    private func selectAvailableProviderIfNeeded() {
        guard let provider = selectedProvider ?? availableProviders.first else { return }
        providerID = provider.id
        if !provider.models.contains(providerModel) {
            providerModel = provider.models.first { $0 != "*" } ?? conversation.model
        }
    }

    private func refreshWorkspaceChanges(show: Bool = false) {
        guard let workspace = selectedWorkspace else {
            workspaceChanges = .empty
            showsWorkspaceChanges = false
            return
        }
        if show {
            showsWorkspaceChanges = true
        }
        workspaceChangesTask?.cancel()
        isRefreshingWorkspaceChanges = true
        let root = workspace.path
        let scope = workspaceChangeScope
        let activities = conversationCodingActivities
        workspaceChangesTask = Task { @MainActor in
            let snapshot = await Task.detached(priority: .userInitiated) {
                switch scope {
                case .conversation:
                    WorkspaceChanges.session(
                        workspaceRoot: root,
                        activities: activities
                    )
                case .workingTree:
                    WorkspaceChanges.load(workspaceRoot: root)
                }
            }.value
            guard !Task.isCancelled else { return }
            workspaceChanges = snapshot
            isRefreshingWorkspaceChanges = false
        }
    }

    private var conversationCodingActivities: [CodingToolActivity] {
        conversation.orderedMessages.flatMap { message in
            guard
                let json = message.toolActivityJSON,
                let data = json.data(using: .utf8),
                let activities = try? JSONDecoder().decode(
                    [CodingToolActivity].self,
                    from: data
                )
            else {
                return [CodingToolActivity]()
            }
            return activities
        }
    }

    private func modelIcon(_ model: CatalogModel?) -> String {
        guard let model else { return "cpu" }
        if model.supportsReasoning { return "brain" }
        if model.supportsVision { return "eye" }
        if model.supportsTools { return "wrench.and.screwdriver" }
        return "text.bubble"
    }

    private func modelSubtitle(_ model: CatalogModel) -> String {
        var parts = [model.backend.uppercased()]
        if let memory = model.minimumMemoryGB {
            parts.append("\(Int(memory)) GB memory")
        } else if let size = model.diskSizeGB ?? model.downloadSizeGB {
            parts.append("\(size.formatted(.number.precision(.fractionLength(1)))) GB")
        }
        if !model.cached {
            parts.append("Download required")
        }
        return parts.joined(separator: " · ")
    }

    private func downloadMessage(for model: CatalogModel) -> String {
        var message = "Download \(model.displayName) from Hugging Face?"
        if let size = model.downloadSizeGB {
            message += " The estimated download is \(size.formatted(.number.precision(.fractionLength(1)))) GB."
        }
        message += " Weights remain in the local Hugging Face cache."
        return message
    }

    private func chooseWorkspace() {
        let panel = NSOpenPanel()
        panel.title = "Choose a Repository"
        panel.prompt = "Index Repository"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.canCreateDirectories = false
        guard panel.runModal() == .OK, let url = panel.url else { return }

        isAddingWorkspace = true
        Task {
            defer { isAddingWorkspace = false }
            guard let workspace = await appState.registerWorkspace(path: url.path) else {
                return
            }
            conversation.workspaceID = workspace.id
            conversation.updatedAt = .now
            try? modelContext.save()
        }
    }

    private func send(_ textOverride: String? = nil) {
        let text = (textOverride ?? draft).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !isGenerating else { return }
        cancelCodingPrefixPreparation()
        let images = conversation.orderedAttachments.filter { $0.kind == .image }
        if !images.isEmpty,
           appState.model(
               named: conversation.model,
               preferredHostID: conversation.preferredInferenceHostID
           )?.supportsVision != true {
            appState.presentedError = "\(conversation.model) cannot read images. Choose a vision model first."
            return
        }

        draft = ""
        let user = ChatMessage(role: .user, content: text, conversation: conversation)
        conversation.messages.append(user)
        if conversation.messages.filter({ $0.role == .user }).count == 1 {
            conversation.title = String(text.prefix(52))
        }
        conversation.updatedAt = .now

        let assistant = ChatMessage(
            role: .assistant,
            content: "",
            createdAt: Date().addingTimeInterval(0.001),
            conversation: conversation
        )
        conversation.messages.append(assistant)
        activeAssistant = assistant
        try? modelContext.save()

        let requestPrefix = "chat-\(UUID().uuidString.lowercased())"
        activeRequestID = requestPrefix
        let workspace = selectedWorkspace
            ?? (uiTestCodingFixtureEnabled ? appState.workspaces.first : nil)
        let codingWorkspace = (codingMode && codingSessionAvailable) || uiTestCodingFixtureEnabled
            ? workspace : nil
        generationTask = Task { @MainActor in
            var replyCompleted = false
            do {
                try? await appState.reportTeamPresence(
                    workspace: workspace,
                    model: conversation.model
                )
                if autoSummarize {
                    try await compactContextIfNeeded(force: false, excluding: user)
                }
                try Task.checkCancellation()
                var coding: CodingTools?
                if let codingWorkspace { coding = try await openCodingTools(codingWorkspace) }
                var messages = try requestMessages(
                    currentUser: user,
                    excluding: assistant,
                    images: images,
                    attachedText: try await attachedFiles.context(
                        question: text, api: appState.documentAPI
                    ),
                    codingPrompt: coding?.toolbox.prompt(for: permissionMode)
                )
                // What is remembered never leaves for a paid API or another person's server.
                let usesMemory = appState.inferenceMode == .local && routeMode == .localOnly && coding == nil
                if usesMemory { messages = await ChatMemory.reminded(messages, about: text, using: appState.api) }
                try await runGenerationLoop(
                    requestPrefix: requestPrefix,
                    messages: messages,
                    assistant: assistant,
                    coding: coding
                )
                replyCompleted = true
                try? modelContext.save()
                if usesMemory { await ChatMemory.remember(text, model: conversation.model, using: appState.api) }
                if autoSummarize {
                    try await compactContextIfNeeded(force: false)
                }
            } catch {
                if isCancellation(error) {
                    if !replyCompleted { assistant.wasCancelled = true }
                } else {
                    if assistant.content.isEmpty,
                       assistant.reasoningContent?.isEmpty != false,
                       assistant.toolCallsJSON == nil {
                        modelContext.delete(assistant)
                    }
                    appState.presentedError = error.localizedDescription
                }
            }
            activeRequestID = nil
            activeAssistant = nil
            generationTask = nil
            conversation.updatedAt = .now
            try? modelContext.save()
            await appState.refreshMetrics()
        }
    }

    private func stop() {
        guard let activeRequestID else { return }
        resolveToolApproval(false)
        sandboxQuestions.answer(nil)
        if !isCompactingContext { activeAssistant?.wasCancelled = true }
        try? modelContext.save()
        Task { @MainActor in
            _ = await appState.cancelInference(requestID: activeRequestID)
            generationTask?.cancel()
        }
    }

    private func isCancellation(_ error: Error) -> Bool {
        if error is CancellationError { return true }
        let message = error.localizedDescription
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return message == "cancelled"
            || message == "request cancelled"
            || message == "machboost cancelled"
    }

    private var uiTestCodingFixtureEnabled: Bool {
#if DEBUG
        ProcessInfo.processInfo.environment["MACHBOOST_UI_TEST_CODING"] == "1"
#else
        false
#endif
    }

    private func runGenerationLoop(
        requestPrefix: String,
        messages initialMessages: [APIChatMessage],
        assistant: ChatMessage,
        coding: CodingTools?
    ) async throws {
        let codingActive = coding != nil
        var transcript = initialMessages
        var allToolCalls: [APIToolCall] = []
        var activities: [CodingToolActivity] = []
        var timeline: [AssistantTimelineEntry] = []
        var turnMetrics = GenerationTurnMetrics()
        var completedToolResults = CodingToolResultCache(
            repeatable: (coding?.toolbox.repeatableTools ?? []).union(["search_mcp_tools"])
        )
        var loops = 0
        var nudges = 0
        var acted = false
        var forceFinalResponse = false
        let usesExtensionTools = extensionToolsEnabled
            && appState.mcpServers.contains { $0.enabled }
        let availableTools = (coding?.toolbox.definitions(for: permissionMode) ?? [])
            + (usesExtensionTools ? ExtensionTools.definitions : [])
            + (makesPictures ? [ChatPictures.definition] : [])
        let toolsActive = !availableTools.isEmpty
        defer {
            turnMetrics.apply(to: assistant)
        }
        let roundLimit = toolsActive ? CodingWorkspace.maximumToolRounds + 1 : 2
        let turnStartedAt = ProcessInfo.processInfo.systemUptime
        for round in 0 ..< roundLimit {
            try Task.checkCancellation()
            let requestID = round == 0 ? requestPrefix : "\(requestPrefix)-\(round)"
            activeRequestID = requestID
            let assistantContentPrefix = assistant.content
            let timelineStart = timeline.count
            if toolsActive {
                transcript = CodingTranscript.fitted(transcript, contextLength: contextWindow)
                if CodingTranscript.isNearLimit(transcript, contextLength: contextWindow), round > 0 {
                    // Another tool result would not fit, so answer with what is known.
                    forceFinalResponse = true
                }
            }
            var requestTranscript = transcript
            if forceFinalResponse {
                requestTranscript.append(
                    APIChatMessage(
                        // A trailing system role is invalid for several chat
                        // templates and can make them replay their tool prefix.
                        // Keep this as a continuation turn so the prior prompt
                        // remains byte-for-byte reusable by the native cache.
                        role: MessageRole.user.rawValue,
                        content: toolsActive
                            ? "The tool phase is complete. Answer the user now using the results already returned. Do not request another tool."
                            : "Answer the user now with visible text. Do not emit only hidden reasoning or control tokens."
                    )
                )
            }
            let request = ChatRequest(
                requestID: requestID,
                model: conversation.model,
                messages: requestTranscript,
                context: appState.inferenceMode == .local && !codingActive
                    ? conversation.orderedAttachments
                        .filter { $0.kind == .text }
                        .map(\.importedPath)
                    : [],
                options: .init(
                    maxTokens: resolvedMaxOutputTokens,
                    temperature: temperature,
                    // Every reasoning, tool, and final-answer round extends the
                    // same conversation prefix. Changing this key discards the
                    // resident KV state and turns a quick continuation into a
                    // full prompt prefill.
                    affinityKey: conversationAffinityKey,
                    temporaryLastMessage: ChatMemory.isOn && !codingActive ? true : nil
                ),
                // Dev mode reads targeted files through tools; injecting the whole
                // repository map here duplicates context and delays the first token.
                workspaceID: appState.inferenceMode == .local
                    && !codingActive
                    && repositoryContextEnabled
                    ? conversation.workspaceID
                    : nil,
                workspaceTopK: nil,
                workspaceMaxChars: nil,
                reasoningStrength: effectiveReasoningStrength,
                // Keep the tool schema stable across rounds so the resident
                // runtime can reuse the long coding prefix. The final-answer
                // instruction below is what prevents another tool request.
                tools: toolsActive ? availableTools : nil,
                machboost: requestExtensions(memory: codingActive ? "off" : nil)
            )
            var roundContent = ""
            var roundReasoning = ""
            let assistantReasoningPrefix = assistant.reasoningContent ?? ""
            var presentation = StreamPresentationThrottle()
            var textNeedsPresentation = false

            func flushStreamingText(force: Bool = false) {
                guard textNeedsPresentation,
                      presentation.shouldPublish(
                        at: ProcessInfo.processInfo.systemUptime,
                        force: force
                      ) else { return }
                assistant.content = assistantContentPrefix + roundContent
                assistant.reasoningContent = assistantReasoningPrefix + roundReasoning
                persist(timeline, to: assistant)
                textNeedsPresentation = false
            }

            // Always publish the tail, including cancellation and stream errors.
            defer { flushStreamingText(force: true) }
            var roundToolCalls: [APIToolCall] = []
            var hasVisibleRoundContent = false
            var hasVisibleRoundOutput = false
            var guards = (thinking: RepetitionGuard(), answer: RepetitionGuard())
            var isLooping = false
            for try await event in try appState.streamChat(
                request,
                preferredHostID: conversation.preferredInferenceHostID
            ) {
                if let error = event.error { throw MachBoostAPIError.stream(error) }
                if let thinking = event.message?.thinking, !thinking.isEmpty {
                    hasVisibleRoundOutput = true
                    roundReasoning += thinking
                    timeline.appendText(thinking, kind: .reasoning)
                    textNeedsPresentation = true
                }
                if let content = event.message?.content, !content.isEmpty {
                    let visibleChunk: String
                    if hasVisibleRoundContent {
                        visibleChunk = content
                    } else {
                        visibleChunk = String(content.drop(while: { $0.isWhitespace }))
                        hasVisibleRoundContent = !visibleChunk.isEmpty
                    }
                    if !visibleChunk.isEmpty {
                        hasVisibleRoundOutput = true
                        roundContent += visibleChunk
                        timeline.appendText(visibleChunk, kind: .content)
                        textNeedsPresentation = true
                    }
                }
                if let calls = event.message?.toolCalls, !calls.isEmpty {
                    flushStreamingText(force: true)
                    hasVisibleRoundOutput = true
                    roundToolCalls.append(contentsOf: calls)
                    allToolCalls.append(contentsOf: calls)
                    if let data = try? JSONEncoder().encode(allToolCalls) {
                        assistant.toolCallsJSON = String(decoding: data, as: UTF8.self)
                    }
                    let newActivities = calls.map { CodingToolActivity(call: $0) }
                    activities.append(contentsOf: newActivities)
                    timeline.append(
                        AssistantTimelineEntry(kind: .tools, activities: newActivities)
                    )
                    persist(activities, to: assistant)
                    persist(timeline, to: assistant)
                }
                if let fullContent = event.machboost?.fullContent {
                    flushStreamingText(force: true)
                    reconcileRoundContent(
                        fullContent,
                        roundContent: &roundContent,
                        assistantContentPrefix: assistantContentPrefix,
                        assistant: assistant,
                        timeline: &timeline,
                        timelineStart: timelineStart
                    )
                    hasVisibleRoundOutput = hasVisibleRoundOutput
                        || !CodingWorkspace.visibleAssistantText(fullContent).isEmpty
                }
                if hasVisibleRoundOutput {
                    turnMetrics.recordFirstOutput(
                        after: ProcessInfo.processInfo.systemUptime - turnStartedAt
                    )
                }
                flushStreamingText(force: event.done)
                if toolsActive {
                    let thinkingLoops = guards.thinking.feed(event.message?.thinking ?? "")
                    let answerLoops = guards.answer.feed(event.message?.content ?? "")
                    if thinkingLoops || answerLoops {
                        isLooping = true
                        break
                    }
                }
                if event.done {
                    turnMetrics.absorb(
                        event,
                        producedVisibleOutput: hasVisibleRoundOutput
                    )
                }
            }
            flushStreamingText(force: true)
            turnMetrics.recordRoute(appState.consumeInferenceRoute(requestID: requestID))
            if isLooping {
                _ = await appState.cancelInference(requestID: requestID)
                loops += 1
                guard loops <= Self.maximumLoopRetries else {
                    throw MachBoostAPIError.stream("The model kept repeating itself, so MachBoost stopped it.")
                }
                transcript.appendUserText(Self.loopRequest)
                continue
            }
            if roundToolCalls.isEmpty, roundContent.isEmpty {
                if !forceFinalResponse {
                    // Some models occasionally stop after hidden reasoning or
                    // protocol tokens. Retry once before treating it as an error.
                    forceFinalResponse = true
                    continue
                }
                throw MachBoostAPIError.stream(
                    "The model ended without producing a visible answer after one automatic retry."
                )
            }
            if codingActive, permissionMode != .plan, !forceFinalResponse, roundToolCalls.isEmpty,
               nudges < CodingTurn.maximumNudges,
               CodingTurn.announcesWork(roundContent, acted: acted) {
                nudges += 1
                transcript.append(APIChatMessage(role: MessageRole.assistant.rawValue, content: roundContent))
                transcript.appendUserText(CodingTurn.nudge)
                // Keeps this reply apart from the one that follows it.
                assistant.content = assistantContentPrefix + roundContent + "\n\n"
                timeline.appendText("\n\n", kind: .content)
                continue
            }
            guard
                toolsActive,
                !forceFinalResponse,
                !roundToolCalls.isEmpty
            else { return }
            nudges = 0

            transcript.append(
                APIChatMessage(
                    role: MessageRole.assistant.rawValue,
                    content: roundContent,
                    toolCalls: roundToolCalls
                )
            )
            let activityStart = activities.count - roundToolCalls.count
            var repeatedOnly = true
            for (offset, call) in roundToolCalls.enumerated() {
                try Task.checkCancellation()
                let activityIndex = activityStart + offset
                if let priorResult = completedToolResults.result(for: call) {
                    let reuseMessage = "This exact tool call already completed. Reusing its result instead of running it again."
                    activities[activityIndex].state = .succeeded
                    activities[activityIndex].output = reuseMessage
                    updateTimeline(&timeline, activity: activities[activityIndex])
                    persist(activities, to: assistant)
                    persist(timeline, to: assistant)
                    transcript.append(
                        APIChatMessage(
                            role: "tool",
                            content: priorResult,
                            toolName: call.function.name,
                            toolCallID: call.id
                        )
                    )
                    continue
                }
                repeatedOnly = false
                func show() {
                    updateTimeline(&timeline, activity: activities[activityIndex])
                    persist(activities, to: assistant)
                    persist(timeline, to: assistant)
                }
                let result: String
                do {
                    let toolName: String
                    let permission: CodingPermissionDecision
                    let approval: ToolApproval
                    let run: () async throws -> CodingToolResult
                    if ChatPictures.supports(call), makesPictures {
                        toolName = call.function.name
                        permission = .allow
                        approval = ToolApproval(connector: call)
                        run = {
                            try await ChatPictures.execute(
                                call, api: appState.api, store: ChatPictures.store(for: conversation.id)
                            ) { progress in
                                activities[activityIndex].output = progress
                                updateTimeline(&timeline, activity: activities[activityIndex])
                                persist(timeline, to: assistant)
                            }
                        }
                    } else if ExtensionTools.supports(call) {
                        toolName = call.function.name
                        permission = ExtensionTools.requiresApproval(call) ? .ask : .allow
                        approval = ToolApproval(connector: call)
                        run = { try await ExtensionTools.execute(call, appState: appState) }
                    } else if let coding {
                        let prepared = try await coding.service.prepare(call)
                        toolName = prepared.name
                        permission = CodingPermissions.decision(for: prepared, mode: permissionMode)
                        activities[activityIndex].title = prepared.title
                        if let problem = prepared.error, !permission.isDenial {
                            // It cannot work, so there is nothing to ask about.
                            throw CodingToolHostError.failed(problem)
                        }
                        approval = ToolApproval(prepared)
                        run = {
                            try await runCodingTool(call, prepared: prepared, coding: coding) { output in
                                activities[activityIndex].output = output
                                updateTimeline(&timeline, activity: activities[activityIndex])
                                persist(timeline, to: assistant)
                            }
                        }
                    } else {
                        throw CodingWorkspaceError.invalidArguments(
                            "Select a repository before using coding tools."
                        )
                    }
                    var denial: String?
                    switch permission {
                    case .allow: break
                    case .ask:
                        if await !toolApproval.request(approval) { denial = "The user denied this." }
                    case let .deny(reason): denial = reason
                    }
                    if let denial {
                        result = toolError(denial)
                        activities[activityIndex].state = .denied
                        activities[activityIndex].output = denial
                        show()
                    } else {
                        activities[activityIndex].state = .running
                        show()
                        do {
                            let toolResult = try await run()
                            result = toolResult.content
                            activities[activityIndex].state = .succeeded
                            activities[activityIndex].output = toolResult.content
                            activities[activityIndex].record(toolResult.changes)
                        } catch {
                            try Task.checkCancellation()
                            result = toolError(error.localizedDescription)
                            activities[activityIndex].state = .failed
                            activities[activityIndex].output = error.localizedDescription
                        }
                        completedToolResults.record(
                            call,
                            tool: toolName,
                            result: result,
                            succeeded: activities[activityIndex].state == .succeeded
                        )
                        show()
                        if toolName == "run_command" || !activities[activityIndex].fileChanges.isEmpty {
                            acted = acted || activities[activityIndex].state == .succeeded
                            refreshWorkspaceChanges()
                        }
                    }
                } catch {
                    let stopped = Task.isCancelled
                    result = toolError(error.localizedDescription)
                    activities[activityIndex].state = .failed
                    activities[activityIndex].output = stopped ? "Stopped." : error.localizedDescription
                    show()
                    try Task.checkCancellation()
                }
                transcript.append(
                    APIChatMessage(
                        role: "tool",
                        content: result,
                        toolName: call.function.name,
                        toolCallID: call.id
                    )
                )
            }
            if repeatedOnly || round == CodingWorkspace.maximumToolRounds - 1 {
                forceFinalResponse = true
            }
        }
    }

    /// Runs one approved call and shows what a command prints while it is still running.
    private func runCodingTool(
        _ call: APIToolCall,
        prepared: PreparedToolCall,
        coding: CodingTools,
        show: @escaping @MainActor (String) -> Void
    ) async throws -> CodingToolResult {
        let (output, continuation) = AsyncStream<String>.makeStream()
        let watcher = Task { @MainActor in
            var text = ""
            var shownAt = 0.0
            for await chunk in output {
                text = String((text + chunk).suffix(Self.maximumLiveOutput))
                let now = ProcessInfo.processInfo.systemUptime
                guard now - shownAt >= Self.outputInterval else { continue }
                shownAt = now
                show(text)
            }
        }
        defer {
            continuation.finish()
            watcher.cancel()
        }
        for _ in 0 ..< Self.maximumSandboxQuestions {
            do {
                return try await coding.service.run(call, approving: prepared) { continuation.yield($0) }
            } catch let CodingToolHostError.blocked(message, blocked) {
                guard blocked.contains(where: \.allowable),
                      let scope = await sandboxQuestions.ask(.init(command: prepared.title, blocked: blocked))
                else { throw CodingToolHostError.failed(message) }
                for access in blocked where access.allowable {
                    sandboxStatus = try await coding.service.allow(access, scope: scope)
                }
            }
        }
        return try await coding.service.run(call, approving: prepared) { continuation.yield($0) }
    }

    private func persist(_ activities: [CodingToolActivity], to message: ChatMessage) {
        guard let data = try? JSONEncoder().encode(activities) else { return }
        message.toolActivityJSON = String(decoding: data, as: UTF8.self)
        try? modelContext.save()
    }

    private func reconcileRoundContent(
        _ rawContent: String,
        roundContent: inout String,
        assistantContentPrefix: String,
        assistant: ChatMessage,
        timeline: inout [AssistantTimelineEntry],
        timelineStart: Int
    ) {
        let fullContent = CodingWorkspace.visibleAssistantText(rawContent)
        guard fullContent != roundContent else { return }
        assistant.content = assistantContentPrefix + fullContent
        let contentIndexes = timeline.indices.filter {
            $0 >= timelineStart && timeline[$0].kind == .content
        }
        if contentIndexes.isEmpty, !fullContent.isEmpty {
            timeline.append(AssistantTimelineEntry(kind: .content, text: fullContent))
        } else if contentIndexes.count == 1, let index = contentIndexes.first {
            timeline[index].text = fullContent
        } else {
            let streamed = contentIndexes.map { timeline[$0].text }.joined()
            if fullContent.hasPrefix(streamed), let index = contentIndexes.last {
                timeline[index].append(String(fullContent.dropFirst(streamed.count)))
            }
        }
        roundContent = fullContent
        persist(timeline, to: assistant)
    }

    private func persist(_ timeline: [AssistantTimelineEntry], to message: ChatMessage) {
        guard let data = try? JSONEncoder().encode(timeline) else { return }
        message.timelineJSON = String(decoding: data, as: UTF8.self)
    }

    private func updateTimeline(
        _ timeline: inout [AssistantTimelineEntry],
        activity: CodingToolActivity
    ) {
        for entryIndex in timeline.indices where timeline[entryIndex].kind == .tools {
            guard let activityIndex = timeline[entryIndex].activities.firstIndex(where: {
                $0.id == activity.id
            }) else { continue }
            timeline[entryIndex].activities[activityIndex] = activity
            return
        }
    }

    private func requestMessages(
        currentUser: ChatMessage,
        excluding assistant: ChatMessage,
        images: [ChatAttachment],
        attachedText: String?,
        codingPrompt: String?
    ) throws -> [APIChatMessage] {
        var messages: [APIChatMessage] = []
        let enabledSkills = appState.skills.filter(\.enabled)
        if !enabledSkills.isEmpty {
            let instructions = enabledSkills.map {
                "## \($0.name)\n\($0.instructions)"
            }.joined(separator: "\n\n")
            messages.append(
                APIChatMessage(
                    role: MessageRole.system.rawValue,
                    content: "Reusable instructions enabled in MachBoost:\n\n\(instructions)"
                )
            )
        }
        if let codingPrompt {
            messages.append(
                APIChatMessage(role: MessageRole.system.rawValue, content: codingPrompt)
            )
        }
        if let summary = conversation.contextSummary, !summary.isEmpty {
            messages.append(
                APIChatMessage(
                    role: MessageRole.system.rawValue,
                    content: "Conversation summary from earlier turns:\n\n\(summary)"
                )
            )
        }
        if let attachedText {
            messages.append(
                APIChatMessage(role: MessageRole.system.rawValue, content: attachedText)
            )
        }
        let imageReferences = try imageReferences(images)
        messages.append(contentsOf: conversation.orderedMessages.compactMap { message in
            guard
                message.id != assistant.id,
                conversation.summarizedThrough.map({ message.createdAt > $0 }) ?? true
            else {
                return nil
            }
            let isCurrentUser = message.id == currentUser.id
            let content = message.role == .assistant
                ? CodingWorkspace.visibleAssistantText(message.content)
                : message.content
            if message.role == .assistant, content.isEmpty {
                return nil
            }
            return APIChatMessage(
                role: message.role.rawValue,
                content: content,
                images: isCurrentUser && !imageReferences.isEmpty ? imageReferences : nil
            )
        })
        return messages
    }

    private func resolveToolApproval(_ approved: Bool) {
        toolApproval.resolve(approved)
    }

    private func imageReferences(_ images: [ChatAttachment]) throws -> [String] {
        guard appState.inferenceMode == .team else {
            return images.map(\.importedPath)
        }
        return try images.map { image in
            let data = try Data(contentsOf: URL(fileURLWithPath: image.importedPath))
            guard data.count <= 25 * 1024 * 1024 else {
                throw MachBoostAPIError.stream("\(image.displayName) exceeds the 25 MB image limit.")
            }
            let mimeType: String
            switch URL(fileURLWithPath: image.importedPath).pathExtension.lowercased() {
            case "jpg", "jpeg": mimeType = "image/jpeg"
            case "gif": mimeType = "image/gif"
            case "webp": mimeType = "image/webp"
            default: mimeType = "image/png"
            }
            return "data:\(mimeType);base64,\(data.base64EncodedString())"
        }
    }

    private var attachedFiles: AttachedFiles {
        AttachedFiles(attachments: conversation.orderedAttachments, contextLength: contextWindow)
    }

    private func toolError(_ message: String) -> String {
        guard let data = try? JSONSerialization.data(
            withJSONObject: ["error": message],
            options: [.sortedKeys]
        ) else { return #"{"error":"tool failed"}"# }
        return String(decoding: data, as: UTF8.self)
    }

    private var contextWindow: Int { max(1, selectedModel?.contextLength ?? 32_768) }

    private var resolvedMaxOutputTokens: Int {
        ConversationCompaction.resolvedOutputTokens(
            configuredLimit: maxTokens,
            estimatedInputTokens: estimatedContextTokens,
            contextLength: contextWindow
        )
    }

    private var estimatedContextTokens: Int {
        var additionalBytes = appState.skills.filter(\.enabled).reduce(0) {
            $0 + $1.instructions.utf8.count + $1.name.utf8.count + 24
        }
        if codingSessionAvailable {
            additionalBytes += codingToolbox?.byteCount(for: permissionMode) ?? 0
        }
        if extensionToolsEnabled && appState.mcpServers.contains(where: \.enabled) {
            additionalBytes += (try? JSONEncoder().encode(ExtensionTools.definitions).count) ?? 0
        }
        if makesPictures {
            additionalBytes += (try? JSONEncoder().encode(ChatPictures.definition).count) ?? 0
        }
        additionalBytes += attachedFiles.estimatedBytes
        return ConversationCompaction.estimatedTokens(
            summary: conversation.contextSummary,
            messages: effectiveContextMessages,
            additionalBytes: additionalBytes
        )
    }

    private var effectiveContextMessages: [ChatMessage] {
        ConversationCompaction.activeMessages(in: conversation)
    }

    private var manualCompactionCandidates: [ChatMessage] {
        ConversationCompaction.candidates(
            messages: effectiveContextMessages,
            keepRecent: 0
        )
    }

    private func migrateOptionalOutputLimit() {
        guard !optionalOutputLimitMigrated else {
            maxTokens = max(0, maxTokens)
            return
        }
        // 512 was the old hard-coded default. Preserve any deliberate custom
        // limit while removing the cap for installations that never changed it.
        if maxTokens == 512 { maxTokens = 0 }
        maxTokens = max(0, maxTokens)
        optionalOutputLimitMigrated = true
    }

    private func synchronizeGenerationControlDrafts() {
        maxTokensDraft = maxTokens > 0 ? String(maxTokens) : ""
        summaryThresholdDraft = String(summaryThreshold)
    }

    private func commitGenerationControlDrafts() {
        let outputText = maxTokensDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        maxTokens = outputText.isEmpty ? 0 : max(1, Int(outputText) ?? maxTokens)
        summaryThreshold = ConversationCompaction.clampedThreshold(
            Int(summaryThresholdDraft.trimmingCharacters(in: .whitespacesAndNewlines))
                ?? summaryThreshold
        )
        synchronizeGenerationControlDrafts()
    }

    private func resetGenerationControls() {
        maxTokens = 0
        temperature = 0.2
        reasoningStrength = "auto"
        showReasoning = true
        autoSummarize = true
        summaryThreshold = 90
        synchronizeGenerationControlDrafts()
    }

    private func summarizeNow() {
        guard !isGenerating, !manualCompactionCandidates.isEmpty else { return }
        cancelCodingPrefixPreparation()
        activeRequestID = "summary-\(UUID().uuidString.lowercased())"
        generationTask = Task { @MainActor in
            do {
                try await compactContextIfNeeded(force: true)
            } catch {
                if !isCancellation(error) { appState.presentedError = error.localizedDescription }
            }
            activeRequestID = nil
            generationTask = nil
        }
    }

    private func compactContextIfNeeded(force: Bool, excluding currentUser: ChatMessage? = nil) async throws {
        try Task.checkCancellation()
        guard force || ConversationCompaction.shouldCompact(
            estimatedTokens: estimatedContextTokens,
            contextLength: contextWindow,
            reservedOutputTokens: maxTokens,
            thresholdPercent: summaryThreshold
        ) else { return }
        let eligible = effectiveContextMessages.filter { $0.id != currentUser?.id }
        var candidates = ConversationCompaction.candidates(
            messages: eligible, keepRecent: force ? 0 : 2
        )
        if candidates.isEmpty && !force {
            candidates = ConversationCompaction.candidates(messages: eligible, keepRecent: 0)
        }
        guard let cutoff = candidates.last?.createdAt else { return }

        let requestID = "summary-\(UUID().uuidString.lowercased())"
        activeRequestID = requestID
        isCompactingContext = true
        defer {
            isCompactingContext = false
            _ = appState.consumeInferenceRoute(requestID: requestID)
        }

        let request = ConversationCompaction.request(
            requestID: requestID,
            model: conversation.model,
            transcript: ConversationCompaction.transcript(candidates),
            priorSummary: conversation.contextSummary,
            requiresReasoning: selectedModelRequiresReasoning,
            extensions: requestExtensions(memory: "off")
        )

        var stream = ConversationSummaryStream()
        do {
            for try await event in try appState.streamChat(
                request,
                preferredHostID: conversation.preferredInferenceHostID
            ) {
                try Task.checkCancellation()
                try stream.absorb(event)
            }
            try Task.checkCancellation()
            let summary = try stream.result()
            let previousSummary = conversation.contextSummary
            let previousCutoff = conversation.summarizedThrough
            let previousDate = conversation.summaryUpdatedAt
            conversation.contextSummary = summary
            conversation.summarizedThrough = cutoff
            conversation.summaryUpdatedAt = .now
            conversation.updatedAt = .now
            do {
                try modelContext.save()
            } catch {
                conversation.contextSummary = previousSummary
                conversation.summarizedThrough = previousCutoff
                conversation.summaryUpdatedAt = previousDate
                throw error
            }
        } catch {
            if isCancellation(error) { throw CancellationError() }
            throw MachBoostAPIError.stream("Context summarization failed: \(error.localizedDescription)")
        }
    }

    private func regenerateAction(
        for message: ChatMessage,
        in messages: [ChatMessage]
    ) -> (() -> Void)? {
        guard
            !isGenerating,
            message.role == .assistant,
            message.id == messages.last?.id,
            let lastUser = messages.last(where: { $0.role == .user })
        else {
            return nil
        }
        let text = lastUser.content
        let cutoff = lastUser.createdAt
        return { regenerate(text: text, cutoff: cutoff) }
    }

    private func regenerate(text: String, cutoff: Date) {
        ConversationCompaction.invalidateSummary(in: conversation, editingFrom: cutoff)
        let replacedMessages = conversation.messages.filter { $0.createdAt >= cutoff }
        conversation.messages.removeAll { $0.createdAt >= cutoff }
        for message in replacedMessages {
            modelContext.delete(message)
        }
        try? modelContext.save()
        send(text)
    }

    private func edit(_ message: ChatMessage) {
        guard message.role == .user, !isGenerating else { return }
        draft = message.content
        let cutoff = message.createdAt
        ConversationCompaction.invalidateSummary(in: conversation, editingFrom: cutoff)
        for candidate in conversation.messages where candidate.createdAt >= cutoff {
            modelContext.delete(candidate)
        }
        try? modelContext.save()
    }

    private func importAttachments(_ result: Result<[URL], Error>) {
        do {
            let urls = try result.get()
            let imported = try AttachmentStore.importURLs(urls, conversation: conversation)
            conversation.attachments.append(contentsOf: imported)
            conversation.updatedAt = .now
            try modelContext.save()
        } catch {
            appState.presentedError = error.localizedDescription
        }
    }

    private func remove(_ attachment: ChatAttachment) {
        AttachmentStore.remove(attachment)
        modelContext.delete(attachment)
        try? modelContext.save()
    }

    @ViewBuilder
    private func capabilityIcons(for model: CatalogModel) -> some View {
        HStack(spacing: 7) {
            if model.supportsVision {
                Image(systemName: "eye")
                    .help("Vision")
            }
            if model.supportsReasoning {
                Image(systemName: "brain")
                    .help("Reasoning")
            }
            if model.supportsTools {
                Image(systemName: "wrench.and.screwdriver")
                    .help("Tool calling")
            }
        }
        .font(.caption)
        .foregroundStyle(.secondary)
    }
}

struct PaidModelChoice: Identifiable {
    let providerID: String
    let providerName: String
    let model: String
    var hasSecret: Bool = true

    var id: String { "\(providerID):\(model)" }

    func matches(_ search: String) -> Bool {
        let query = search.trimmingCharacters(in: .whitespacesAndNewlines)
        return query.isEmpty
            || model.localizedCaseInsensitiveContains(query)
            || providerName.localizedCaseInsensitiveContains(query)
    }
}

private enum ModelBrowserFilter: String, CaseIterable, Identifiable {
    case all
    case online
    case ready
    case loaded
    case vision
    case tools

    var id: String { rawValue }

    var title: String {
        switch self {
        case .all: "All"
        case .online: "Online"
        case .ready: "Ready"
        case .loaded: "Loaded"
        case .vision: "Vision"
        case .tools: "Tools"
        }
    }

    var icon: String {
        switch self {
        case .all: "square.grid.2x2"
        case .online: "cloud"
        case .ready: "checkmark.circle"
        case .loaded: "memorychip"
        case .vision: "eye"
        case .tools: "wrench.and.screwdriver"
        }
    }
}

private struct ChatControlLabel: View {
    let title: String
    let symbol: String
    var selected = false
    var tint: Color = AppStyle.accent
    var isMenu = false
    var compact = false
    @State private var isHovered = false

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: symbol)
                .font(.system(size: 13, weight: .medium))
                .frame(width: 16, height: 16)
            if !compact {
                Text(title)
                    .font(.system(size: 12, weight: .medium))
                    .lineLimit(1)
                    .truncationMode(.tail)
                if isMenu {
                    Image(systemName: "chevron.down")
                        .font(.system(size: 8, weight: .semibold))
                        .foregroundStyle(.secondary)
                }
            }
        }
        .padding(.horizontal, compact ? 8 : 11)
        .frame(height: 30)
        .foregroundStyle(selected ? AppStyle.ink : AppStyle.inkMuted)
        .background(
            selected ? AppStyle.surface : isHovered ? AppStyle.hover : Color.clear,
            in: Capsule()
        )
        .overlay {
            if selected {
                Capsule().strokeBorder(AppStyle.line, lineWidth: 1)
            }
        }
        .overlay(alignment: .topTrailing) {
            if selected {
                Circle().fill(tint).frame(width: 6, height: 6).offset(x: -3, y: 3)
            }
        }
        .contentShape(Capsule())
        .animation(.easeOut(duration: 0.12), value: isHovered)
        .onHover { isHovered = $0 }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(title)
    }
}

private enum ChatRouteMode: String, CaseIterable, Identifiable {
    case localOnly = "local_only"
    case localFirst = "local_first"
    case externalFirst = "external_first"
    case externalOnly = "external_only"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .localOnly: "Local only"
        case .localFirst: "Local, then paid API"
        case .externalFirst: "Paid API, then local"
        case .externalOnly: "Paid API only"
        }
    }

    var shortTitle: String {
        switch self {
        case .localOnly: "Local"
        case .localFirst: "Local + API"
        case .externalFirst: "API + local"
        case .externalOnly: "API"
        }
    }

    var icon: String {
        switch self {
        case .localOnly: "arrow.triangle.branch"
        case .localFirst: "arrow.right.circle"
        case .externalFirst: "arrow.left.arrow.right"
        case .externalOnly: "cloud"
        }
    }

    var usesExternal: Bool { self != .localOnly }

    var help: String {
        switch self {
        case .localOnly: "Always run on the selected MachBoost host"
        case .localFirst: "Use the paid API only when local inference is unavailable or overloaded"
        case .externalFirst: "Prefer the paid API and use local inference if it has a transient failure"
        case .externalOnly: "Always use the selected paid API"
        }
    }
}

private struct MessageRow: View {
    @Bindable var message: ChatMessage
    @State private var showsCodeChanges = false
    @State private var expandedToolIDs: Set<String> = []
    @State private var isHovered = false
    let showsReasoning: Bool
    let isStreaming: Bool
    let workspaceRoot: String?
    let onEdit: () -> Void
    let onRegenerate: (() -> Void)?

    /// What the owner said is a bubble; an answer is a page to read.
    var body: some View {
        Group {
            if message.role == .user {
                HStack(alignment: .bottom, spacing: 6) {
                    Spacer(minLength: 60)
                    messageActions.modifier(ShownOnHover(isHovered: isHovered))
                    MessageBubble(side: .owner) { messageBody }
                }
            } else {
                VStack(alignment: .leading, spacing: 10) {
                    messageBody
                    HStack(spacing: 12) {
                        if hasStats { stats.fixedSize() }
                        Spacer(minLength: 0)
                        if !isStreaming {
                            messageActions.modifier(ShownOnHover(isHovered: isHovered || onRegenerate != nil))
                        }
                    }
                }
            }
        }
        .padding(.top, message.role == .user ? 22 : 12)
        .modifier(BotColumn(isTrailing: message.role == .user))
        .contentShape(Rectangle())
        .onHover { isHovered = $0 }
        .contextMenu {
            Button("Copy") { copyMessage() }
            if message.role == .user {
                Button("Edit and resend", action: onEdit)
            }
            if let onRegenerate {
                Button("Regenerate", action: onRegenerate)
            }
        }
    }

    @ViewBuilder
    private var messageBody: some View {
        if hasNoVisibleOutput {
            if isStreaming {
                ProgressView()
                    .controlSize(.small)
            } else {
                Text("No visible response was generated. Try regenerating the response.")
                    .font(.callout)
                    .foregroundStyle(AppStyle.inkMuted)
            }
        } else if timeline.isEmpty {
            legacyMessageBody
        } else {
            VStack(alignment: .leading, spacing: 8) { timelineBody }
        }
    }

    private var messageActions: some View {
        HStack(spacing: 2) {
            Button(action: copyMessage) {
                Image(systemName: "doc.on.doc")
                    .frame(width: 28, height: 28)
            }
            .buttonStyle(AppIconButtonStyle())
            .accessibilityLabel("Copy message")
            .help("Copy message")
            if message.role == .user {
                Button(action: onEdit) {
                    Image(systemName: "pencil")
                        .frame(width: 28, height: 28)
                }
                .buttonStyle(AppIconButtonStyle())
                .accessibilityLabel("Edit and resend")
                .help("Edit and resend")
            }
            if let onRegenerate {
                Button(action: onRegenerate) {
                    Image(systemName: "arrow.clockwise")
                        .frame(width: 28, height: 28)
                }
                .buttonStyle(AppIconButtonStyle())
                .accessibilityLabel("Regenerate response")
                .accessibilityIdentifier("regenerate-response")
                .help("Regenerate")
            }
        }
        .foregroundStyle(.secondary)
    }

    private var hasStats: Bool {
        message.tokensPerSecond != nil
            || message.timeToFirstTokenSeconds != nil
            || message.inferenceSource != nil
            || message.inferenceHostName != nil
            || message.wasCancelled
    }

    private var visibleContent: String {
        message.role == .assistant
            ? CodingWorkspace.visibleAssistantText(message.content)
            : message.content
    }

    @ViewBuilder
    private var legacyMessageBody: some View {
        if showsReasoning, let reasoning = message.reasoningContent, !reasoning.isEmpty {
            reasoningView(reasoning, isActive: isStreaming)
        }
        if !visibleContent.isEmpty {
            MessageContentView(content: visibleContent)
        }
        if !toolActivities.isEmpty {
            toolActivityList(toolActivities)
        }
    }

    private var timelineBody: some View {
        ForEach(timeline) { entry in
            Group {
                switch entry.kind {
                case .reasoning:
                    if showsReasoning, !entry.text.isEmpty {
                        reasoningView(
                            entry.text,
                            isActive: isStreaming && entry.id == timeline.last?.id
                        )
                    }
                case .content:
                    if !entry.text.isEmpty {
                        MessageContentView(
                            content: CodingWorkspace.visibleAssistantText(entry.text)
                        )
                    }
                case .tools:
                    if !entry.activities.isEmpty {
                        toolActivityList(entry.activities)
                    }
                }
            }
        }
    }

    private func reasoningView(_ reasoning: String, isActive: Bool) -> some View {
        StreamingReasoningDisclosure(reasoning: reasoning, isActive: isActive)
    }

    private var stats: some View {
        AppFlowLayout(spacing: 12, rowSpacing: 5) {
            if let hostName = message.inferenceHostName {
                Label(
                    hostName,
                    systemImage: message.inferenceHostID == InferenceHostOption.localID
                        ? "desktopcomputer"
                        : "network"
                )
                .help("Inference ran on \(hostName)")
            }
            if let source = message.inferenceSource, source == "external" || source == "mixed" {
                Label(source == "external" ? "Paid API" : "Mixed route", systemImage: "cloud")
                    .help(message.providerID.map { "Provider: \($0)" } ?? "External provider")
            }
            if let rate = message.tokensPerSecond {
                Label(
                    "\(rate, specifier: "%.1f") \(message.inferenceSource == "external" ? "effective tok/s" : "tok/s")",
                    systemImage: "gauge.with.dots.needle.50percent"
                )
                .help(
                    message.inferenceSource == "external"
                        ? "Completion tokens divided by paid-provider request latency; upstream decode time was not reported"
                        : "Model tokens per decode second, including reasoning and tool protocol"
                )
            }
            if let ttft = message.timeToFirstTokenSeconds {
                Label("\(ttft, specifier: "%.2f")s TTFT", systemImage: "timer")
                    .help(ttftHelp)
                    .accessibilityElement(children: .ignore)
                    .accessibilityIdentifier("message-ttft")
                    .accessibilityLabel(String(format: "Time to first output: %.2f seconds", ttft))
            }
            if let cached = message.cachedPromptTokens,
               let prompt = message.promptTokens,
               cached > 0,
               prompt > 0 {
                Text("\(cached)/\(prompt) prefix cached")
                    .help("Prompt tokens reused without full prefill")
            }
            if let tokens = message.generatedTokens {
                Text("\(tokens) total model tokens")
                    .help("Includes answer, reasoning, and tool protocol tokens")
            }
            if let latency = message.providerLatencySeconds {
                Text("\(latency, specifier: "%.2f")s API")
            }
            if let cost = message.providerCostUSD, cost > 0 {
                Text(cost, format: .currency(code: "USD").precision(.fractionLength(4...6)))
                    .help("Estimated provider cost from configured token pricing")
            }
            if message.wasCancelled {
                Text("Stopped")
            }
        }
        .font(.system(size: 10).monospacedDigit())
        .foregroundStyle(.secondary)
        .padding(.top, 6)
    }

    private var ttftHelp: String {
        var parts: [String] = []
        if let load = message.modelLoadSeconds, load > 0.001 {
            parts.append("model load \(load.formatted(.number.precision(.fractionLength(2))))s")
        }
        if let queue = message.queueWaitSeconds, queue > 0.001 {
            parts.append("queue \(queue.formatted(.number.precision(.fractionLength(2))))s")
        }
        if let prefill = message.promptEvalSeconds, prefill > 0.001 {
            parts.append("prompt prefill \(prefill.formatted(.number.precision(.fractionLength(2))))s")
        }
        if let cached = message.cachedPromptTokens, cached > 0 {
            parts.append("\(cached) cached prompt tokens")
        }
        return parts.isEmpty
            ? "Time from request admission to the first model token"
            : "First-token breakdown: " + parts.joined(separator: ", ")
    }

    private var toolCalls: [APIToolCall] {
        guard
            let json = message.toolCallsJSON,
            let data = json.data(using: .utf8)
        else {
            return []
        }
        let decoded = (try? JSONDecoder().decode([APIToolCall].self, from: data)) ?? []
        return decoded.filter(CodingWorkspace.supports)
    }

    private var hasNoVisibleOutput: Bool {
        visibleContent.isEmpty
            && message.reasoningContent?.isEmpty != false
            && message.toolCallsJSON?.isEmpty != false
            && message.toolActivityJSON?.isEmpty != false
    }

    private var toolActivities: [CodingToolActivity] {
        if
            let json = message.toolActivityJSON,
            let data = json.data(using: .utf8),
            let activities = try? JSONDecoder().decode([CodingToolActivity].self, from: data)
        {
            return activities.filter { CodingWorkspace.supports($0.call) }
        }
        return toolCalls.map { CodingToolActivity(call: $0, state: .requested) }
    }

    private var timeline: [AssistantTimelineEntry] {
        guard
            let json = message.timelineJSON,
            let data = json.data(using: .utf8)
        else { return [] }
        return (try? JSONDecoder().decode([AssistantTimelineEntry].self, from: data)) ?? []
    }

    private func toolActivityList(_ activities: [CodingToolActivity]) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(activities.filter { ChatPictures.supports($0.call) }) { activity in
                ChatPictureView(activity: activity, conversationID: message.conversation?.id)
            }
            ForEach(activities.filter { !ChatPictures.supports($0.call) }) { activity in
                VStack(alignment: .leading, spacing: 0) {
                    Button {
                        withAnimation(.easeInOut(duration: 0.14)) {
                            if expandedToolIDs.contains(activity.id) {
                                expandedToolIDs.remove(activity.id)
                            } else {
                                expandedToolIDs.insert(activity.id)
                            }
                        }
                    } label: {
                        HStack(spacing: 8) {
                            Image(
                                systemName: expandedToolIDs.contains(activity.id)
                                    ? "chevron.down"
                                    : "chevron.right"
                            )
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(.secondary)
                            .frame(width: 12)
                            Image(systemName: statusIcon(activity.state))
                                .foregroundStyle(statusColor(activity.state))
                                .frame(width: 16)
                            Text(summary(of: activity))
                                .font(.callout.weight(.medium))
                                .lineLimit(1)
                            Spacer()
                            Text(statusLabel(activity.state))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    if expandedToolIDs.contains(activity.id) {
                        toolActivityDetails(activity)
                            .padding(.top, 8)
                            .padding(.leading, 20)
                    }
                }
                .accessibilityIdentifier("tool-call-\(activity.call.function.name)")
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(AppStyle.surface, in: RoundedRectangle(cornerRadius: 8))
                .overlay {
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(AppStyle.line.opacity(0.65), lineWidth: 1)
                }
            }
            if activities.contains(where: { !$0.fileChanges.isEmpty }) {
                codeChanges(activities)
            }
        }
    }

    private func summary(of activity: CodingToolActivity) -> String {
        // One call can change several files, which only the tool host knows how to name.
        if activity.call.function.name == "apply_patch", let title = activity.title { return title }
        return CodingWorkspace.activitySummary(of: activity.call)
    }

    @ViewBuilder
    private func toolActivityDetails(_ activity: CodingToolActivity) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(
                Array(CodingWorkspace.activityDetails(of: activity.call).enumerated()),
                id: \.offset
            ) { _, detail in
                LabeledContent(detail.0, value: detail.1)
                    .font(.caption)
            }
            if let output = activity.output, !output.isEmpty {
                Text(activity.state == .failed || activity.state == .denied ? "Message" : "Result")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                ScrollView([.horizontal, .vertical]) {
                    Text(CodingWorkspace.displayResult(output))
                        .font(.caption.monospaced())
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(maxHeight: 220)
            }
        }
    }

    private func codeChanges(_ activities: [CodingToolActivity]) -> some View {
        let changes = activities.flatMap { activity in
            activity.fileChanges.enumerated().map { index, change in
                // The first keeps the plain identifier that a single change always had.
                (id: index == 0 ? activity.id : "\(activity.id)-\(index)", change: change)
            }
        }
        return VStack(alignment: .leading, spacing: 8) {
            Button {
                withAnimation(.easeInOut(duration: 0.16)) {
                    showsCodeChanges.toggle()
                }
            } label: {
                HStack {
                    Label(
                        "Code changes (\(changes.count))",
                        systemImage: "doc.badge.gearshape"
                    )
                    Spacer()
                    Image(systemName: showsCodeChanges ? "chevron.down" : "chevron.right")
                        .font(.caption.weight(.semibold))
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .font(.callout.weight(.semibold))
            .foregroundStyle(AppStyle.green)
            .accessibilityIdentifier("code-changes")

            if showsCodeChanges {
                VStack(alignment: .leading, spacing: 12) {
                    ForEach(changes, id: \.id) { id, change in
                        let path = change.path
                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                Label(path, systemImage: "doc.text")
                                    .font(.caption.weight(.semibold))
                                Spacer()
                                if CodingWorkspace.fileURL(
                                    relativePath: path,
                                    workspaceRoot: workspaceRoot
                                ) != nil {
                                    Button {
                                        openFile(path)
                                    } label: {
                                        Label("Open File", systemImage: "arrow.up.forward.app")
                                    }
                                    .buttonStyle(.borderless)
                                    Button {
                                        revealFile(path)
                                    } label: {
                                        Label("Reveal", systemImage: "folder")
                                    }
                                    .buttonStyle(.borderless)
                                }
                            }
                            ScrollView([.horizontal, .vertical]) {
                                Text(change.patch)
                                    .font(.caption.monospaced())
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .accessibilityIdentifier("change-patch-\(id)")
                            }
                            .frame(maxHeight: 280)
                            .padding(8)
                            .background(Color(nsColor: .textBackgroundColor))
                            .clipShape(RoundedRectangle(cornerRadius: 5, style: .continuous))
                        }
                    }
                }
                .padding(.top, 4)
            }
        }
        .padding(10)
        .background(AppStyle.green.opacity(0.08))
        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
    }

    private func statusIcon(_ state: CodingToolState) -> String {
        switch state {
        case .requested: "wrench.and.screwdriver"
        case .queued: "clock"
        case .running: "arrow.trianglehead.2.clockwise.rotate.90"
        case .succeeded: "checkmark.circle.fill"
        case .denied: "hand.raised.fill"
        case .failed: "xmark.circle.fill"
        }
    }

    private func statusColor(_ state: CodingToolState) -> Color {
        switch state {
        case .requested, .queued, .running: .secondary
        case .succeeded: .green
        case .denied: .orange
        case .failed: .red
        }
    }

    private func statusLabel(_ state: CodingToolState) -> String {
        switch state {
        case .requested: "Requested"
        case .queued: "Queued"
        case .running: "Running"
        case .succeeded: "Done"
        case .denied: "Denied"
        case .failed: "Failed"
        }
    }

    private func openFile(_ path: String) {
        guard let url = CodingWorkspace.fileURL(relativePath: path, workspaceRoot: workspaceRoot) else {
            return
        }
        NSWorkspace.shared.open(url)
    }

    private func revealFile(_ path: String) {
        guard let url = CodingWorkspace.fileURL(relativePath: path, workspaceRoot: workspaceRoot) else {
            return
        }
        NSWorkspace.shared.activateFileViewerSelecting([url])
    }

    private func copyMessage() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(visibleContent, forType: .string)
    }
}

private struct StreamingReasoningDisclosure: View {
    let reasoning: String
    let isActive: Bool
    @State private var isExpanded = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button {
                withAnimation(.easeInOut(duration: 0.14)) {
                    isExpanded.toggle()
                }
            } label: {
                HStack(spacing: 7) {
                    Image(systemName: isExpanded ? "chevron.down" : "chevron.right")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.secondary)
                        .frame(width: 12)
                    if isActive {
                        ProgressView()
                            .controlSize(.mini)
                    } else {
                        Image(systemName: "sparkle")
                            .foregroundStyle(.secondary)
                    }
                    Text(isActive ? "Reasoning…" : "Reasoning")
                        .font(.system(size: 12, weight: .medium))
                    Spacer()
                }
                .padding(.vertical, 7)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .frame(maxWidth: .infinity, alignment: .leading)
            if isExpanded {
                MessageContentView(content: reasoning)
                    .foregroundStyle(.secondary)
                    .padding(.leading, 16)
                    .padding(.vertical, 8)
                    .overlay(alignment: .leading) {
                        RoundedRectangle(cornerRadius: 1)
                            .fill(isActive ? AppStyle.accent.opacity(0.6) : AppStyle.line)
                            .frame(width: 2)
                    }
                    .padding(.leading, 5)
            }
        }
        .font(.callout)
        .accessibilityIdentifier("message-reasoning")
        .onAppear {
            isExpanded = isActive
        }
        .onChange(of: isActive) {
            withAnimation(.easeInOut(duration: 0.14)) {
                isExpanded = isActive
            }
        }
    }
}
