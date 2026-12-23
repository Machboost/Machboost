import AppKit
import SwiftUI

struct ModelSearchField: NSViewRepresentable {
    @Binding var text: String
    let placeholder: String
    let accessibilityIdentifier: String

    func makeCoordinator() -> Coordinator {
        Coordinator(parent: self)
    }

    func makeNSView(context: Context) -> NSSearchField {
        let field = NSSearchField()
        field.controlSize = .large
        field.font = .systemFont(ofSize: 13)
        field.placeholderString = placeholder
        field.delegate = context.coordinator
        field.sendsSearchStringImmediately = true
        field.setAccessibilityIdentifier(accessibilityIdentifier)
        return field
    }

    func updateNSView(_ field: NSSearchField, context: Context) {
        context.coordinator.parent = self
        field.placeholderString = placeholder
        if field.stringValue != text {
            field.stringValue = text
        }
    }

    final class Coordinator: NSObject, NSSearchFieldDelegate {
        var parent: ModelSearchField

        init(parent: ModelSearchField) {
            self.parent = parent
        }

        func controlTextDidChange(_ notification: Notification) {
            guard let field = notification.object as? NSSearchField else { return }
            let next = field.stringValue
            guard next != parent.text else { return }
            parent.text = next
        }
    }
}

struct ModelsView: View {
    private enum Source: String, CaseIterable { case local = "Local", online = "Online" }
    @Environment(AppState.self) private var appState
    @State private var source: Source = .local
    @State private var search = ""
    @State private var advancedRepository = ""
    @State private var pendingDownload: CatalogModel?
    @State private var pendingRepository: String?
    @State private var pendingAddon: CatalogModel?
    @State private var pendingDeletion: CatalogModel?
    @State private var hubModels: [CatalogModel] = []
    @State private var isSearchingHub = false
    @State private var hubSearchTask: Task<Void, Never>?

    var body: some View {
        VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    AppPageHeading("Models", subtitle: "Your model library")
                    Spacer()
                    Button {
                        Task {
                            await appState.refreshProviders()
                            if source == .local { await appState.refreshAll() }
                        }
                    } label: {
                        Image(systemName: "arrow.clockwise")
                    }
                    .buttonStyle(AppIconButtonStyle())
                    .help("Refresh models")
                }
                AppFlowLayout(spacing: 8) {
                    AppBadge("\(appState.catalog.filter(\.cached).count) downloaded", symbol: "internaldrive")
                    AppBadge("\(appState.loadedModels.count) loaded", symbol: "memorychip", color: AppStyle.accent)
                    AppBadge("\(onlineModels.count) online", symbol: "cloud")
                }
                AppSegmentedPicker(
                    "Model source",
                    selection: $source,
                    options: [
                        .init(value: Source.local, title: Source.local.rawValue, symbol: "desktopcomputer"),
                        .init(value: Source.online, title: Source.online.rawValue, symbol: "cloud"),
                    ]
                )
                .frame(maxWidth: 300)
            }
            .padding(24)

            Divider()

            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    ModelSearchField(
                        text: $search,
                        placeholder: "Search models",
                        accessibilityIdentifier: "models-page-search-field"
                    )
                    .frame(height: 32)

                    if source == .online {
                        onlineLibrary
                    } else {
                        if !appState.downloads.isEmpty {
                            activeDownloadsSection
                        }
                        if !downloadedModels.isEmpty {
                            modelSection(title: "Downloaded", models: downloadedModels)
                        }
                        if !recommendedModels.isEmpty {
                            modelSection(title: "Recommended", models: recommendedModels)
                        }
                        modelSection(title: "Catalog", models: remainingModels)
                        if isSearchingHub {
                            HStack(spacing: 8) {
                                ProgressView()
                                    .controlSize(.small)
                                Text("Searching Hugging Face")
                                    .foregroundStyle(.secondary)
                            }
                        } else if !filteredHubModels.isEmpty {
                            modelSection(title: "Hugging Face", models: filteredHubModels)
                            Text("Live MLX results. MachBoost checks runtime compatibility before downloading weights.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        advancedSection
                    }
                }
                .padding(24)
                .frame(maxWidth: 1000, alignment: .leading)
                .frame(maxWidth: .infinity)
            }
        }
        .background(AppStyle.canvas)
        .confirmationDialog(
            "Download model?",
            isPresented: Binding(
                get: { pendingDownload != nil || pendingRepository != nil },
                set: { if !$0 { pendingDownload = nil; pendingRepository = nil } }
            )
        ) {
            Button("Download") {
                let model = pendingDownload?.name ?? pendingRepository
                pendingDownload = nil
                pendingRepository = nil
                if let model {
                    Task { await appState.pull(model: model) }
                }
            }
            Button("Cancel", role: .cancel) {
                pendingDownload = nil
                pendingRepository = nil
            }
        } message: {
            if let model = pendingDownload {
                Text(downloadMessage(for: model))
            } else if let repository = pendingRepository {
                Text("MachBoost will verify \(repository) against the bundled MLX runtime before downloading its weights.")
            }
        }
        .confirmationDialog(
            "Download speed add-on?",
            isPresented: Binding(
                get: { pendingAddon != nil },
                set: { if !$0 { pendingAddon = nil } }
            ),
            presenting: pendingAddon?.speedAddon
        ) { addon in
            Button("Download") {
                Task { await appState.pull(model: addon.repository) }
            }
            Button("Cancel", role: .cancel) {}
        } message: { addon in
            Text(
                "Download \(addon.repository) (\(addon.sizeText), \(addon.license)) from Hugging Face? "
                    + "It guesses the next words, and the model checks every one before you see it."
            )
        }
        .confirmationDialog(
            "Delete downloaded model?",
            isPresented: Binding(
                get: { pendingDeletion != nil },
                set: { if !$0 { pendingDeletion = nil } }
            )
        ) {
            Button("Delete Model", role: .destructive) {
                let model = pendingDeletion?.name
                pendingDeletion = nil
                if let model {
                    Task { await appState.deleteModel(model) }
                }
            }
            Button("Cancel", role: .cancel) {
                pendingDeletion = nil
            }
        } message: {
            if let model = pendingDeletion {
                Text(deleteMessage(for: model))
            }
        }
        .onChange(of: search) { _, value in
            scheduleHubSearch(value)
        }
        .task { await appState.refreshProviders() }
        .onChange(of: source) {
            search = ""
            hubSearchTask?.cancel()
            hubModels = []
            isSearchingHub = false
            Task { await appState.refreshProviders() }
        }
        .onDisappear {
            hubSearchTask?.cancel()
        }
    }

    private var onlineModels: [PaidModelChoice] {
        appState.providers.filter(\.enabled).flatMap { provider in
            provider.models.filter { $0 != "*" }.map {
                PaidModelChoice(providerID: provider.id, providerName: provider.name, model: $0, hasSecret: provider.hasSecret)
            }
        }.filter { $0.matches(search) }
    }

    @ViewBuilder
    private var onlineLibrary: some View {
        if onlineModels.isEmpty {
            ContentUnavailableView {
                Label(appState.isRefreshingProviders ? "Loading online models" : "No online models", systemImage: "cloud")
            } description: {
                Text(appState.providerError ?? (search.isEmpty ? "No configured provider models." : "No matching online models."))
            }
        } else {
            ForEach(onlineModels) { model in
                HStack(spacing: 12) {
                    AppIconTile(symbol: "cloud", size: 36)
                    VStack(alignment: .leading, spacing: 4) {
                        Text(model.model).font(.body.weight(.semibold)).textSelection(.enabled)
                        Text(model.providerName).font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer(minLength: 8)
                    AppBadge(model.hasSecret ? "Configured" : "API key required", color: model.hasSecret ? AppStyle.green : AppStyle.amber)
                    Button {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(model.model, forType: .string)
                    } label: {
                        Image(systemName: "doc.on.doc")
                    }
                    .buttonStyle(AppIconButtonStyle())
                    .help("Copy model ID")
                }
                .padding(.vertical, 12)
                Divider()
            }
        }
    }

    private var activeDownloadsSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Active Downloads")
                .font(.headline)
            ForEach(appState.downloads.keys.sorted(), id: \.self) { model in
                if let event = appState.downloads[model] {
                    ActiveDownloadRow(
                        model: model,
                        event: event,
                        onCancel: { Task { await appState.cancelPull(model: model) } }
                    )
                }
            }
        }
    }

    @ViewBuilder
    private func modelSection(title: String, models: [CatalogModel]) -> some View {
        if !models.isEmpty {
            VStack(alignment: .leading, spacing: 0) {
                HStack(spacing: 8) {
                    Text(title)
                        .font(.system(size: 13, weight: .semibold))
                    Text("\(models.count)")
                        .font(.system(size: 11).monospacedDigit())
                        .foregroundStyle(.tertiary)
                }
                .padding(.bottom, 12)
                ForEach(models) { model in
                    ModelRow(
                        model: model,
                        loaded: appState.loadedModels.contains {
                            $0.model == model.repository || $0.model == model.name
                        },
                        loading: appState.loadingModels.contains(model.name),
                        deleting: appState.deletingModels.contains(model.name),
                        download: appState.downloads[model.name],
                        drafting: appState.loadedModels.first {
                            $0.model == model.repository || $0.model == model.name
                        }?.batching?.drafting,
                        addonDownloading: model.speedAddon.map {
                            appState.downloads[$0.repository] != nil
                        } ?? false,
                        onDownload: { pendingDownload = model },
                        onDownloadAddon: { pendingAddon = model },
                        onCancel: { Task { await appState.cancelPull(model: model.name) } },
                        onLoad: {
                            Task { await appState.load(model: model.name) }
                        },
                        onUnload: {
                            Task { await appState.stop(model: model.name) }
                        },
                        onDelete: { pendingDeletion = model }
                    )
                    if model.id != models.last?.id {
                        Divider().padding(.leading, 56)
                    }
                }
            }
        }
    }

    private var advancedSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Advanced repository")
                .font(.headline)
            HStack {
                TextField("mlx-community/model-name", text: $advancedRepository)
                    .textFieldStyle(AppTextFieldStyle())
                Button {
                    let repository = advancedRepository.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !repository.isEmpty else { return }
                    pendingRepository = repository
                } label: {
                    Label("Verify and download", systemImage: "checkmark.shield")
                }
                .disabled(advancedRepository.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            Text("MLX and MLX-VLM Hugging Face repositories are supported in this app release.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding(.top, 4)
    }

    private var filteredModels: [CatalogModel] {
        let query = search.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !query.isEmpty else { return appState.catalog }
        return appState.catalog.filter {
            $0.name.lowercased().contains(query)
                || $0.displayName.lowercased().contains(query)
                || ($0.repository?.lowercased().contains(query) ?? false)
        }
    }

    private var downloadedModels: [CatalogModel] {
        filteredModels.filter { $0.cached && appState.downloads[$0.name] == nil }
    }

    private var recommendedModels: [CatalogModel] {
        filteredModels.filter { !$0.cached && $0.recommended && appState.downloads[$0.name] == nil }
    }

    private var remainingModels: [CatalogModel] {
        filteredModels.filter { !$0.cached && !$0.recommended && appState.downloads[$0.name] == nil }
    }

    private var filteredHubModels: [CatalogModel] {
        let localNames = Set(appState.catalog.flatMap { [$0.name, $0.repository].compactMap { $0 } })
        return hubModels.filter {
            !localNames.contains($0.name)
                && !($0.repository.map(localNames.contains) ?? false)
                && appState.downloads[$0.name] == nil
        }
    }

    private func scheduleHubSearch(_ value: String) {
        guard source == .local else { return }
        hubSearchTask?.cancel()
        let query = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard query.count >= 2 else {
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

    private func downloadMessage(for model: CatalogModel) -> String {
        let source = model.backend == "ollama-mlx" ? "Ollama" : "Hugging Face"
        var pieces = ["Download \(model.displayName) through \(source)?"]
        if let size = model.downloadSizeGB {
            pieces.append("Estimated download: \(size.formatted(.number.precision(.fractionLength(1)))) GB.")
        }
        pieces.append(
            model.backend == "ollama-mlx"
                ? "Weights stay in your local Ollama model cache."
                : "Weights stay in your local Hugging Face cache."
        )
        return pieces.joined(separator: " ")
    }

    private func deleteMessage(for model: CatalogModel) -> String {
        var pieces = ["Delete \(model.displayName) from this Mac?"]
        if let size = model.diskSizeGB {
            pieces.append(
                "This will free about \(size.formatted(.number.precision(.fractionLength(2)))) GB."
            )
        }
        if appState.loadedModels.contains(where: { $0.model == model.repository || $0.model == model.name }) {
            pieces.append("The resident model will be unloaded first.")
        }
        pieces.append("You can download it again later.")
        return pieces.joined(separator: " ")
    }
}

private struct ModelRow: View {
    let model: CatalogModel
    let loaded: Bool
    let loading: Bool
    let deleting: Bool
    let download: PullEvent?
    let drafting: ModelInstance.Batching.Drafting?
    let addonDownloading: Bool
    let onDownload: () -> Void
    let onDownloadAddon: () -> Void
    let onCancel: () -> Void
    let onLoad: () -> Void
    let onUnload: () -> Void
    let onDelete: () -> Void

    var body: some View {
        HStack(alignment: .top, spacing: 14) {
            AppIconTile(
                symbol: model.makesImages ? "photo.fill"
                    : model.supportsReasoning
                    ? "brain.fill"
                    : model.supportsVision ? "eye.fill" : "text.bubble.fill",
                color: model.supportsVision ? .teal : AppStyle.accent,
                size: 38
            )

            VStack(alignment: .leading, spacing: 7) {
                AppFlowLayout(spacing: 8, rowSpacing: 5) {
                    Text(model.displayName)
                        .font(.system(size: 13, weight: .semibold))
                        .lineLimit(2)
                    if loaded {
                        AppBadge("Loaded", symbol: "memorychip.fill", color: AppStyle.accent)
                    } else if model.support == "missing_runtime" {
                        AppBadge("Runtime unavailable", symbol: "exclamationmark.triangle", color: .orange)
                    } else if model.support == "unsupported" {
                        AppBadge("Architecture unsupported", symbol: "exclamationmark.triangle", color: .orange)
                    } else if !model.tested {
                        AppBadge("Verify before download", symbol: "checkmark.shield")
                    } else if model.cached {
                        AppBadge("Downloaded", symbol: "checkmark.circle")
                    }
                }
                Text(model.name)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .textSelection(.enabled)
                AppFlowLayout(spacing: 5, rowSpacing: 4) {
                    AppBadge(model.backend.uppercased(), color: .teal)
                    ForEach(model.capabilities, id: \.self) { capability in
                        AppBadge(capability.capitalized)
                    }
                }
                AppFlowLayout(spacing: 12, rowSpacing: 4) {
                    if let size = model.diskSizeGB {
                        Text("\(size.formatted(.number.precision(.fractionLength(2)))) GB on disk")
                    } else if let size = model.downloadSizeGB {
                        Text("~\(size.formatted(.number.precision(.fractionLength(1)))) GB download")
                    }
                    if let memory = model.minimumMemoryGB {
                        Text("\(Int(memory)) GB memory")
                    }
                    if let contextLength = model.contextLength {
                        Text("\(contextLength.formatted()) context")
                    }
                }
                .font(.caption)
                .foregroundStyle(.secondary)

                if model.support != "ready", let reason = model.supportReason {
                    Text(reason)
                        .font(.caption)
                        .foregroundStyle(AppStyle.amber)
                        .lineLimit(2)
                }
                if let sourceRepository = model.sourceRepository {
                    Text(sourceRepository)
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                }

                if let addon = model.speedAddon, model.cached {
                    SpeedAddonRow(
                        addon: addon,
                        drafting: drafting,
                        loaded: loaded,
                        downloading: addonDownloading,
                        onDownload: onDownloadAddon
                    )
                }

                if let download {
                    ModelDownloadProgress(event: download)
                }
            }

            if loading || deleting {
                ProgressView()
                    .controlSize(.small)
                    .accessibilityLabel(
                        deleting ? "Deleting \(model.displayName)" : "Loading \(model.displayName)"
                    )
            } else if download != nil {
                Button(action: onCancel) {
                    Image(systemName: "xmark")
                }
                .accessibilityLabel("Cancel download for \(model.displayName)")
                .help("Cancel download")
            } else if loaded {
                HStack(spacing: 8) {
                    Button(action: onUnload) {
                        Image(systemName: "eject")
                    }
                    .accessibilityLabel("Unload \(model.displayName)")
                    .help("Unload model")
                    if model.cached {
                        deleteButton
                    }
                }
            } else if
                !model.cached,
                model.support != "unsupported",
                model.support != "missing_runtime"
            {
                Button(action: onDownload) {
                    Image(systemName: "arrow.down.circle")
                }
                .accessibilityLabel("Download \(model.displayName)")
                .accessibilityIdentifier("download-model-\(model.name)")
                .help("Download model")
            } else if model.cached {
                HStack(spacing: 8) {
                    // An image model loads when a picture is asked for, and leaves soon after.
                    if model.support == "ready", !model.makesImages {
                        Button(action: onLoad) {
                            Image(systemName: "play.fill")
                        }
                        .accessibilityLabel("Load \(model.displayName)")
                        .accessibilityIdentifier("load-model-\(model.name)")
                        .help("Load and warm model")
                    }
                    deleteButton
                }
            }
        }
        .buttonStyle(AppIconButtonStyle())
        .padding(.vertical, 16)
        .padding(.horizontal, 4)
    }

    private var deleteButton: some View {
        Button(action: onDelete) {
            Image(systemName: "trash")
        }
        .accessibilityLabel("Delete \(model.displayName)")
        .accessibilityIdentifier("delete-model-\(model.name)")
        .help("Delete downloaded model")
    }
}

private struct SpeedAddonRow: View {
    let addon: SpeedAddon
    let drafting: ModelInstance.Batching.Drafting?
    let loaded: Bool
    let downloading: Bool
    let onDownload: () -> Void

    var body: some View {
        AppFlowLayout(spacing: 8, rowSpacing: 5) {
            Label(statusText, systemImage: "hare")
                .font(.caption)
                .foregroundStyle(drafting?.active == true ? AppStyle.green : Color.secondary)
            if !addon.cached && !downloading {
                Button("Download \(addon.sizeText)", action: onDownload)
                    .buttonStyle(.plain)
                    .foregroundStyle(AppStyle.green)
                    .font(.caption)
                    .accessibilityIdentifier("download-speed-addon-\(addon.repository)")
            }
        }
        .accessibilityElement(children: .contain)
    }

    private var statusText: String {
        addon.statusText(drafting: drafting, loaded: loaded, downloading: downloading)
    }
}

extension SpeedAddon {
    var sizeText: String {
        "\(downloadSizeGB.formatted(.number.precision(.fractionLength(1)))) GB"
    }

    func statusText(
        drafting: ModelInstance.Batching.Drafting?, loaded: Bool, downloading: Bool
    ) -> String {
        if downloading { return "Downloading speed add-on" }
        if drafting?.active == true { return "Speed add-on is on" }
        if let reason = drafting?.reason { return "Speed add-on is off: \(reason)" }
        guard cached else { return "Speed add-on for faster replies to one person" }
        return loaded ? "Reload the model to use its speed add-on" : "Speed add-on is ready"
    }
}

private struct ActiveDownloadRow: View {
    let model: String
    let event: PullEvent
    let onCancel: () -> Void

    var body: some View {
        HStack(alignment: .top, spacing: 14) {
            AppIconTile(symbol: "arrow.down", size: 38)
            VStack(alignment: .leading, spacing: 10) {
                Text(model)
                    .font(.system(size: 13, weight: .medium))
                    .textSelection(.enabled)
                    .lineLimit(1)
                    .truncationMode(.middle)
                ModelDownloadProgress(event: event)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            Button(action: onCancel) {
                Image(systemName: "xmark")
            }
            .buttonStyle(AppIconButtonStyle())
            .accessibilityLabel("Cancel download for \(model)")
            .help("Cancel download")
        }
        .padding(16)
        .background(AppStyle.surface, in: RoundedRectangle(cornerRadius: AppStyle.cardRadius, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: AppStyle.cardRadius, style: .continuous)
                .stroke(AppStyle.accent.opacity(0.25), lineWidth: 1)
        }
    }
}

private struct ModelDownloadProgress: View {
    let event: PullEvent

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 8) {
                Text(event.file ?? event.status ?? "Preparing download")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                Spacer()
                if let detail = progressDetail {
                    Text(detail)
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }
            AppFlowLayout(spacing: 10, rowSpacing: 4) {
                if let filesCompleted = event.filesCompleted,
                   let filesTotal = event.filesTotal,
                   filesTotal > 0 {
                    Text("\(filesCompleted) of \(filesTotal) files")
                }
                if let speed = event.speedBytesPerSecond, speed > 0 {
                    Text("\(Self.bytes(speed))/s")
                }
                if let eta = event.etaSeconds, eta > 0 {
                    Text("about \(Self.duration(eta)) left")
                }
            }
            .font(.caption2.monospacedDigit())
            .foregroundStyle(.secondary)
            if let completed = event.completed, let total = event.total, total > 0 {
                ProgressView(value: Double(completed), total: Double(total))
            } else {
                ProgressView()
                    .controlSize(.small)
            }
        }
        .accessibilityIdentifier("model-download-progress")
    }

    private var progressDetail: String? {
        guard let completed = event.completed, let total = event.total, total > 0 else {
            return nil
        }
        let percent = Int((Double(completed) / Double(total) * 100).rounded())
        guard event.unit == "bytes" else { return "\(percent)%" }
        let completedText = ByteCountFormatter.string(fromByteCount: completed, countStyle: .file)
        let totalText = ByteCountFormatter.string(fromByteCount: total, countStyle: .file)
        return "\(percent)%  \(completedText) / \(totalText)"
    }

    private static func bytes(_ value: Double) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(value), countStyle: .file)
    }

    private static func duration(_ seconds: Double) -> String {
        let formatter = DateComponentsFormatter()
        formatter.unitsStyle = .abbreviated
        formatter.allowedUnits = seconds >= 3600 ? [.hour, .minute] : [.minute, .second]
        formatter.maximumUnitCount = 2
        return formatter.string(from: seconds) ?? "a moment"
    }
}

struct ModelOnboardingView: View {
    @Environment(AppState.self) private var appState
    @State private var pendingDownload: CatalogModel?

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                VStack(alignment: .leading, spacing: 3) {
                    Text("Choose your first model")
                        .font(.title2.weight(.semibold))
                    Text("Nothing downloads until you confirm it.")
                        .foregroundStyle(.secondary)
                }
                Spacer()
                if appState.catalog.contains(where: \.cached) {
                    Button("Continue") {
                        appState.showOnboarding = false
                    }
                    .buttonStyle(.appPrimary)
                } else if let recommendedModel {
                    Button {
                        pendingDownload = recommendedModel
                    } label: {
                        Label(
                            "Download \(recommendedModel.displayName)",
                            systemImage: "arrow.down.circle"
                        )
                    }
                    .accessibilityIdentifier("onboarding-download-model")
                    .buttonStyle(.appPrimary)
                }
            }
            .padding(20)
            Divider()
            ModelsView()
        }
        .frame(minWidth: 760, minHeight: 600)
        .interactiveDismissDisabled(!appState.catalog.contains(where: \.cached))
        .confirmationDialog(
            "Download model?",
            isPresented: Binding(
                get: { pendingDownload != nil },
                set: { if !$0 { pendingDownload = nil } }
            )
        ) {
            Button("Download") {
                let model = pendingDownload?.name
                pendingDownload = nil
                if let model {
                    Task { await appState.pull(model: model) }
                }
            }
            Button("Cancel", role: .cancel) {
                pendingDownload = nil
            }
        } message: {
            if let model = pendingDownload {
                Text("Download \(model.displayName) from Hugging Face? Weights stay in your local cache.")
            }
        }
    }

    private var recommendedModel: CatalogModel? {
        appState.catalog.first {
            $0.recommended && !$0.cached && $0.support == "ready"
        }
    }
}
