import AppKit
import MachBoostDaemonClient
import SwiftUI

struct ServerView: View {
    enum Mode: String, CaseIterable, Identifiable {
        case overview = "Overview"
        case developer = "Developer"
        case team = "Team"
        case memory = "Memory & fallback"
        case logs = "Logs & evals"
        var id: Self { self }
    }

    @Environment(AppState.self) private var appState
    @State private var mode: Mode = .overview
    @State private var draftConfiguration = ServerConfiguration()
    @State private var revealToken = false
    @State private var keyAllowsConnectors = false
    @State private var newKeyName = ""
    @State private var allowedModels = ""
    @State private var keyConcurrency = 2
    @State private var keyRateLimit = 60
    @State private var traceMode = "metadata"
    @State private var retentionDays = 7
    @State private var keepTracesForever = false
    @State private var traceStorageMB = 256
    @State private var selectedTraceIDs: Set<String> = []
    @State private var judgeModel = ""
    @State private var loadModel = ""
    @State private var loadKeepAlive = "forever"
    @State private var compileWarmup = true
    @State private var memorySearch = ""
    @State private var providerName = ""
    @State private var providerURL = "https://"
    @State private var providerModels = ""
    @State private var providerAPIKey = ""
    @State private var providerBudget = ""
    @State private var pricingProvider: ProviderSummary?

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                AppPageHeading("Server", subtitle: "Inference and API activity")
                Spacer()
                statusLabel
                Button {
                    Task {
                        if appState.serverIsRunning {
                            await appState.pauseServer()
                        } else {
                            await appState.resumeServer()
                        }
                    }
                } label: {
                    Image(systemName: appState.serverIsRunning ? "pause.fill" : "play.fill")
                }
                .buttonStyle(AppIconButtonStyle(selected: appState.serverIsRunning))
                .help(appState.serverIsRunning ? "Pause server" : "Resume server")
                Button {
                    Task { await appState.refreshMetrics() }
                } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(AppIconButtonStyle())
                .help("Refresh server")
            }
            .padding(24)

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 24) {
                    ForEach(Mode.allCases) { tab in
                        Button { mode = tab } label: {
                            VStack(spacing: 12) {
                                Text(tab.rawValue)
                                    .font(.system(size: 12, weight: mode == tab ? .semibold : .medium))
                                    .foregroundStyle(mode == tab ? AppStyle.accent : .secondary)
                                Rectangle()
                                    .fill(mode == tab ? AppStyle.accent : .clear)
                                    .frame(height: 2)
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityAddTraits(mode == tab ? .isSelected : [])
                    }
                }
                .padding(.horizontal, 24)
            }

            Divider()

            ScrollView {
                Group {
                    switch mode {
                    case .overview:
                        overview
                    case .developer:
                        developer
                    case .team:
                        team
                    case .memory:
                        memoryAndFallback
                    case .logs:
                        logsAndEvaluations
                    }
                }
                .padding(24)
                .frame(maxWidth: 1080, alignment: .leading)
                .frame(maxWidth: .infinity)
            }
        }
        .background(AppStyle.canvas)
        .sheet(item: $pricingProvider) { provider in
            ProviderPricingEditor(provider: provider)
        }
        .onAppear {
            draftConfiguration = appState.configuration
            syncTeamSettings()
            selectLoadModelIfNeeded()
            Task { await appState.refreshMemoryAndProviders() }
        }
        .onChange(of: loadableModels.map(\.name)) { selectLoadModelIfNeeded() }
        .onChange(of: appState.teamStatus?.settings) {
            syncTeamSettings()
        }
        .onChange(of: appState.configuration) {
            draftConfiguration = appState.configuration
        }
        .task {
            while !Task.isCancelled {
                await appState.refreshMetrics()
                if mode == .memory { await appState.refreshProviders() }
                try? await Task.sleep(for: .seconds(2))
            }
        }
    }

    private var statusLabel: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(appState.serverIsRunning ? AppStyle.green : AppStyle.red)
                .frame(width: 8, height: 8)
            Text(appState.serverIsRunning ? "Running" : "Stopped")
                .font(.caption.weight(.medium))
        }
    }

    private var overview: some View {
        VStack(alignment: .leading, spacing: 24) {
            metricsGrid
            modelLoader

            HStack {
                Text("Resident models")
                    .font(.headline)
                Spacer()
                Button {
                    Task { await appState.unloadAllModels() }
                } label: {
                    Label("Unload all", systemImage: "eject")
                }
                .disabled(appState.loadedModels.isEmpty)
            }

            if appState.loadedModels.isEmpty {
                ContentUnavailableView(
                    "No resident models",
                    systemImage: "memorychip",
                    description: Text("A model appears here after its first request or warm-up.")
                )
                .frame(maxWidth: .infinity, minHeight: 180)
            } else {
                ForEach(appState.loadedModels) { model in
                    residentModel(model)
                }
            }

            serverConfiguration

            DisclosureGroup("Recent daemon logs") {
                ScrollView(.horizontal) {
                    Text(appState.daemon.recentLogs.suffix(100).joined(separator: "\n"))
                        .font(.system(.caption, design: .monospaced))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(10)
                }
                .frame(minHeight: 120, maxHeight: 260)
                .background(Color(nsColor: .textBackgroundColor))
                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            }
        }
    }

    private var metricsGrid: some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 180), spacing: 16)], spacing: 16) {
                MetricTile(
                    title: "Active",
                    value: "\(appState.metrics?.scheduler.activeRequests ?? 0)",
                    systemImage: "waveform.path"
                )
                MetricTile(
                    title: "Queued",
                    value: "\(appState.metrics?.scheduler.queuedRequests ?? 0)",
                    systemImage: "list.number"
                )
                MetricTile(
                    title: "Throughput",
                    value: "\((appState.metrics?.operations.generationTokensPerSecond ?? 0).formatted(.number.precision(.fractionLength(1)))) tok/s",
                    systemImage: "gauge.medium"
                )
                MetricTile(
                    title: "P50 latency",
                    value: formatLatency(appState.metrics?.operations.latencySeconds.p50 ?? 0),
                    systemImage: "timer"
                )
                MetricTile(
                    title: "P95 latency",
                    value: formatLatency(appState.metrics?.operations.latencySeconds.p95 ?? 0),
                    systemImage: "hourglass"
                )
                MetricTile(
                    title: "Peak memory",
                    value: formatBytes(appState.metrics?.process.peakResidentMemoryBytes ?? 0),
                    systemImage: "memorychip"
                )
        }
    }

    private func residentModel(_ model: ModelInstance) -> some View {
        HStack(spacing: 12) {
            AppIconTile(
                symbol: model.capabilities.contains("vision") ? "eye" : "text.bubble",
                color: model.capabilities.contains("vision") ? .teal : AppStyle.accent
            )
            VStack(alignment: .leading, spacing: 3) {
                Text(model.model)
                    .font(.system(size: 13, weight: .medium))
                    .lineLimit(1)
                    .truncationMode(.middle)
                Text("\(model.backend.uppercased()) · \(model.scheduler.replicas) replica(s) · \(model.requests) requests")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            if model.scheduler.activeRequests > 0 || model.scheduler.queuedRequests > 0 {
                Text("\(model.scheduler.activeRequests) active · \(model.scheduler.queuedRequests) queued")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Button {
                Task { await appState.stop(model: model.model) }
            } label: {
                Image(systemName: "eject")
            }
            .buttonStyle(AppIconButtonStyle())
            .help("Unload model")
        }
        .padding(14)
        .background(AppStyle.surface, in: RoundedRectangle(cornerRadius: AppStyle.cardRadius, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: AppStyle.cardRadius, style: .continuous).stroke(AppStyle.line, lineWidth: 1))
    }

    private var serverConfiguration: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Serving configuration")
                .font(.headline)
            Toggle("Allow authenticated LAN access", isOn: $draftConfiguration.lanEnabled)
            Label(
                draftConfiguration.lanEnabled
                    ? "Remote clients will use \(draftConfiguration.advertisedEndpoint.absoluteString) with a bearer token."
                    : "Local only. Other computers cannot reach the loopback endpoint.",
                systemImage: draftConfiguration.lanEnabled ? "network" : "lock.fill"
            )
            .font(.caption)
            .foregroundStyle(.secondary)
            Toggle("Pool saved devices", isOn: $draftConfiguration.poolEnabled)
                .accessibilityIdentifier("pool-saved-devices")
            Label(
                draftConfiguration.poolEnabled
                    ? "Any app using this endpoint is spread across this Mac and the devices in Connections."
                    : "Apps using this endpoint always run on this Mac.",
                systemImage: draftConfiguration.poolEnabled ? "square.stack.3d.up" : "desktopcomputer"
            )
            .font(.caption)
            .foregroundStyle(.secondary)
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 10) {
                GridRow {
                    Text("Port")
                    TextField("Port", value: $draftConfiguration.port, format: .number)
                        .frame(width: 110)
                    Text("Text replicas")
                    Stepper(
                        value: $draftConfiguration.replicas,
                        in: 1...8
                    ) {
                        Text("\(draftConfiguration.replicas)")
                            .monospacedDigit()
                    }
                }
                GridRow {
                    Text("Queue limit")
                    TextField("Queue", value: $draftConfiguration.maxQueue, format: .number)
                        .frame(width: 110)
                    Text("Queue timeout")
                    TextField(
                        "Seconds",
                        value: $draftConfiguration.queueTimeout,
                        format: .number
                    )
                    .frame(width: 110)
                }
            }
            HStack {
                Button("Apply and restart") {
                    Task { await appState.applyConfiguration(draftConfiguration) }
                }
                .buttonStyle(.appPrimary)
                .disabled(draftConfiguration == appState.configuration)
                Text("LAN mode binds all interfaces and requires the Keychain token.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.top, 6)
    }

    private var developer: some View {
        VStack(alignment: .leading, spacing: 18) {
            metricsGrid

            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text(appState.configuration.lanEnabled ? "LAN endpoint" : "Local endpoint")
                        .font(.headline)
                    Spacer()
                    Button(appState.configuration.lanEnabled ? "Disable LAN access" : "Enable authenticated LAN access") {
                        var configuration = appState.configuration
                        configuration.lanEnabled.toggle()
                        Task { await appState.applyConfiguration(configuration) }
                    }
                }
                CopyField(value: appState.configuration.advertisedEndpoint.absoluteString)
                Label(
                    appState.configuration.lanEnabled
                        ? "Other devices on this network can connect at this address with the API token."
                        : "127.0.0.1 is reachable only from this Mac.",
                    systemImage: appState.configuration.lanEnabled ? "checkmark.circle.fill" : "info.circle"
                )
                .font(.caption)
                .foregroundStyle(appState.configuration.lanEnabled ? AppStyle.green : Color.secondary)
            }
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("developer-endpoint-section")

            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text("API token")
                        .font(.headline)
                    Spacer()
                    Button {
                        revealToken.toggle()
                    } label: {
                        Image(systemName: revealToken ? "eye.slash" : "eye")
                    }
                    .help(revealToken ? "Hide token" : "Reveal token")
                    Button {
                        Task { await appState.rotateToken() }
                    } label: {
                        Image(systemName: "arrow.triangle.2.circlepath")
                    }
                    .help("Rotate token")
                }
                CopyField(
                    value: revealToken
                        ? (appState.apiToken ?? "Not generated")
                        : String(repeating: "•", count: 24),
                    copyValue: appState.apiToken
                )
                Text(appState.configuration.lanEnabled ? "Required for this server." : "Used after LAN access is enabled.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            VStack(alignment: .leading, spacing: 8) {
                Text("Loaded models")
                    .font(.headline)
                if appState.loadedModels.isEmpty {
                    Text("No resident models")
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(appState.loadedModels) { model in
                        residentModel(model)
                    }
                }
            }

            modelLoader

            HStack(spacing: 8) {
                ProtocolBadge(title: "OpenAI Responses", systemImage: "sparkles")
                ProtocolBadge(title: "Anthropic Messages", systemImage: "hammer.fill")
                ProtocolBadge(title: "Ollama API", systemImage: "terminal.fill")
            }

            SnippetView(title: "OpenAI Responses", code: openAISnippet)
            SnippetView(title: "Codex custom provider", code: codexSnippet)
            SnippetView(title: "Claude Code gateway", code: claudeCodeSnippet)
            SnippetView(title: "Ollama-compatible curl", code: ollamaSnippet)
        }
    }

    private var team: some View {
        VStack(alignment: .leading, spacing: 20) {
            HStack(spacing: 12) {
                MetricTile(
                    title: "Active keys",
                    value: "\(appState.teamStatus?.keys ?? 0)",
                    systemImage: "key.fill"
                )
                MetricTile(
                    title: "Online clients",
                    value: "\(appState.teamStatus?.onlineClients ?? 0)",
                    systemImage: "laptopcomputer.and.iphone"
                )
                MetricTile(
                    title: "Model requests",
                    value: "\(appState.teamStatus?.pendingModelRequests ?? 0)",
                    systemImage: "arrow.down.circle"
                )
            }

            VStack(alignment: .leading, spacing: 10) {
                Text("Create employee key")
                    .font(.headline)
                TextField("Name", text: $newKeyName)
                TextField("Allowed models, comma-separated (blank allows all)", text: $allowedModels)
                Toggle("Allow shared connectors", isOn: $keyAllowsConnectors)
                    .help("Lets this key run tools from connectors enabled on this Mac")
                    .accessibilityIdentifier("team-key-connectors")
                HStack(spacing: 18) {
                    Stepper("Concurrent \(keyConcurrency)", value: $keyConcurrency, in: 1...16)
                    Stepper("Requests/min \(keyRateLimit)", value: $keyRateLimit, in: 1...600, step: 10)
                    Spacer()
                    Button {
                        Task {
                            await appState.createTeamKey(
                                name: newKeyName,
                                allowedModels: allowedModels
                                    .split(separator: ",")
                                    .map { $0.trimmingCharacters(in: .whitespaces) }
                                    .filter { !$0.isEmpty },
                                maxConcurrent: keyConcurrency,
                                requestsPerMinute: keyRateLimit,
                                allowsConnectors: keyAllowsConnectors
                            )
                            newKeyName = ""
                            keyAllowsConnectors = false
                        }
                    } label: {
                        Label("Create key", systemImage: "key.fill")
                    }
                    .buttonStyle(.appPrimary)
                    .disabled(newKeyName.trimmingCharacters(in: .whitespaces).isEmpty)
                }
            }
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("team-key-section")

            if let token = appState.lastCreatedTeamToken {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("New key")
                            .font(.headline)
                        Spacer()
                        Button {
                            appState.clearCreatedTeamToken()
                        } label: {
                            Image(systemName: "xmark")
                        }
                        .help("Dismiss key")
                    }
                    CopyField(value: token)
                    Text("Shown once. Store it in the employee's client configuration.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .padding(12)
                .background(AppStyle.green.opacity(0.1))
                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            }

            VStack(alignment: .leading, spacing: 10) {
                Text("Employee access")
                    .font(.headline)
                if appState.teamKeys.isEmpty {
                    ContentUnavailableView("No employee keys", systemImage: "person.badge.key")
                        .frame(maxWidth: .infinity, minHeight: 120)
                } else {
                    ForEach(appState.teamKeys) { key in
                        HStack(spacing: 12) {
                            Image(systemName: key.enabled == false ? "key.slash" : "key.fill")
                                .foregroundStyle(key.enabled == false ? .secondary : AppStyle.green)
                                .frame(width: 24)
                            VStack(alignment: .leading, spacing: 3) {
                                Text(key.name)
                                    .font(.body.weight(.medium))
                                Text("\(key.maxConcurrent) concurrent · \(key.requestsPerMinute)/min · \(key.allowedModels.isEmpty ? "all models" : "\(key.allowedModels.count) models")")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                            Spacer()
                            Button(role: .destructive) {
                                Task { await appState.revokeTeamKey(id: key.id) }
                            } label: {
                                Image(systemName: "trash")
                            }
                            .help("Revoke key")
                            .disabled(key.enabled == false)
                        }
                        .padding(.vertical, 6)
                        Divider()
                    }
                }
            }

            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text("Connected devices")
                        .font(.headline)
                    Spacer()
                    Button {
                        Task { await appState.refreshTeam() }
                    } label: {
                        Image(systemName: "arrow.clockwise")
                    }
                    .help("Refresh team activity")
                }
                if appState.teamClients.isEmpty {
                    ContentUnavailableView(
                        "No enrolled devices",
                        systemImage: "laptopcomputer.slash"
                    )
                    .frame(maxWidth: .infinity, minHeight: 120)
                } else {
                    ForEach(appState.teamClients) { client in
                        HStack(spacing: 12) {
                            Circle()
                                .fill(client.online ? AppStyle.green : Color.secondary)
                                .frame(width: 8, height: 8)
                            Image(systemName: "laptopcomputer")
                                .frame(width: 24)
                            VStack(alignment: .leading, spacing: 3) {
                                HStack(spacing: 7) {
                                    Text(client.deviceName)
                                        .font(.body.weight(.medium))
                                    Text(client.principal.name)
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                                Text(clientDetail(client))
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                            }
                            Spacer()
                            VStack(alignment: .trailing, spacing: 3) {
                                Text("\(client.requestCount) requests")
                                    .font(.caption.monospacedDigit())
                                Text(client.online ? "Online" : "Offline")
                                    .font(.caption2)
                                    .foregroundStyle(client.online ? AppStyle.green : Color.secondary)
                            }
                        }
                        .padding(.vertical, 6)
                        Divider()
                    }
                }
            }

            if !pendingModelRequests.isEmpty {
                VStack(alignment: .leading, spacing: 10) {
                    Text("Pending model requests")
                        .font(.headline)
                    ForEach(pendingModelRequests) { request in
                        HStack(spacing: 12) {
                            Image(systemName: "shippingbox.and.arrow.backward")
                                .foregroundStyle(AppStyle.green)
                                .frame(width: 24)
                            VStack(alignment: .leading, spacing: 3) {
                                Text(request.model)
                                    .font(.body.weight(.medium))
                                    .textSelection(.enabled)
                                Text(modelRequestDetail(request))
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                            Spacer()
                            Button("Decline", role: .destructive) {
                                Task {
                                    await appState.resolveModelRequest(
                                        request,
                                        status: "declined"
                                    )
                                }
                            }
                            Button {
                                Task {
                                    await appState.pull(model: request.model)
                                    if appState.catalog.contains(where: {
                                        ($0.name == request.model || $0.repository == request.model)
                                            && $0.cached
                                    }) {
                                        await appState.resolveModelRequest(
                                            request,
                                            status: "downloaded"
                                        )
                                    }
                                }
                            } label: {
                                Label("Download", systemImage: "arrow.down.circle")
                            }
                            .buttonStyle(.appPrimary)
                            .tint(AppStyle.green)
                        }
                        .padding(.vertical, 6)
                        Divider()
                    }
                }
            }

            VStack(alignment: .leading, spacing: 10) {
                Text("Coding fleet readiness")
                    .font(.headline)
                HStack(spacing: 16) {
                    ReadinessItem(
                        title: "LAN endpoint",
                        ready: appState.configuration.lanEnabled
                    )
                    ReadinessItem(
                        title: "Native model",
                        ready: !appState.loadedModels.filter { $0.backend != "ollama-mlx" }.isEmpty
                    )
                    ReadinessItem(
                        title: "Employee keys",
                        ready: !appState.teamKeys.isEmpty
                    )
                    Spacer()
                }
            }

            SnippetView(title: "Team environment", code: teamEnvironmentSnippet)
            SnippetView(title: "Codex config.toml", code: codexSnippet)
            SnippetView(title: "Claude Code", code: claudeCodeSnippet)
        }
    }

    private var memoryAndFallback: some View {
        VStack(alignment: .leading, spacing: 22) {
            HStack {
                Text("Reuse & savings")
                    .font(.headline)
                Spacer()
                Button {
                    Task { await appState.refreshMemoryAndProviders() }
                } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .help("Refresh memory and providers")
            }

            Grid(horizontalSpacing: 12, verticalSpacing: 12) {
                GridRow {
                    MetricTile(
                        title: "Memories",
                        value: "\(appState.memories.count)",
                        systemImage: "brain.head.profile"
                    )
                    MetricTile(
                        title: "Exact hits",
                        value: metricValue("exact_cache_hits"),
                        systemImage: "bolt.fill"
                    )
                    MetricTile(
                        title: "Prompt tokens avoided",
                        value: metricValue("avoided_prompt_tokens"),
                        systemImage: "text.badge.checkmark"
                    )
                    MetricTile(
                        title: "Estimated cost avoided",
                        value: avoidedCost,
                        systemImage: "dollarsign.circle"
                    )
                }
            }

            Divider()

            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text("Team memory ledger")
                        .font(.headline)
                    Spacer()
                    TextField("Search memories", text: $memorySearch)
                        .textFieldStyle(AppTextFieldStyle())
                        .frame(width: 280)
                }
                if filteredMemories.isEmpty {
                    ContentUnavailableView(
                        "No matching memory",
                        systemImage: "tray",
                        description: Text("Workspace chats create private memories; administrators can publish validated team entries through the API.")
                    )
                    .frame(maxWidth: .infinity, minHeight: 150)
                } else {
                    ForEach(filteredMemories.prefix(100)) { memory in
                        HStack(alignment: .top, spacing: 12) {
                            Image(systemName: memory.scope == "team" ? "person.3.fill" : "lock.fill")
                                .foregroundStyle(memory.scope == "team" ? AppStyle.green : .secondary)
                                .frame(width: 24)
                            VStack(alignment: .leading, spacing: 4) {
                                HStack {
                                    Text(memory.title)
                                        .font(.body.weight(.medium))
                                    Text(memory.kind.uppercased())
                                        .font(.caption2.weight(.semibold))
                                        .foregroundStyle(.secondary)
                                }
                                Text(memory.content)
                                    .font(.callout)
                                    .foregroundStyle(.secondary)
                                    .lineLimit(3)
                                Text("\(memory.scope) · confidence \(memory.confidence.formatted(.number.precision(.fractionLength(2))))")
                                    .font(.caption)
                                    .foregroundStyle(.tertiary)
                            }
                            Spacer()
                            Button(role: .destructive) {
                                Task { await appState.deleteMemory(id: memory.id) }
                            } label: {
                                Image(systemName: "trash")
                            }
                            .help("Delete memory")
                        }
                        Divider()
                    }
                }
            }

            Divider()

            VStack(alignment: .leading, spacing: 12) {
                Text("External fallback")
                    .font(.headline)
                Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 10) {
                    GridRow {
                        Text("Name")
                        TextField("Production inference", text: $providerName)
                    }
                    GridRow {
                        Text("Base URL")
                        TextField("https://api.example.com", text: $providerURL)
                    }
                    GridRow {
                        Text("Models")
                        TextField("model-a, model-b or *", text: $providerModels)
                    }
                    GridRow {
                        Text("API key")
                        SecureField("Stored in Keychain", text: $providerAPIKey)
                    }
                    GridRow {
                        Text("Monthly budget")
                        TextField("Optional USD", text: $providerBudget)
                    }
                }
                HStack {
                    Text("Remote endpoints must use HTTPS. Keys are stored in macOS Keychain and are not written to the team database or logs.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button {
                        let models = providerModels
                            .split(separator: ",")
                            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                            .filter { !$0.isEmpty }
                        Task {
                            await appState.configureProvider(
                                id: nil,
                                name: providerName,
                                baseURL: providerURL,
                                models: models,
                                apiKey: providerAPIKey,
                                monthlyBudgetUSD: Double(providerBudget)
                            )
                            providerAPIKey = ""
                        }
                    } label: {
                        Label("Add provider", systemImage: "plus")
                    }
                    .buttonStyle(.appPrimary)
                    .disabled(
                        providerName.trimmingCharacters(in: .whitespaces).isEmpty
                            || providerURL.trimmingCharacters(in: .whitespaces).isEmpty
                            || providerModels.trimmingCharacters(in: .whitespaces).isEmpty
                    )
                }

                ForEach(appState.providers) { provider in
                    HStack(spacing: 12) {
                        Image(systemName: provider.hasSecret ? "checkmark.shield.fill" : "exclamationmark.triangle.fill")
                            .foregroundStyle(provider.hasSecret ? AppStyle.green : AppStyle.amber)
                            .frame(width: 24)
                        VStack(alignment: .leading, spacing: 3) {
                            Text(provider.name)
                                .font(.body.weight(.medium))
                            Text("\(provider.baseURL) · \(provider.models.joined(separator: ", "))")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .lineLimit(2)
                            Text(provider.costEstimateLabel)
                                .font(.caption)
                                .foregroundStyle(provider.estimatedCostAtCurrentRatesUSD == nil ? AppStyle.amber : .secondary)
                            if let requests = provider.requestsThisMonth,
                               let input = provider.promptTokensThisMonth,
                               let output = provider.completionTokensThisMonth {
                                Text("\(requests) requests · \(input) input tokens · \(output) output tokens this month")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            } else {
                                Text("Usage unavailable").font(.caption).foregroundStyle(.secondary)
                            }
                            if let missing = provider.missingUsageRequests, missing > 0 {
                                Text("\(missing) requests have incomplete usage")
                                    .font(.caption)
                                    .foregroundStyle(AppStyle.amber)
                            }
                            ForEach(provider.modelUsage ?? [], id: \.model) { usage in
                                Text("\(usage.model): \(usage.promptTokens) in / \(usage.completionTokens) out · \(usage.pricingConfigured ? "Pricing set" : "Pricing not set")")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }
                        }
                        Spacer()
                        Button { pricingProvider = provider } label: {
                            Image(systemName: "dollarsign.circle")
                        }
                        .help("Edit per-model token prices")
                        .accessibilityIdentifier("provider-pricing-\(provider.id)")
                        Button(role: .destructive) {
                            Task { await appState.deleteProvider(id: provider.id) }
                        } label: {
                            Image(systemName: "trash")
                        }
                        .help("Delete provider")
                    }
                    Divider()
                }
            }
        }
    }

    private var logsAndEvaluations: some View {
        VStack(alignment: .leading, spacing: 20) {
            VStack(alignment: .leading, spacing: 12) {
                Text("Trace policy")
                    .font(.headline)
                AppSegmentedPicker(
                    "Content",
                    selection: $traceMode,
                    options: [
                        .init(value: "off", title: "Off"),
                        .init(value: "metadata", title: "Metadata"),
                        .init(value: "redacted", title: "Redacted"),
                        .init(value: "full", title: "Full"),
                    ]
                )
                .frame(maxWidth: 420)
                Toggle("Keep until storage limit", isOn: $keepTracesForever)
                HStack(spacing: 18) {
                    Stepper("Retention \(retentionDays) days", value: $retentionDays, in: 1...365)
                        .disabled(keepTracesForever)
                    Stepper("Storage \(traceStorageMB) MB", value: $traceStorageMB, in: 32...4096, step: 32)
                    Spacer()
                    Button("Save policy") {
                        Task {
                            await appState.updateTeamSettings(
                                traceMode: traceMode,
                                retentionDays: keepTracesForever ? nil : retentionDays,
                                maxStorageBytes: Int64(traceStorageMB) * 1024 * 1024
                            )
                        }
                    }
                    .buttonStyle(.appPrimary)
                }
            }

            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text("Request traces")
                        .font(.headline)
                    Spacer()
                    Button {
                        Task { await appState.refreshTeam() }
                    } label: {
                        Image(systemName: "arrow.clockwise")
                    }
                    .help("Refresh traces")
                }
                if appState.traces.isEmpty {
                    ContentUnavailableView("No retained traces", systemImage: "waveform.path.ecg")
                        .frame(maxWidth: .infinity, minHeight: 120)
                } else {
                    ForEach(appState.traces.prefix(50)) { trace in
                        Toggle(isOn: traceSelection(trace.id)) {
                            HStack {
                                VStack(alignment: .leading, spacing: 3) {
                                    Text(trace.model)
                                        .font(.body.weight(.medium))
                                        .lineLimit(1)
                                    Text("\(trace.principal.name) · \(trace.endpoint) · \(trace.completionTokens) tokens")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                                Spacer()
                                Text(formatLatency(trace.durationSeconds))
                                    .font(.caption.monospacedDigit())
                                Image(systemName: trace.status == "completed" ? "checkmark.circle.fill" : "exclamationmark.circle.fill")
                                    .foregroundStyle(trace.status == "completed" ? AppStyle.green : AppStyle.red)
                            }
                        }
                        .toggleStyle(AppCheckboxToggleStyle())
                        Divider()
                    }
                }
            }

            HStack {
                TextField("Optional local judge model", text: $judgeModel)
                Button("Evaluate selected") {
                    Task {
                        await appState.evaluateTraces(
                            ids: Array(selectedTraceIDs),
                            model: judgeModel.trimmingCharacters(in: .whitespaces).isEmpty
                                ? nil
                                : judgeModel
                        )
                        selectedTraceIDs.removeAll()
                    }
                }
                .buttonStyle(.appPrimary)
                .disabled(selectedTraceIDs.isEmpty)
            }

            if let latest = appState.evaluations.first {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Latest evaluation")
                        .font(.headline)
                    HStack(spacing: 20) {
                        LabeledContent("Evaluator", value: latest.evaluator)
                        LabeledContent("Completion", value: latest.summary.completionRate.formatted(.percent.precision(.fractionLength(0))))
                        LabeledContent("P50", value: formatLatency(latest.summary.latencySeconds.p50))
                        LabeledContent("Throughput", value: "\(latest.summary.generationTokensPerSecond.formatted(.number.precision(.fractionLength(1)))) tok/s")
                    }
                }
            }
        }
    }

    private var teamEnvironmentSnippet: String {
        return """
        export OPENAI_BASE_URL="\(teamEndpoint)/v1"
        export OPENAI_API_KEY="YOUR_MACHBOOST_KEY"
        export OLLAMA_HOST="\(teamEndpoint)"
        export ANTHROPIC_BASE_URL="\(teamEndpoint)"
        export ANTHROPIC_AUTH_TOKEN="YOUR_MACHBOOST_KEY"
        export ANTHROPIC_MODEL="\(preferredServerModel)"
        """
    }

    private var teamEndpoint: String {
        appState.configuration.lanEnabled
            ? appState.configuration.advertisedEndpoint.absoluteString
            : "http://YOUR_MACHBOOST_MAC_IP:\(appState.configuration.port)"
    }

    private var filteredMemories: [MemorySummary] {
        let query = memorySearch.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return appState.memories }
        return appState.memories.filter {
            $0.title.localizedCaseInsensitiveContains(query)
                || $0.content.localizedCaseInsensitiveContains(query)
                || $0.kind.localizedCaseInsensitiveContains(query)
        }
    }

    private func metricValue(_ key: String) -> String {
        (appState.cacheMetrics?.totals[key] ?? 0).formatted()
    }

    private var avoidedCost: String {
        let microdollars = appState.cacheMetrics?.totals["avoided_cost_microusd"] ?? 0
        return "$\((Double(microdollars) / 1_000_000).formatted(.number.precision(.fractionLength(2))))"
    }

    private var loadableModels: [CatalogModel] {
        appState.catalog
            .filter {
                $0.cached
                    && $0.support == "ready"
                    && ($0.backend.hasPrefix("mlx") || $0.backend == "dflash")
            }
            .sorted { $0.displayName.localizedCaseInsensitiveCompare($1.displayName) == .orderedAscending }
    }

    private var selectedLoadModel: CatalogModel? {
        loadableModels.first { $0.name == loadModel }
    }

    private var selectedModelIsLoaded: Bool {
        guard let selectedLoadModel else { return false }
        return appState.loadedModels.contains {
            $0.model == selectedLoadModel.name || $0.model == selectedLoadModel.repository
        }
    }

    private var modelLoader: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Load a resident model")
                .font(.headline)
            if loadableModels.isEmpty {
                Label("Download a compatible model before loading it.", systemImage: "arrow.down.circle")
                    .foregroundStyle(.secondary)
            } else {
                HStack(spacing: 12) {
                    Menu {
                        ForEach(loadableModels) { model in
                            Button {
                                loadModel = model.name
                            } label: {
                                Label(
                                    model.displayName,
                                    systemImage: model.capabilities.contains("vision")
                                        ? "eye.fill"
                                        : "text.bubble.fill"
                                )
                            }
                        }
                    } label: {
                        HStack(spacing: 10) {
                            Image(
                                systemName: selectedLoadModel?.capabilities.contains("vision") == true
                                    ? "eye.fill"
                                    : "memorychip.fill"
                            )
                            .foregroundStyle(AppStyle.accent)
                            .frame(width: 28, height: 28)
                            .background(AppStyle.accent.opacity(0.12), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                            VStack(alignment: .leading, spacing: 2) {
                                Text(selectedLoadModel?.displayName ?? "Select model")
                                    .font(.body.weight(.medium))
                                    .lineLimit(1)
                                if let model = selectedLoadModel {
                                    Text(modelLoaderSubtitle(model))
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                        .lineLimit(1)
                                }
                            }
                            Spacer(minLength: 8)
                            Image(systemName: "chevron.up.chevron.down")
                                .font(.caption.weight(.semibold))
                                .foregroundStyle(.secondary)
                        }
                        .padding(.horizontal, 10)
                        .frame(width: 340, height: 52)
                        .background(AppStyle.surface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                        .overlay {
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .strokeBorder(AppStyle.line, lineWidth: 1)
                        }
                        .contentShape(Rectangle())
                    }
                    .menuStyle(.button)
                    .buttonStyle(.plain)
                    .menuIndicator(.hidden)
                    .accessibilityIdentifier("resident-model-picker")

                    AppSegmentedPicker(
                        "Keep loaded",
                        selection: $loadKeepAlive,
                        options: [
                            .init(value: "15m", title: "15 min"),
                            .init(value: "1h", title: "1 hour"),
                            .init(value: "forever", title: "Forever"),
                        ]
                    )
                    .frame(width: 250)
                    .help("Keep loaded")

                    Toggle("Compile warm-up", isOn: $compileWarmup)
                        .toggleStyle(AppCheckboxToggleStyle())

                    Spacer()

                    Button {
                        Task {
                            await appState.load(
                                model: loadModel,
                                keepAlive: loadKeepAlive,
                                warmup: compileWarmup
                            )
                        }
                    } label: {
                        if appState.loadingModels.contains(loadModel) {
                            ProgressView()
                                .controlSize(.small)
                        } else {
                            Label(
                                selectedModelIsLoaded ? "Warm again" : "Load",
                                systemImage: selectedModelIsLoaded ? "arrow.clockwise" : "play.fill"
                            )
                        }
                    }
                    .buttonStyle(.appPrimary)
                    .accessibilityIdentifier("load-resident-model")
                    .disabled(loadModel.isEmpty || appState.loadingModels.contains(loadModel))
                }
                Text("Loading keeps the model in unified memory before the first client request. Warm-up compiles its initial generation path.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                if let result = appState.lastModelLoad, result.model == loadModel {
                    Label(
                        "Resident model ready",
                        systemImage: "checkmark.circle.fill"
                    )
                    .font(.caption.weight(.medium))
                    .foregroundStyle(AppStyle.green)
                }
            }
        }
    }

    private func selectLoadModelIfNeeded() {
        if !loadableModels.contains(where: { $0.name == loadModel }) {
            loadModel = loadableModels.first?.name ?? ""
        }
    }

    private func modelLoaderSubtitle(_ model: CatalogModel) -> String {
        let size = model.diskSizeGB ?? model.downloadSizeGB
        let sizeText = size.map { "\($0.formatted(.number.precision(.fractionLength(1)))) GB" }
        return ([model.backend.uppercased(), sizeText].compactMap { $0 }).joined(separator: " · ")
    }

    private func traceSelection(_ id: String) -> Binding<Bool> {
        Binding(
            get: { selectedTraceIDs.contains(id) },
            set: { selected in
                if selected {
                    selectedTraceIDs.insert(id)
                } else {
                    selectedTraceIDs.remove(id)
                }
            }
        )
    }

    private var pendingModelRequests: [TeamModelRequest] {
        appState.teamModelRequests.filter { $0.status == "pending" }
    }

    private func clientDetail(_ client: TeamClient) -> String {
        var parts = ["MachBoost \(client.appVersion)"]
        if let workspace = client.workspaceName, !workspace.isEmpty {
            parts.append(workspace)
        }
        if let model = client.model, !model.isEmpty {
            parts.append(model)
        }
        return parts.joined(separator: " · ")
    }

    private func modelRequestDetail(_ request: TeamModelRequest) -> String {
        var parts = [request.principal.name]
        if let note = request.note, !note.isEmpty { parts.append(note) }
        return parts.joined(separator: " · ")
    }

    private func syncTeamSettings() {
        guard let settings = appState.teamStatus?.settings else { return }
        traceMode = settings.traceMode
        keepTracesForever = settings.retentionDays == nil
        retentionDays = settings.retentionDays ?? 7
        traceStorageMB = max(32, Int(settings.maxStorageBytes / 1024 / 1024))
    }

    private var openAISnippet: String {
        let token = appState.configuration.lanEnabled ? (appState.apiToken ?? "YOUR_TOKEN") : "local"
        return """
        from openai import OpenAI

        client = OpenAI(
            base_url="\(appState.configuration.advertisedEndpoint.absoluteString)/v1",
            api_key="\(token)",
        )
        response = client.responses.create(
            model="\(preferredServerModel)",
            input="Inspect this repository and propose the smallest fix.",
        )
        print(response.output_text)
        """
    }

    private var codexSnippet: String {
        """
        model = "\(preferredServerModel)"
        model_provider = "machboost"

        [model_providers.machboost]
        name = "MachBoost"
        base_url = "\(teamEndpoint)/v1"
        env_key = "MACHBOOST_API_KEY"
        wire_api = "responses"

        # In the employee shell:
        # export MACHBOOST_API_KEY="YOUR_MACHBOOST_KEY"
        """
    }

    private var claudeCodeSnippet: String {
        """
        export ANTHROPIC_BASE_URL="\(teamEndpoint)"
        export ANTHROPIC_AUTH_TOKEN="YOUR_MACHBOOST_KEY"
        export ANTHROPIC_MODEL="\(preferredServerModel)"
        claude
        """
    }

    private var preferredServerModel: String {
        if let loaded = appState.loadedModels.first(where: { $0.backend != "ollama-mlx" }) {
            return loaded.model
        }
        if let selectedLoadModel {
            return selectedLoadModel.name
        }
        return "qwen2.5-coder:7b"
    }

    private var ollamaSnippet: String {
        let authorization = appState.configuration.lanEnabled
            ? "  -H 'Authorization: Bearer \(appState.apiToken ?? "YOUR_TOKEN")' \\" + "\n"
            : ""
        return """
        curl \(appState.configuration.advertisedEndpoint.absoluteString)/api/chat \\
        \(authorization)  -H 'Content-Type: application/json' \\
          -d '{"model":"\(preferredServerModel)","messages":[{"role":"user","content":"Hello"}]}'
        """
    }

    private func formatBytes(_ bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: bytes, countStyle: .memory)
    }

    private func formatLatency(_ seconds: Double) -> String {
        if seconds < 1 {
            return "\((seconds * 1_000).formatted(.number.precision(.fractionLength(0)))) ms"
        }
        return "\(seconds.formatted(.number.precision(.fractionLength(2)))) s"
    }
}

private struct ProviderPricingEditor: View {
    @Environment(AppState.self) private var appState
    @Environment(\.dismiss) private var dismiss
    let provider: ProviderSummary
    @State private var model = ""
    @State private var inputRate = ""
    @State private var outputRate = ""
    @State private var saving = false
    @State private var error: String?

    private var validRates: Bool {
        guard let input = Double(inputRate), let output = Double(outputRate) else { return false }
        return input.isFinite && output.isFinite && input >= 0 && output >= 0 && !model.isEmpty
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Model pricing").font(.title3.weight(.semibold))
            Text(provider.name).foregroundStyle(.secondary)
            Form {
                if provider.models.contains("*") {
                    TextField("Model ID", text: $model)
                } else {
                    Picker("Model", selection: $model) {
                        ForEach(provider.models.filter { $0 != "*" }, id: \.self) { Text($0).tag($0) }
                    }
                    .buttonStyle(.automatic)
                }
                TextField("Input USD / 1M tokens", text: $inputRate)
                TextField("Output USD / 1M tokens", text: $outputRate)
            }
            Text("Estimates use these prices and reported token usage, not your provider invoice. Discounts, cached-token pricing, and taxes may differ. Interrupted requests can have incomplete usage.")
                .font(.caption)
                .foregroundStyle(.secondary)
            if let error { Text(error).foregroundStyle(AppStyle.red).font(.caption) }
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Save") {
                    guard let input = Double(inputRate), let output = Double(outputRate) else { return }
                    saving = true
                    Task {
                        defer { saving = false }
                        do {
                            try await appState.setProviderPricing(id: provider.id, model: model, inputRate: input, outputRate: output)
                            dismiss()
                        } catch { self.error = error.localizedDescription }
                    }
                }
                .keyboardShortcut(.defaultAction)
                .disabled(!validRates || saving)
            }
        }
        .padding(24)
        .frame(width: 480)
        .onAppear {
            model = provider.models.first { $0 != "*" } ?? ""
            loadRates()
        }
        .onChange(of: model) { loadRates() }
    }

    private func loadRates() {
        let prices = provider.modelUsage?.first { $0.model == model }
        if let rate = prices?.inputCostPerMillion { inputRate = String(rate) } else { inputRate = "" }
        if let rate = prices?.outputCostPerMillion { outputRate = String(rate) } else { outputRate = "" }
    }
}

private struct MetricTile: View {
    let title: String
    let value: String
    let systemImage: String

    var body: some View {
        HStack(spacing: 12) {
            AppIconTile(symbol: systemImage, color: .teal, size: 34)
            VStack(alignment: .leading, spacing: 6) {
                Text(value)
                    .font(.system(size: 19, weight: .medium).monospacedDigit())
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
                Text(title)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
        }
        .padding(14)
        .frame(maxWidth: .infinity, minHeight: 84)
        .background(AppStyle.surface, in: RoundedRectangle(cornerRadius: AppStyle.cardRadius, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: AppStyle.cardRadius, style: .continuous).stroke(AppStyle.line, lineWidth: 1))
    }
}

private struct ProtocolBadge: View {
    let title: String
    let systemImage: String

    var body: some View {
        AppBadge(title, symbol: systemImage, color: AppStyle.accent)
    }
}

private struct ReadinessItem: View {
    let title: String
    let ready: Bool

    var body: some View {
        Label(title, systemImage: ready ? "checkmark.circle.fill" : "circle")
            .font(.callout.weight(.medium))
            .foregroundStyle(ready ? AppStyle.green : Color.secondary)
    }
}

private struct CopyField: View {
    let value: String
    var copyValue: String? = nil

    var body: some View {
        HStack {
            Text(value)
                .font(.system(.body, design: .monospaced))
                .lineLimit(1)
                .textSelection(.enabled)
            Spacer()
            Button {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(copyValue ?? value, forType: .string)
            } label: {
                Image(systemName: "doc.on.doc")
            }
            .help("Copy")
        }
        .padding(.horizontal, 10)
        .frame(height: 36)
        .background(Color(nsColor: .textBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .stroke(Color(nsColor: .separatorColor), lineWidth: 1)
        }
    }
}

private struct SnippetView: View {
    let title: String
    let code: String

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(title)
                    .font(.headline)
                Spacer()
                Button {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(code, forType: .string)
                } label: {
                    Image(systemName: "doc.on.doc")
                }
                .help("Copy snippet")
            }
            ScrollView(.horizontal) {
                Text(code)
                    .font(.system(.callout, design: .monospaced))
                    .textSelection(.enabled)
                    .padding(12)
            }
            .background(Color(nsColor: .textBackgroundColor))
            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .stroke(Color(nsColor: .separatorColor), lineWidth: 1)
            }
        }
    }
}
