import SwiftUI

struct ConnectionsView: View {
    @Environment(AppState.self) private var appState
    @State private var endpoint = ""
    @State private var apiKey = ""
    @State private var requestedModel = ""
    @State private var requestNote = ""
    @State private var isConnecting = false
    @State private var pendingNearbyHost: DiscoveredMachBoostHost?
    @State private var reconnectingHost: TeamHostProfile?
    @State private var showsAddressConnection = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 30) {
                header
                inferencePool
                connectedClients
                availableDevices
                if appState.inferenceMode == .team, !appState.teamCatalog.isEmpty {
                    remoteModels
                }
            }
            .padding(28)
            .frame(maxWidth: 1120, alignment: .leading)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .background(AppStyle.canvas)
        .navigationTitle("Connections")
        .sheet(isPresented: $showsAddressConnection) {
            VStack(alignment: .leading, spacing: 22) {
                HStack {
                    AppPageHeading("Connect a device")
                    Spacer()
                    Button { showsAddressConnection = false } label: {
                        Image(systemName: "xmark")
                    }
                    .buttonStyle(AppIconButtonStyle())
                    .help("Close connection")
                }
                advancedConnection
            }
            .padding(28)
            .frame(width: 460)
            .background(AppStyle.canvas)
        }
        .sheet(item: $pendingNearbyHost) { host in
            HostConnectionSheet(
                name: host.name,
                endpoint: host.endpoint,
                isConnecting: isConnecting,
                onCancel: {
                    pendingNearbyHost = nil
                    apiKey = ""
                },
                onConnect: { token in
                    connect(endpoint: host.endpoint.absoluteString, token: token) {
                        pendingNearbyHost = nil
                    }
                }
            )
        }
        .sheet(item: $reconnectingHost) { host in
            HostConnectionSheet(
                name: host.hostName,
                endpoint: host.endpoint,
                isConnecting: isConnecting,
                onCancel: {
                    reconnectingHost = nil
                    apiKey = ""
                },
                onConnect: { token in
                    connect(endpoint: host.endpoint.absoluteString, token: token) {
                        reconnectingHost = nil
                    }
                }
            )
        }
        .onAppear {
            if endpoint.isEmpty {
                endpoint = appState.teamHost?.endpoint.absoluteString ?? ""
            }
        }
        .task {
            await appState.refreshTeam()
        }
    }

    private var header: some View {
        ViewThatFits(in: .horizontal) {
            HStack(alignment: .top, spacing: 14) {
                connectionHeader
                Spacer(minLength: 16)
                connectionBadge
                connectDeviceButton
            }
            VStack(alignment: .leading, spacing: 12) {
                connectionHeader
                connectionBadge
                connectDeviceButton
            }
        }
    }

    private var connectionHeader: some View {
        AppPageHeading("Connections", subtitle: "Your inference network")
    }

    private var connectDeviceButton: some View {
        Button { showsAddressConnection = true } label: {
            Label("Connect device", systemImage: "plus")
        }
        .buttonStyle(.appPrimary)
        .tint(AppStyle.accent)
        .controlSize(.large)
    }

    private var inferencePool: some View {
        VStack(alignment: .leading, spacing: 12) {
            ViewThatFits(in: .horizontal) {
                HStack {
                    sectionTitle("Inference pool", systemImage: "point.3.filled.connected.trianglepath.dotted")
                    Spacer(minLength: 20)
                    localBackupToggle
                }
                VStack(alignment: .leading, spacing: 12) {
                    sectionTitle("Inference pool", systemImage: "point.3.filled.connected.trianglepath.dotted")
                    localBackupToggle
                }
            }

            if let delay = appState.lastRouteExpectedDelay {
                Label(
                    "Last request used \(appState.lastRoutedHostName ?? appState.inferenceLabel) · estimated \(delay.formatted(.number.precision(.fractionLength(2))))s",
                    systemImage: "arrow.triangle.branch"
                )
                .font(.caption.weight(.medium))
                .foregroundStyle(AppStyle.green)
            }

            LazyVGrid(
                columns: [GridItem(.adaptive(minimum: 280), spacing: 14)],
                alignment: .leading,
                spacing: 14
            ) {
                localHostNode
                ForEach(appState.teamHosts) { host in
                    remoteHostNode(host)
                }
            }
        }
    }

    private var localBackupToggle: some View {
        Toggle("Use this Mac as backup", isOn: includeLocalBinding)
            .font(.caption)
            .controlSize(.small)
            .help("Route work here when connected devices are busy")
    }

    @ViewBuilder
    private var connectedClients: some View {
        if appState.configuration.lanEnabled || !appState.teamClients.isEmpty {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    sectionTitle("Connected clients", systemImage: "person.2.wave.2")
                    Spacer()
                    Button {
                        Task { await appState.refreshTeam() }
                    } label: {
                        Image(systemName: "arrow.clockwise")
                    }
                    .buttonStyle(.borderless)
                    .help("Refresh connected clients")
                }
                Text("Devices using this Mac as an inference host appear here.")
                    .font(.callout)
                    .foregroundStyle(.secondary)

                if appState.teamClients.isEmpty {
                    ContentUnavailableView(
                        "No clients yet",
                        systemImage: "person.2.slash",
                        description: Text("Share this Mac's address and API key from Server settings.")
                    )
                    .frame(maxWidth: .infinity, minHeight: 130)
                } else {
                    LazyVGrid(
                        columns: [GridItem(.adaptive(minimum: 260, maximum: 360), spacing: 12)],
                        alignment: .leading,
                        spacing: 12
                    ) {
                        ForEach(sortedTeamClients) { client in
                            clientRow(client)
                        }
                    }
                }
            }
        }
    }

    private func clientRow(_ client: TeamClient) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 9) {
                Image(systemName: "laptopcomputer")
                    .foregroundStyle(client.online ? AppStyle.green : Color.secondary)
                    .frame(width: 28, height: 28)
                    .background(
                        client.online ? AppStyle.green.opacity(0.12) : Color.secondary.opacity(0.08)
                    )
                    .clipShape(RoundedRectangle(cornerRadius: 6))
                VStack(alignment: .leading, spacing: 2) {
                    Text(client.deviceName)
                        .font(.body.weight(.semibold))
                        .lineLimit(1)
                    HStack(spacing: 5) {
                        statusIndicator(active: client.online)
                        Text(client.online ? "Online" : "Last seen \(client.lastSeenAt)")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                }
                Spacer()
                Text("\(client.requestCount)")
                    .font(.title3.monospacedDigit().weight(.semibold))
                Text("requests")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            if let model = client.model, !model.isEmpty {
                Label(model, systemImage: "cube")
                    .font(.caption.monospaced())
                    .lineLimit(1)
            }
            if let workspace = client.workspaceName, !workspace.isEmpty {
                Label(workspace, systemImage: "folder")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
        }
        .padding(14)
        .frame(minHeight: 112, alignment: .topLeading)
        .background(AppStyle.surface)
        .clipShape(RoundedRectangle(cornerRadius: AppStyle.cardRadius, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: AppStyle.cardRadius, style: .continuous)
                .stroke(AppStyle.line, lineWidth: 1)
        }
    }

    private var sortedTeamClients: [TeamClient] {
        appState.teamClients.sorted {
            if $0.online != $1.online { return $0.online }
            if $0.requestCount != $1.requestCount { return $0.requestCount > $1.requestCount }
            return $0.deviceName.localizedCaseInsensitiveCompare($1.deviceName) == .orderedAscending
        }
    }

    private var localHostNode: some View {
        let selected = appState.inferenceMode == .local || appState.lastRouteWasLocal
        return hostNode(
            name: Host.current().localizedName ?? "This Mac",
            subtitle: "This Mac",
            online: true,
            selected: selected,
            active: appState.metrics?.scheduler.activeRequests ?? 0,
            queued: appState.metrics?.scheduler.queuedRequests ?? 0,
            models: appState.catalog.filter(\.cached).count,
            loaded: appState.loadedModels.count,
            latency: 0,
            useAction: appState.inferenceMode == .local ? nil : { appState.useLocalInference() },
            reconnectAction: nil,
            removeAction: nil
        )
    }

    private func remoteHostNode(_ host: TeamHostProfile) -> some View {
        let snapshot = appState.teamHostSnapshots[host.id]
        let selected = appState.inferenceMode == .team && appState.wasLastRouted(to: host)
        let useAction: (() -> Void)? = snapshot?.isOnline == true && appState.inferenceMode == .local
            ? { appState.selectTeamHost(host) }
            : nil
        let needsAuthentication = snapshot?.connectionIssue == .authentication
        return hostNode(
            name: host.hostName,
            subtitle: snapshot?.isOnline == true
                ? host.endpoint.host ?? "Remote Mac"
                : needsAuthentication ? "Sign in required" : "Unavailable",
            online: snapshot?.isOnline == true,
            selected: selected,
            active: snapshot?.activeRequests ?? 0,
            queued: snapshot?.queuedRequests ?? 0,
            models: snapshot?.catalog.filter(\.cached).count ?? 0,
            loaded: snapshot?.loadedModels.count ?? 0,
            latency: snapshot?.roundTripSeconds ?? 0,
            useAction: useAction,
            reconnectAction: needsAuthentication ? { reconnectingHost = host } : nil,
            removeAction: { appState.removeTeamHost(host) }
        )
    }

    private func hostNode(
        name: String,
        subtitle: String,
        online: Bool,
        selected: Bool,
        active: Int,
        queued: Int,
        models: Int,
        loaded: Int,
        latency: Double,
        useAction: (() -> Void)?,
        reconnectAction: (() -> Void)?,
        removeAction: (() -> Void)?
    ) -> some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack(spacing: 9) {
                AppIconTile(
                    symbol: subtitle == "This Mac" ? "laptopcomputer" : "desktopcomputer",
                    color: selected ? AppStyle.accent : .secondary,
                    size: 38
                )
                VStack(alignment: .leading, spacing: 2) {
                    Text(name)
                        .font(.system(size: 13, weight: .semibold))
                        .lineLimit(2)
                    HStack(spacing: 5) {
                        statusIndicator(active: online)
                        Text(subtitle)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                }
                Spacer(minLength: 4)
                if selected {
                    Image(systemName: "bolt.fill")
                        .foregroundStyle(AppStyle.accent)
                        .help("Handled the last request")
                }
            }

            HStack(spacing: 10) {
                compactMetric("Active", value: active)
                compactMetric("Queued", value: queued)
                compactMetric("Ready", value: models)
                compactMetric("Loaded", value: loaded)
                if latency > 0 {
                    compactLatency(latency)
                }
            }
            .padding(.vertical, 2)

            Divider()

            HStack {
                if let reconnectAction {
                    Button(action: reconnectAction) {
                        Label("Sign in", systemImage: "key")
                    }
                    .buttonStyle(.appPrimary)
                    .tint(AppStyle.green)
                    .controlSize(.small)
                } else if let useAction {
                    Button(
                        appState.inferenceMode == .local ? "Enable Pool" : "Use This Mac",
                        action: useAction
                    )
                        .buttonStyle(.appSecondary)
                        .controlSize(.small)
                } else {
                    Text(selected ? "Active route" : online ? "Ready for requests" : "Waiting for device")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                if let removeAction {
                    Button(role: .destructive, action: removeAction) {
                        Image(systemName: "trash")
                    }
                    .buttonStyle(AppIconButtonStyle())
                    .help("Forget device")
                }
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, minHeight: 180, alignment: .topLeading)
        .background(AppStyle.surface)
        .clipShape(RoundedRectangle(cornerRadius: AppStyle.cardRadius, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: AppStyle.cardRadius, style: .continuous)
                .stroke(selected ? AppStyle.accent.opacity(0.55) : AppStyle.line, lineWidth: 1)
        }
    }

    @ViewBuilder
    private var availableDevices: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                sectionTitle("Available devices", systemImage: "wifi")
                Spacer()
                ProgressView()
                    .controlSize(.small)
                    .help("Looking for MachBoost devices")
            }

            if nearbyHosts.isEmpty {
                HStack(spacing: 12) {
                    AppIconTile(symbol: "wifi", color: .secondary)
                    VStack(alignment: .leading, spacing: 4) {
                        Text("No new devices nearby")
                            .font(.callout.weight(.medium))
                        Text("You can also connect by address.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button { showsAddressConnection = true } label: {
                        Image(systemName: "plus")
                    }
                    .buttonStyle(AppIconButtonStyle())
                    .help("Connect by address")
                }
                .padding(.vertical, 14)
            } else {
                LazyVGrid(
                    columns: [GridItem(.adaptive(minimum: 250, maximum: 360), spacing: 12)],
                    alignment: .leading,
                    spacing: 12
                ) {
                    ForEach(nearbyHosts) { host in
                        VStack(alignment: .leading, spacing: 12) {
                            HStack(spacing: 10) {
                                Image(systemName: "desktopcomputer.and.arrow.down")
                                    .foregroundStyle(AppStyle.green)
                                    .frame(width: 28, height: 28)
                                    .background(AppStyle.green.opacity(0.1))
                                    .clipShape(RoundedRectangle(cornerRadius: 6))
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(host.name)
                                        .font(.body.weight(.semibold))
                                        .lineLimit(1)
                                    Text(host.version.map { "MachBoost \($0)" } ?? "MachBoost host")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                            }
                            Text(host.endpoint.absoluteString)
                                .font(.caption.monospaced())
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                                .textSelection(.enabled)
                            Button {
                                pendingNearbyHost = host
                            } label: {
                                Label("Connect", systemImage: "link.badge.plus")
                                    .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(.appPrimary)
                            .tint(AppStyle.green)
                        }
                        .padding(14)
                        .background(AppStyle.surface)
                        .clipShape(RoundedRectangle(cornerRadius: AppStyle.cardRadius, style: .continuous))
                        .overlay {
                            RoundedRectangle(cornerRadius: AppStyle.cardRadius, style: .continuous)
                                .stroke(AppStyle.line, lineWidth: 1)
                        }
                    }
                }
            }
        }
    }

    private var advancedConnection: some View {
        Group {
            VStack(alignment: .leading, spacing: 14) {
                Text("Host address")
                    .font(.caption.weight(.medium))
                TextField("192.168.1.20:11435", text: $endpoint)
                    .textFieldStyle(AppTextFieldStyle())
                    .controlSize(.large)
                Text("API key")
                    .font(.caption.weight(.medium))
                SecureField("API key from the host", text: $apiKey)
                    .textFieldStyle(AppTextFieldStyle())
                    .controlSize(.large)
                HStack {
                    Button {
                        connect(endpoint: endpoint, token: apiKey) {
                            showsAddressConnection = false
                        }
                    } label: {
                        if isConnecting {
                            ProgressView().controlSize(.small)
                        } else {
                            Label("Connect", systemImage: "link.badge.plus")
                        }
                    }
                    .buttonStyle(.appPrimary)
                    .tint(AppStyle.green)
                    .disabled(
                        endpoint.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                            || apiKey.isEmpty
                            || isConnecting
                    )
                    Text("Saved securely on this Mac.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
        }
    }

    private var remoteModels: some View {
        VStack(alignment: .leading, spacing: 18) {
            Divider()
            VStack(alignment: .leading, spacing: 10) {
                Text("Models on \(appState.inferenceLabel)")
                    .font(.headline)
                ForEach(appState.teamCatalog) { model in
                    HStack(spacing: 10) {
                        Image(systemName: model.supportsVision ? "eye" : "text.bubble")
                            .foregroundStyle(AppStyle.green)
                            .frame(width: 20)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(model.displayName).font(.body.weight(.medium))
                            Text(model.name)
                                .font(.caption.monospaced())
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        if appState.teamLoadedModels.contains(where: {
                            $0.model == model.name || $0.model == model.repository
                        }) {
                            Label("Loaded", systemImage: "bolt.fill")
                                .font(.caption.weight(.medium))
                                .foregroundStyle(AppStyle.green)
                        }
                    }
                    .padding(.vertical, 5)
                }
            }

            VStack(alignment: .leading, spacing: 10) {
                Text("Ask the host for another model")
                    .font(.headline)
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 10) {
                        modelRequestFields
                    }
                    VStack(alignment: .leading, spacing: 10) {
                        modelRequestFields
                    }
                }
            }
        }
    }

    private var nearbyHosts: [DiscoveredMachBoostHost] {
        let saved = Set(appState.teamHosts.map { $0.endpoint.absoluteString })
        return appState.hostDiscovery.hosts.filter {
            $0.deviceID != appState.deviceID && !saved.contains($0.endpoint.absoluteString)
        }
    }

    private func connect(endpoint: String, token: String, onSuccess: (() -> Void)? = nil) {
        isConnecting = true
        Task {
            await appState.connectToTeamHost(endpoint: endpoint, token: token)
            isConnecting = false
            if appState.teamIsConnected {
                apiKey = ""
                onSuccess?()
            }
        }
    }

    private var connectionBadge: some View {
        let isRemoteReady = appState.teamIsConnected
        let color: Color = isRemoteReady
            ? .green
            : appState.inferenceMode == .team ? .orange : .secondary
        return Label(
            appState.inferenceStatusLabel,
            systemImage: isRemoteReady
                ? "network"
                : appState.inferenceMode == .team
                    ? "exclamationmark.triangle"
                    : "desktopcomputer"
        )
        .font(.caption.weight(.semibold))
        .foregroundStyle(color)
        .padding(.horizontal, 9)
        .frame(height: 26)
        .background(AppStyle.surface)
        .clipShape(RoundedRectangle(cornerRadius: 6))
    }

    private var includeLocalBinding: Binding<Bool> {
        Binding(
            get: { appState.includeLocalInHostPool },
            set: { appState.includeLocalInHostPool = $0 }
        )
    }

    private func statusIndicator(active: Bool) -> some View {
        Circle()
            .fill(active ? AppStyle.green : Color.secondary.opacity(0.55))
            .frame(width: 9, height: 9)
            .accessibilityLabel(active ? "Available" : "Unavailable")
    }

    private func sectionTitle(_ title: String, systemImage: String) -> some View {
        Label(title, systemImage: systemImage)
            .font(.headline)
    }

    private func compactMetric(_ label: String, value: Int) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text("\(value)")
                .font(.system(size: 18, weight: .medium))
                .monospacedDigit()
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func compactLatency(_ seconds: Double) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("RTT")
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text("\(Int((seconds * 1_000).rounded())) ms")
                .font(.callout.weight(.medium))
                .monospacedDigit()
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder
    private var modelRequestFields: some View {
        TextField("MLX repository or model alias", text: $requestedModel)
            .textFieldStyle(AppTextFieldStyle())
        TextField("Reason (optional)", text: $requestNote)
            .textFieldStyle(AppTextFieldStyle())
        Button {
            let model = requestedModel
            let note = requestNote
            requestedModel = ""
            requestNote = ""
            Task { await appState.requestModelFromHost(model, note: note) }
        } label: {
            Label("Request", systemImage: "paperplane")
        }
        .disabled(requestedModel.trimmingCharacters(in: .whitespaces).isEmpty)
    }
}

private struct HostConnectionSheet: View {
    let name: String
    let endpoint: URL
    let isConnecting: Bool
    let onCancel: () -> Void
    let onConnect: (String) -> Void
    @State private var apiKey = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack(spacing: 12) {
                Image(systemName: "desktopcomputer.and.arrow.down")
                    .font(.title2)
                    .foregroundStyle(AppStyle.green)
                VStack(alignment: .leading, spacing: 3) {
                    Text("Connect to \(name)")
                        .font(.title3.weight(.semibold))
                    Text(endpoint.absoluteString)
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                }
            }
            SecureField("API key from the host", text: $apiKey)
                .textFieldStyle(AppTextFieldStyle())
            Text("Find the key in MachBoost Settings on the host Mac.")
                .font(.caption)
                .foregroundStyle(.secondary)
            HStack {
                Spacer()
                Button("Cancel", action: onCancel)
                Button {
                    onConnect(apiKey)
                } label: {
                    if isConnecting {
                        ProgressView().controlSize(.small)
                    } else {
                        Text("Connect")
                    }
                }
                .buttonStyle(.appPrimary)
                .tint(AppStyle.green)
                .disabled(apiKey.isEmpty || isConnecting)
            }
        }
        .padding(24)
        .frame(width: 440)
    }
}
