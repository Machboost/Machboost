import MachBoostDaemonClient
import SwiftUI

/// A connector with everything it offers, so that a bot can be given all of it at once.
struct BotConnector: Identifiable, Equatable {
    let id: String
    let name: String
    let tools: [BotTool]

    static func grouped(_ tools: [BotTool]) -> [BotConnector] {
        let byServer = Dictionary(grouping: tools, by: \.serverID)
        return byServer.map { BotConnector(id: $0, name: $1[0].serverName, tools: $1) }
            .sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    /// Asking about everything is the same as asking about changes when nothing only reads.
    var choices: [BotConnectorAccess] {
        tools.contains { $0.readOnly == true } ? [.off, .on, .ask] : [.off, .ask]
    }

    func access(in grants: [BotToolGrant]) -> BotConnectorAccess {
        let own = grants.filter { $0.serverID == id }
        guard !own.isEmpty else { return .off }
        let given = Dictionary(own.map { ($0.tool, BotToolAccess(grant: $0)) }, uniquingKeysWith: { first, _ in first })
        return choices.first { choice in
            choice != .off && given.count == tools.count
                && tools.allSatisfy { given[$0.tool] == choice.access(to: $0) }
        } ?? .custom
    }

    /// The bot's grants after this connector is set as a whole. Those of others stay as they are.
    func setting(_ access: BotConnectorAccess, in grants: [BotToolGrant]) -> [BotToolGrant] {
        guard access != .custom else { return grants }
        return grants.filter { $0.serverID != id } + tools.compactMap { access.access(to: $0).grant(for: $0) }
    }
}

enum BotConnectorAccess: String, Identifiable {
    case off = "Off"
    case on = "On, asks before changes"
    case ask = "On, asks every time"
    /// Set tool by tool, which only the list of tools can do.
    case custom = "Some tools"

    var id: String { rawValue }

    var shortTitle: String {
        switch self {
        case .off: "Off"
        case .on: "Asks before changes"
        case .ask: "Asks each time"
        case .custom: "Some tools"
        }
    }

    fileprivate func access(to tool: BotTool) -> BotToolAccess {
        switch self {
        case .off, .custom: .off
        case .on: tool.readOnly == true ? .read : .ask
        case .ask: .ask
        }
    }
}

/// One connector in the editor. Its tools stay folded away until someone wants to pick.
struct BotConnectorRow: View {
    let connector: BotConnector
    @Binding var grants: [BotToolGrant]
    @Binding var isOpen: Bool

    private var access: BotConnectorAccess { connector.access(in: grants) }

    var body: some View {
        HStack(spacing: 12) {
            Button { isOpen.toggle() } label: {
                HStack(spacing: 8) {
                    Image(systemName: "chevron.right")
                        .font(.system(size: 9, weight: .bold))
                        .foregroundStyle(AppStyle.inkFaint)
                        .rotationEffect(.degrees(isOpen ? 90 : 0))
                    VStack(alignment: .leading, spacing: 3) {
                        Text(connector.name)
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(AppStyle.ink)
                        Text(detail)
                            .font(.system(size: 12))
                            .foregroundStyle(AppStyle.inkMuted)
                    }
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Tools of \(connector.name)")
            .accessibilityValue(isOpen ? "Shown" : "Hidden")
            Spacer()
            Picker("Access to \(connector.name)", selection: Binding(
                get: { access },
                set: { grants = connector.setting($0, in: grants) }
            )) {
                ForEach(connector.choices) { Text($0.rawValue).tag($0) }
                if access == .custom { Text(access.rawValue).tag(access) }
            }
            .labelsHidden()
            .frame(width: 200)
            .accessibilityIdentifier("connector-\(connector.name)")
        }
        .padding(14)
    }

    private var detail: String {
        let count = BotFormat.count(connector.tools.count, "tool")
        guard access == .custom else { return count }
        let given = grants.count { $0.serverID == connector.id }
        return "\(given) of \(count) on"
    }
}
