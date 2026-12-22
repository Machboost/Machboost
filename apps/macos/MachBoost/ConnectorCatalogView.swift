import MachBoostDaemonClient
import SwiftUI

/// Connectors with known settings. Choosing one only fills in the form.
struct ConnectorCatalogView: View {
    let connectors: [ConnectorTemplate]
    let choose: (ConnectorTemplate) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 5) {
                Text("Set up a known connector")
                    .font(.system(size: 17, weight: .medium))
                    .foregroundStyle(AppStyle.ink)
                Text("Each one opens with its settings filled in. Nothing connects until you save it.")
                    .font(.system(size: 13))
                    .foregroundStyle(AppStyle.inkMuted)
            }
            LazyVGrid(
                columns: [GridItem(.adaptive(minimum: 230), spacing: 12, alignment: .top)],
                spacing: 12
            ) {
                ForEach(connectors) { card($0) }
            }
        }
        .padding(.top, 10)
    }

    private func card(_ connector: ConnectorTemplate) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                AppIconTile(symbol: connector.transport == "http" ? "network" : "terminal", size: 32)
                VStack(alignment: .leading, spacing: 2) {
                    Text(connector.name)
                        .font(.system(size: 14, weight: .medium))
                        .foregroundStyle(AppStyle.ink)
                    Text(connector.transport == "http" ? "Online service" : "Runs on this Mac")
                        .font(.system(size: 11))
                        .foregroundStyle(AppStyle.inkMuted)
                }
            }
            Text(connector.description)
                .font(.system(size: 12))
                .foregroundStyle(AppStyle.inkMuted)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
            HStack(spacing: 12) {
                Button("Set up") { choose(connector) }
                    .controlSize(.small)
                    .accessibilityLabel("Set up \(connector.name)")
                if let homepage = connector.homepage.flatMap(URL.init(string:)),
                   BotBrowserAddress.isAllowed(homepage) {
                    Link("Learn more", destination: homepage)
                        .buttonStyle(.plain)
                        .font(.system(size: 12))
                        .foregroundStyle(AppStyle.accent)
                        .accessibilityLabel("Learn more about \(connector.name)")
                }
            }
        }
        .frame(maxWidth: .infinity, minHeight: 130, alignment: .leading)
        .appCard(padding: 16)
    }
}

/// Turns the catalog's labelled inputs into the headers and variables a connector stores.
enum ConnectorFields {
    static func missing(
        _ fields: [ConnectorTemplate.Field],
        values: [String: String]
    ) -> [ConnectorTemplate.Field] {
        fields.filter { $0.required && value($0, values).isEmpty }
    }

    /// Anything also typed into the free-form box wins, because it is more specific.
    static func merge(
        _ fields: [ConnectorTemplate.Field],
        _ kind: ConnectorTemplate.Field.Kind,
        _ values: [String: String],
        into typed: [String: String]
    ) -> [String: String] {
        fields.reduce(into: typed) { result, field in
            let value = value(field, values)
            guard field.kind == kind, !value.isEmpty, result[field.name] == nil else { return }
            result[field.name] = value
        }
    }

    private static func value(_ field: ConnectorTemplate.Field, _ values: [String: String]) -> String {
        (values[field.id] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
