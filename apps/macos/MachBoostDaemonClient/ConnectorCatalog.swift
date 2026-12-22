import Foundation

/// A connector MachBoost knows how to describe. It is data only: listing one
/// contacts nothing, starts nothing, and turns nothing on.
public struct ConnectorTemplate: Decodable, Equatable, Identifiable, Sendable {
    public struct Field: Decodable, Equatable, Identifiable, Sendable {
        public enum Kind: String, Decodable, Sendable {
            case header, env
        }

        public let name: String
        public let label: String
        public let kind: Kind
        public let secret: Bool
        public let required: Bool
        public var id: String { "\(kind.rawValue):\(name)" }

        public init(name: String, label: String, kind: Kind, secret: Bool, required: Bool) {
            self.name = name
            self.label = label
            self.kind = kind
            self.secret = secret
            self.required = required
        }
    }

    public let id: String
    public let name: String
    public let description: String
    public let homepage: String?
    public let transport: String
    public let url: String?
    public let command: String?
    public let args: [String]
    public let fields: [Field]

    public init(
        id: String,
        name: String,
        description: String,
        homepage: String?,
        transport: String,
        url: String? = nil,
        command: String? = nil,
        args: [String] = [],
        fields: [Field] = []
    ) {
        self.id = id
        self.name = name
        self.description = description
        self.homepage = homepage
        self.transport = transport
        self.url = url
        self.command = command
        self.args = args
        self.fields = fields
    }
}

/// Kept apart from the main client so that clients without a catalog need not implement it.
public protocol MachBoostConnectorCatalogAPI: Sendable {
    func connectorCatalog() async throws -> [ConnectorTemplate]
}

extension MachBoostAPI: MachBoostConnectorCatalogAPI {
    public func connectorCatalog() async throws -> [ConnectorTemplate] {
        struct Response: Decodable { let connectors: [ConnectorTemplate] }
        let response: Response = try await get("/api/connectors/catalog")
        return response.connectors
    }
}
