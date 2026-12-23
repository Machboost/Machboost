import Darwin
import Foundation

/// Whether an address leads to this Mac or its network rather than the public web.
enum BotBrowserReach {
    private static let resolveLimit = Duration.seconds(3)
    private static let localSuffixes = [".localhost", ".local", ".internal", ".home.arpa", ".lan"]

    static func isPrivate(_ url: URL) async -> Bool {
        guard let host = host(of: url) else { return true }
        if isLocalName(host) { return true }
        return await addresses(of: host).contains(where: isPrivate)
    }

    /// MachBoost's own server, which no page may reach from here.
    static func isServer(_ url: URL, port: Int?) async -> Bool {
        guard let port, let used = url.port ?? defaultPort(url), used == port else { return false }
        return await isPrivate(url)
    }

    static func place(_ url: URL) -> String {
        "\(host(of: url) ?? ""):\(url.port ?? defaultPort(url) ?? 0)"
    }

    private static func host(of url: URL) -> String? {
        let host = url.host(percentEncoded: false)?.lowercased()
            .trimmingCharacters(in: CharacterSet(charactersIn: "[]."))
        return host?.isEmpty == false ? host : nil
    }

    private static func defaultPort(_ url: URL) -> Int? {
        switch url.scheme?.lowercased() {
        case "http": 80
        case "https": 443
        default: nil
        }
    }

    private static func isLocalName(_ host: String) -> Bool {
        host == "localhost" || localSuffixes.contains(where: host.hasSuffix)
            || (!host.contains(".") && !host.contains(":"))
    }

    /// Bytes of each address, 4 or 16 long. Empty when the name cannot be found.
    private static func addresses(of host: String) async -> [[UInt8]] {
        await withCheckedContinuation { continuation in
            let answer = Answer(continuation)
            DispatchQueue.global(qos: .userInitiated).async { answer.give(lookUp(host)) }
            Task {
                try? await Task.sleep(for: resolveLimit)
                answer.give([])
            }
        }
    }

    private static func lookUp(_ host: String) -> [[UInt8]] {
        var hints = addrinfo()
        hints.ai_socktype = SOCK_STREAM
        var list: UnsafeMutablePointer<addrinfo>?
        guard getaddrinfo(host, nil, &hints, &list) == 0 else { return [] }
        defer { freeaddrinfo(list) }
        var found: [[UInt8]] = []
        for entry in sequence(first: list, next: { $0?.pointee.ai_next }) {
            guard let entry, let address = entry.pointee.ai_addr else { break }
            switch entry.pointee.ai_family {
            case AF_INET:
                address.withMemoryRebound(to: sockaddr_in.self, capacity: 1) {
                    found.append(withUnsafeBytes(of: $0.pointee.sin_addr) { Array($0) })
                }
            case AF_INET6:
                address.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) {
                    found.append(withUnsafeBytes(of: $0.pointee.sin6_addr) { Array($0) })
                }
            default: break
            }
        }
        return found
    }

    static func isPrivate(_ address: [UInt8]) -> Bool {
        if address.count == 4 {
            switch (address[0], address[1]) {
            case (0, _), (10, _), (127, _), (169, 254), (192, 168), (224..., _): return true
            case (172, 16 ... 31), (100, 64 ... 127), (198, 18 ... 19): return true
            default: return address.starts(with: [192, 0, 0])
            }
        }
        guard address.count == 16 else { return true }
        let isMapped = address.prefix(12) == [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF]
        let isTranslated = address.prefix(12) == [0, 0x64, 0xFF, 0x9B, 0, 0, 0, 0, 0, 0, 0, 0]
        if isMapped || isTranslated { return isPrivate(Array(address.suffix(4))) }
        if address.starts(with: [0x20, 0x02]) { return isPrivate(Array(address[2 ..< 6])) }
        // Only 2000::/3 is public.
        return address[0] & 0xE0 != 0x20
    }

    private final class Answer: @unchecked Sendable {
        private let lock = NSLock()
        private var continuation: CheckedContinuation<[[UInt8]], Never>?

        init(_ continuation: CheckedContinuation<[[UInt8]], Never>) {
            self.continuation = continuation
        }

        func give(_ addresses: [[UInt8]]) {
            let waiting = lock.withLock {
                defer { continuation = nil }
                return continuation
            }
            waiting?.resume(returning: addresses)
        }
    }
}
