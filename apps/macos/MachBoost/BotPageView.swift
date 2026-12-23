import AppKit
import MachBoostDaemonClient
import SwiftUI
import UniformTypeIdentifiers
import WebKit

/// A page a bot made, with ways to export, share, and delete it.
struct BotPageView: View {
    @State private var document: BotPageDocument?
    @State private var problem: String?
    @State private var isConfirmingDelete = false
    let page: BotPage
    let api: any MachBoostBotCrewAPI
    /// Where a share link leads: the address other people use to reach this Mac, or nil
    /// when only this Mac can open it.
    let shareEndpoint: URL?
    /// Called after the page was shared, unshared, or deleted.
    let changed: () -> Void
    let close: () -> Void

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                Text(page.title)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(AppStyle.ink)
                    .lineLimit(1)
                    .accessibilityAddTraits(.isHeader)
                if page.sharePath != nil {
                    AppBadge("Shared", symbol: "link", color: AppStyle.accent)
                }
                Spacer(minLength: 8)
                menu
                Button(action: close) { Image(systemName: "xmark") }
                    .buttonStyle(AppIconButtonStyle())
                    .accessibilityLabel("Close page")
                    .help("Close page")
            }
            .padding(.horizontal, 12)
            .frame(height: 44)
            content
        }
        .background(AppStyle.surface)
        // A new version replaces what is on screen.
        .task(id: "\(page.id)-\(page.version)") { await load() }
        .confirmationDialog("Delete “\(page.title)”?", isPresented: $isConfirmingDelete) {
            Button("Delete page", role: .destructive) {
                attempt {
                    try await api.deleteBotPage(id: page.id)
                    close()
                }
            }
        } message: {
            Text("Its link stops working too. This cannot be undone.")
        }
    }

    @ViewBuilder
    private var content: some View {
        if let problem {
            VStack(spacing: 10) {
                Text(problem)
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.inkMuted)
                    .multilineTextAlignment(.center)
                Button("Try again") { Task { await load() } }
                    .controlSize(.small)
            }
            .padding(24)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else if let document {
            BotPageWebView(document: document.document)
                .accessibilityIdentifier("bot-page")
        } else {
            ProgressView()
                .controlSize(.small)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private var menu: some View {
        Menu {
            Button("Save as HTML file…", action: export).disabled(document == nil)
            Section(sharingNote) {
                if page.sharePath == nil {
                    Button("Create link") {
                        attempt {
                            let shared = try await api.shareBotPage(id: page.id, shared: true)
                            copyLink(of: shared)
                        }
                    }
                } else {
                    Button("Copy link") { copyLink(of: page) }
                    Button("Turn off link") {
                        attempt { _ = try await api.shareBotPage(id: page.id, shared: false) }
                    }
                }
            }
            .disabled(shareEndpoint == nil)
            Divider()
            Button("Delete page…", role: .destructive) { isConfirmingDelete = true }
        } label: {
            Image(systemName: "square.and.arrow.up")
        }
        .menuStyle(.button)
        .buttonStyle(AppIconButtonStyle())
        .menuIndicator(.hidden)
        .fixedSize()
        .accessibilityLabel("Share or export page")
        .accessibilityIdentifier("bot-page-menu")
    }

    private var sharingNote: String {
        shareEndpoint == nil
            ? "Turn on network sharing in Server to use links"
            : "Anyone on your network with the link can open it"
    }

    private func load() async {
        problem = nil
        do {
            document = try await api.botPage(id: page.id)
        } catch is CancellationError {
        } catch let error as URLError where error.code == .cancelled {
        } catch {
            problem = error.localizedDescription
        }
    }

    private func attempt(_ action: @escaping () async throws -> Void) {
        Task {
            do {
                try await action()
                changed()
            } catch {
                problem = error.localizedDescription
            }
        }
    }

    private func copyLink(of page: BotPage) {
        guard let link = shareEndpoint.flatMap(page.shareURL) else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(link.absoluteString, forType: .string)
    }

    private func export() {
        guard let document else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.html]
        panel.nameFieldStringValue = Self.fileName(for: page.title)
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try Data(document.document.utf8).write(to: url, options: .atomic)
        } catch {
            problem = error.localizedDescription
        }
    }

    static func fileName(for title: String) -> String {
        let name = title.components(separatedBy: CharacterSet(charactersIn: "/:\\").union(.controlCharacters))
            .joined(separator: " ")
            .trimmingCharacters(in: CharacterSet(charactersIn: ". "))
        return "\(name.isEmpty ? "Page" : name).html"
    }
}

/// Shows untrusted HTML with no way out: it cannot load, open, or keep anything.
///
/// The document carries its own policy. This adds a second, independent layer.
struct BotPageWebView: NSViewRepresentable {
    let document: String

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> WKWebView { context.coordinator.webView }

    func updateNSView(_ view: WKWebView, context: Context) {
        context.coordinator.show(document)
    }

    @MainActor
    final class Coordinator: NSObject, WKNavigationDelegate, WKUIDelegate {
        private static let blockEverything = """
        [{"trigger": {"url-filter": ".*"}, "action": {"type": "block"}}]
        """

        let webView: WKWebView
        private var shown: String?
        private var loading: Task<Void, Never>?
        /// True only while our own document is being loaded.
        private var expectsDocument = false

        override init() {
            let configuration = WKWebViewConfiguration()
            configuration.websiteDataStore = .nonPersistent()
            configuration.preferences.javaScriptCanOpenWindowsAutomatically = false
            webView = WKWebView(frame: .zero, configuration: configuration)
            super.init()
            webView.navigationDelegate = self
            webView.uiDelegate = self
            webView.setValue(false, forKey: "drawsBackground")
        }

        func show(_ document: String) {
            guard document != shown else { return }
            shown = document
            loading?.cancel()
            loading = Task {
                // Without the rules nothing is shown, rather than shown unprotected.
                guard let rules = try? await WKContentRuleListStore.default().compileContentRuleList(
                    forIdentifier: "machboost-bot-page",
                    encodedContentRuleList: Self.blockEverything
                ), !Task.isCancelled else { return }
                let content = webView.configuration.userContentController
                content.removeAllContentRuleLists()
                content.add(rules)
                expectsDocument = true
                webView.loadHTMLString(document, baseURL: nil)
            }
        }

        func webView(
            _ webView: WKWebView,
            decidePolicyFor action: WKNavigationAction
        ) async -> WKNavigationActionPolicy {
            let address = action.request.url?.absoluteString ?? ""
            if action.targetFrame?.isMainFrame == true {
                defer { expectsDocument = false }
                return expectsDocument && address == "about:blank" ? .allow : .cancel
            }
            return action.targetFrame != nil && ["about:srcdoc", "about:blank"].contains(address)
                ? .allow : .cancel
        }

        func webView(
            _ webView: WKWebView,
            createWebViewWith configuration: WKWebViewConfiguration,
            for action: WKNavigationAction,
            windowFeatures: WKWindowFeatures
        ) -> WKWebView? {
            nil
        }

        func webView(
            _ webView: WKWebView,
            decideMediaCapturePermissionsFor origin: WKSecurityOrigin,
            initiatedBy frame: WKFrameInfo,
            type: WKMediaCaptureType
        ) async -> WKPermissionDecision {
            .deny
        }
    }
}
