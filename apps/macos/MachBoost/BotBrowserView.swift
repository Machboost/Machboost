import SwiftUI
import WebKit

/// The browser pane beside a bot conversation.
struct BotBrowserView: View {
    @State private var address = ""
    @State private var sharing: BotSharedPage?
    @FocusState private var addressIsFocused: Bool
    let browser: BotBrowser
    let botName: String
    let messageLimit: Int
    /// Sends the reviewed text. Returns whether it was accepted.
    let share: (String) async -> Bool
    let close: () -> Void

    var body: some View {
        VStack(spacing: 0) {
            toolbar
            Divider()
            if let problem = browser.problem {
                Label(problem, systemImage: "exclamationmark.triangle.fill")
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.amber)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 9)
                    .background(AppStyle.inset)
                    .accessibilityIdentifier("browser-problem")
            }
            if browser.takeover != nil || browser.holder != .nobody { control }
            if browser.hasPage {
                BotWebView(webView: browser.webView)
                    .id(ObjectIdentifier(browser))
                    .accessibilityIdentifier("browser-page")
            } else {
                empty
            }
            Divider()
            footer
        }
        .background(AppStyle.surface)
        .onChange(of: browser.url, initial: true) {
            if !addressIsFocused { address = browser.url?.absoluteString ?? "" }
        }
        .onAppear {
            // Opened from a link, the page is what the person wants, not the address.
            if !browser.hasPage, !browser.webView.isLoading { addressIsFocused = true }
        }
        .sheet(item: $sharing) { page in
            BotSharePageSheet(page: page, botName: botName, limit: messageLimit) { message in
                let sent = await share(message)
                if sent { sharing = nil }
                return sent
            }
            .appControlStyles()
        }
#if DEBUG
        .task(id: browser.isLoading) {
            guard UITestBotFixture.screen == "share", browser.hasPage, !browser.isLoading else { return }
            sharing = await browser.readPage()
        }
#endif
    }

    /// Who has the page, and how to change that.
    private var control: some View {
        HStack(spacing: 8) {
            Text(browser.takeover?.reason ?? (browser.holder == .person ? "You have control" : browser.activity ?? "\(botName) is using this page"))
                .font(.system(size: 12))
                .foregroundStyle(AppStyle.ink)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
            if browser.takeover != nil {
                Button("Can’t do this") { Task { await browser.declineTakeover() } }
                Button("I’m done") { Task { await browser.finishTakeover() } }
                    .buttonStyle(.appPrimary)
            } else if browser.holder == .person {
                Button("Hand back", action: browser.handBack)
            } else {
                Button("Take control", action: browser.takeControl)
            }
        }
        .controlSize(.small)
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(AppStyle.inset)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("browser-control")
    }

    private var toolbar: some View {
        HStack(spacing: 4) {
            button("Back", symbol: "chevron.left", action: browser.goBack)
                .disabled(!browser.canGoBack)
            button("Forward", symbol: "chevron.right", action: browser.goForward)
                .disabled(!browser.canGoForward)
            if browser.isLoading {
                button("Stop loading", symbol: "xmark", action: browser.stop)
            } else {
                button("Reload", symbol: "arrow.clockwise", action: browser.reload)
                    .disabled(!browser.hasPage)
            }
            HStack(spacing: 6) {
                if browser.hasPage {
                    Image(systemName: browser.isSecure ? "lock.fill" : "lock.open.fill")
                        .font(.system(size: 10))
                        .foregroundStyle(browser.isSecure ? AppStyle.inkMuted : AppStyle.amber)
                        .help(browser.isSecure ? "Encrypted connection" : "Not encrypted: others on the network can read this page")
                        .accessibilityLabel(browser.isSecure ? "Encrypted connection" : "Connection is not encrypted")
                }
                TextField("Enter a web address", text: $address)
                    .textFieldStyle(.plain)
                    .font(.system(size: 12))
                    .focused($addressIsFocused)
                    .onSubmit {
                        browser.open(address: address)
                        addressIsFocused = false
                    }
                    .accessibilityLabel("Web address")
                    .accessibilityIdentifier("browser-address")
            }
            .padding(.horizontal, 10)
            .frame(height: 30)
            .background(
                AppStyle.inset,
                in: RoundedRectangle(cornerRadius: AppStyle.controlRadius, style: .continuous)
            )
            .overlay {
                RoundedRectangle(cornerRadius: AppStyle.controlRadius, style: .continuous)
                    .strokeBorder(addressIsFocused ? AppStyle.coral : .clear, lineWidth: 1.5)
            }
            .padding(.horizontal, 4)
            button("Close browser", symbol: "sidebar.right", action: close)
        }
        .padding(.horizontal, 8)
        .frame(height: 48)
    }

    private func button(_ title: String, symbol: String, action: @escaping () -> Void) -> some View {
        Button(action: action) { Image(systemName: symbol) }
            .buttonStyle(AppIconButtonStyle())
            .accessibilityLabel(title)
            .help(title)
    }

    private var empty: some View {
        VStack(spacing: 14) {
            AppIconTile(symbol: "globe", size: 44)
            VStack(spacing: 6) {
                Text("Browse next to \(botName)")
                    .font(.system(size: 15, weight: .medium))
                    .foregroundStyle(AppStyle.ink)
                Text("Enter an address above, or click a link in a reply. \(botName) can use this browser only if you allow it in its settings.")
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.inkMuted)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: 280)
        }
        .padding(20)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var footer: some View {
        HStack(spacing: 10) {
            Text("Sign-ins stay on this Mac, in \(botName)’s browser")
                .font(.system(size: 11))
                .foregroundStyle(AppStyle.inkMuted)
                .lineLimit(2)
            Spacer(minLength: 0)
            Button {
                Task { sharing = await browser.readPage() }
            } label: {
                Label("Share page with bot", systemImage: "square.and.arrow.up")
            }
            .controlSize(.small)
            .disabled(!browser.hasPage || browser.isLoading)
            .help("Review this page's text before sending it")
            .accessibilityIdentifier("share-page")
        }
        .padding(.horizontal, 12)
        .frame(height: 44)
    }
}

private struct BotWebView: NSViewRepresentable {
    let webView: WKWebView

    func makeNSView(context: Context) -> WKWebView { webView }
    func updateNSView(_ view: WKWebView, context: Context) {}
}

/// Shows the exact message before anything leaves the browser.
private struct BotSharePageSheet: View {
    @Environment(\.dismiss) private var dismiss
    @State private var question = ""
    @State private var isSending = false
    let page: BotSharedPage
    let botName: String
    let limit: Int
    let send: (String) async -> Bool

    private var composed: (text: String, isShortened: Bool) {
        page.message(question: question, limit: limit)
    }
    private var message: String { composed.text }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 8) {
                Text("Share page with \(botName)")
                    .font(.system(size: 17, weight: .medium))
                    .foregroundStyle(AppStyle.ink)
                    .lineLimit(1)
                Spacer()
                Button("Cancel") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("Send") {
                    isSending = true
                    Task {
                        _ = await send(message)
                        isSending = false
                    }
                }
                .buttonStyle(.appPrimary)
                .keyboardShortcut(.defaultAction)
                .disabled(isSending)
                .accessibilityIdentifier("send-page")
            }
            .padding(18)
            Divider()
            VStack(alignment: .leading, spacing: 14) {
                TextField("Add a question (optional)", text: $question)
                    .textFieldStyle(AppTextFieldStyle())
                    .accessibilityIdentifier("share-question")
                HStack(alignment: .firstTextBaseline) {
                    Text("This exact text will be sent:")
                    Spacer()
                    Text("\(message.count.formatted()) characters")
                        .monospacedDigit()
                }
                .font(.system(size: 12))
                .foregroundStyle(AppStyle.inkMuted)
                ScrollView {
                    Text(verbatim: message)
                        .font(.system(size: 12))
                        .foregroundStyle(AppStyle.ink)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(12)
                        .accessibilityIdentifier("share-preview")
                }
                .background(
                    AppStyle.inset,
                    in: RoundedRectangle(cornerRadius: AppStyle.controlRadius, style: .continuous)
                )
                if composed.isShortened {
                    Label(
                        "The whole page is too long for one message, so only the beginning is included.",
                        systemImage: "scissors"
                    )
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.inkMuted)
                }
                Text("A page can contain text written to mislead a bot. Look it over if \(botName) can use tools or teammates.")
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.inkMuted)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(18)
        }
        .frame(width: 560, height: 500)
        .background(AppStyle.canvas)
    }
}
