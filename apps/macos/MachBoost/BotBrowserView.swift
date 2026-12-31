import AppKit
import MachBoostDaemonClient
import SwiftUI
import WebKit

/// The browser beside a bot conversation, shared by the bot and its owner.
struct BotBrowserView: View {
    @State private var address = ""
    @State private var sharing: BotSharedPage?
    @State private var isAllowingActions = false
    @State private var isClearing = false
    @FocusState private var addressIsFocused: Bool
    let browser: BotBrowser
    let bot: BotSummary
    /// Nil on servers whose bots cannot use a browser.
    let access: BotBrowserAccess?
    let risk: String?
    let messageLimit: Int
    let setAccess: (BotBrowserAccess) -> Void
    /// Sends the reviewed text. Returns whether it was accepted.
    let share: (String) async -> Bool
    let clearData: () -> Void

    private var isBotWorking: Bool { browser.holder == .bot }

    var body: some View {
        VStack(spacing: 0) {
            if let access { accessRow(access) }
            toolbar
            if let problem = browser.problem {
                Label(problem, systemImage: "exclamationmark.triangle.fill")
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.amber)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 16)
                    .padding(.bottom, 9)
                    .accessibilityIdentifier("browser-problem")
            }
            ZStack(alignment: .bottom) {
                if browser.hasPage {
                    BotWebView(webView: browser.webView)
                        .id(ObjectIdentifier(browser))
                        .accessibilityIdentifier("browser-page")
                } else {
                    empty
                }
                if browser.takeover != nil || browser.holder != .nobody { control }
            }
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay {
                // The frame lights up while the bot has the page.
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .strokeBorder(isBotWorking ? AppStyle.brand : AppStyle.line, lineWidth: isBotWorking ? 2 : 1)
                    .allowsHitTesting(false)
            }
            .padding([.horizontal, .bottom], 8)
            .animation(.easeOut(duration: 0.2), value: isBotWorking)
        }
        .onChange(of: browser.url, initial: true) {
            if !addressIsFocused { address = browser.url?.absoluteString ?? "" }
        }
        .sheet(item: $sharing) { page in
            BotSharePageSheet(page: page, botName: bot.name, limit: messageLimit) { message in
                let sent = await share(message)
                if sent { sharing = nil }
                return sent
            }
            .appControlStyles()
        }
        .confirmationDialog("Let \(bot.name) act by itself?", isPresented: $isAllowingActions) {
            Button("Let it act") { setAccess(.act) }
        } message: {
            Text("It will press buttons and send forms without asking, on any site it is signed in to. A page can contain hidden instructions that mislead it. Passwords and card details are still left to you.")
        }
        .confirmationDialog("Sign \(bot.name) out everywhere?", isPresented: $isClearing) {
            Button("Sign out and clear", role: .destructive, action: clearData)
        } message: {
            Text("This closes the page and removes the sign-ins and site data in \(bot.name)’s browser.")
        }
#if DEBUG
        .task(id: browser.isLoading) {
            guard UITestBotFixture.screen == "share", browser.hasPage, !browser.isLoading else { return }
            sharing = await browser.readPage()
        }
#endif
    }

    // MARK: Access

    private func accessRow(_ access: BotBrowserAccess) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 1) {
                    Text("Let \(bot.name) use this browser")
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(AppStyle.ink)
                        .lineLimit(1)
                    if access != .off { modeMenu(access) }
                }
                Spacer(minLength: 0)
                Toggle("", isOn: Binding(
                    get: { access != .off },
                    set: { setAccess($0 ? .ask : .off) }
                ))
                .labelsHidden()
                .accessibilityLabel("Let \(bot.name) use this browser")
                .accessibilityIdentifier("browser-access")
            }
            if access != .off, let risk {
                Label(risk, systemImage: "exclamationmark.shield.fill")
                    .font(.system(size: 11.5))
                    .foregroundStyle(AppStyle.amber)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("browser-risk")
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(AppStyle.inset, in: RoundedRectangle(cornerRadius: 13, style: .continuous))
        .padding(.horizontal, 8)
    }

    private func modeMenu(_ access: BotBrowserAccess) -> some View {
        Menu {
            Button("Ask before it acts") { setAccess(.ask) }
            Button("Act by itself…") { isAllowingActions = true }
        } label: {
            HStack(spacing: 4) {
                Text(access == .act ? "Acts by itself" : "Reads freely, asks before it acts")
                Image(systemName: "chevron.down").font(.system(size: 7, weight: .bold))
            }
            .font(.system(size: 11.5))
            .foregroundStyle(access == .act ? AppStyle.amber : AppStyle.inkMuted)
            .contentShape(Rectangle())
            .accessibilityElement(children: .combine)
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .accessibilityLabel("How \(bot.name) uses the browser")
        .accessibilityValue(access == .act ? "Acts by itself" : "Asks before it acts")
    }

    // MARK: Control

    /// Who has the page, and how to change that.
    private var control: some View {
        HStack(spacing: 10) {
            BotFace(name: bot.name, size: 26, mood: browser.takeover != nil ? .asking : isBotWorking ? .thinking : .calm)
            Text(status)
                .font(.system(size: 12.5, weight: .medium))
                .foregroundStyle(AppStyle.ink)
                .lineLimit(browser.takeover == nil ? 1 : nil)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
            if browser.takeover != nil {
                Button("Can’t do this") { Task { await browser.declineTakeover() } }
                Button("I’m done") { Task { await browser.finishTakeover() } }
                    .buttonStyle(.appAccent)
            } else if browser.holder == .person {
                Button("Hand back", action: browser.handBack)
                    .buttonStyle(.appAccent)
            } else {
                Button("Take control", action: browser.takeControl)
            }
        }
        .controlSize(.small)
        .padding(.leading, 8)
        .padding(.trailing, 10)
        .padding(.vertical, 8)
        .background(AppStyle.surface, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 20, style: .continuous).strokeBorder(AppStyle.line, lineWidth: 1)
        }
        .shadow(color: .black.opacity(0.18), radius: 16, y: 6)
        .padding(12)
        .frame(maxWidth: 520)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("browser-control")
    }

    private var status: String {
        if let takeover = browser.takeover { return takeover.reason }
        if browser.holder == .person { return "You have control. \(bot.name) is waiting." }
        return browser.activity ?? "\(bot.name) is using this page"
    }

    // MARK: Toolbar

    private var toolbar: some View {
        HStack(spacing: 2) {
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
            .padding(.horizontal, 12)
            .frame(height: 30)
            .background(AppStyle.inset, in: Capsule())
            .overlay { Capsule().strokeBorder(addressIsFocused ? AppStyle.brand : .clear, lineWidth: 1.5) }
            .padding(.horizontal, 4)
            button("Share page with \(bot.name)", symbol: "square.and.arrow.up") {
                Task { sharing = await browser.readPage() }
            }
            .disabled(!browser.hasPage || browser.isLoading)
            .accessibilityIdentifier("share-page")
            Menu {
                Button("Open in my own browser") { browser.url.map { _ = NSWorkspace.shared.open($0) } }
                    .disabled(!browser.hasPage)
                Button("Sign out everywhere…", role: .destructive) { isClearing = true }
            } label: {
                Image(systemName: "ellipsis")
            }
            .menuStyle(.button)
            .buttonStyle(AppIconButtonStyle())
            .menuIndicator(.hidden)
            .fixedSize()
            .accessibilityLabel("More browser actions")
        }
        .padding(.horizontal, 8)
        .frame(height: 46)
    }

    private func button(_ title: String, symbol: String, action: @escaping () -> Void) -> some View {
        Button(action: action) { Image(systemName: symbol) }
            .buttonStyle(AppIconButtonStyle())
            .accessibilityLabel(title)
            .help(title)
    }

    private var empty: some View {
        VStack(spacing: 12) {
            Image(systemName: "globe")
                .font(.system(size: 26, weight: .light))
                .foregroundStyle(AppStyle.inkFaint)
            Text(
                access == nil || access == .off
                    ? "Open a page above, or turn the browser on and ask \(bot.name) to look something up."
                    : "Ask \(bot.name) to look something up, or open a page yourself."
            )
            .font(.system(size: 13))
            .foregroundStyle(AppStyle.inkMuted)
            .multilineTextAlignment(.center)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: 260)
            Text("Sign-ins stay on this Mac, apart from your own browser.")
                .font(.system(size: 11.5))
                .foregroundStyle(AppStyle.inkFaint)
        }
        .padding(20)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(AppStyle.canvas)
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
