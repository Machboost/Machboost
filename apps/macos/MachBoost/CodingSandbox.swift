import MachBoostDaemonClient
import SwiftUI

/// Whether commands are confined, in the tool host's words.
struct CodingSandboxStatus: Decodable, Equatable, Sendable {
    let active: Bool
    /// False on systems without a sandbox MachBoost can use.
    let available: Bool
    let summary: String
    /// What the person allowed for this project.
    let allowed: [String]
}

/// Something a command tried and was refused.
struct CodingBlockedAccess: Codable, Hashable, Sendable {
    let kind: String
    let target: String
    let title: String
    let reason: String
    /// Some things are only possible without the sandbox.
    let allowable: Bool
}

enum CodingSandboxScope: String, Encodable, Sendable {
    case once
    case project
}

/// Projects whose commands run without the sandbox, because the person chose that.
/// Kept in the app's own settings, which sandboxed commands can neither read nor change.
struct CodingSandboxChoices {
    private static let key = "machboost.coding.unconfinedProjects"
    var defaults = UserDefaults.standard

    func isConfined(_ path: String) -> Bool {
        !(defaults.stringArray(forKey: Self.key) ?? []).contains(path)
    }

    func setConfined(_ confined: Bool, _ path: String) {
        var paths = Set(defaults.stringArray(forKey: Self.key) ?? [])
        if confined { paths.remove(path) } else { paths.insert(path) }
        defaults.set(paths.sorted(), forKey: Self.key)
    }
}

/// Asks about what a command was refused. The command waits for the answer.
struct SandboxQuestion: Identifiable, Equatable {
    let id = UUID()
    let command: String
    let blocked: [CodingBlockedAccess]
}

@MainActor
final class SandboxQuestions: ObservableObject {
    @Published private(set) var question: SandboxQuestion?
    private var continuation: CheckedContinuation<CodingSandboxScope?, Never>?

    func ask(_ question: SandboxQuestion) async -> CodingSandboxScope? {
        answer(nil)
        return await withCheckedContinuation { continuation in
            self.continuation = continuation
            self.question = question
        }
    }

    func answer(_ scope: CodingSandboxScope?) {
        question = nil
        continuation?.resume(returning: scope)
        continuation = nil
    }
}

struct SandboxQuestionView: View {
    let question: SandboxQuestion
    let answer: (CodingSandboxScope?) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("The sandbox stopped this command")
                .font(.system(size: 17, weight: .medium))
                .foregroundStyle(AppStyle.ink)
                .accessibilityAddTraits(.isHeader)
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    Text(verbatim: question.command)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(AppStyle.ink)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(12)
                        .background(
                            AppStyle.inset,
                            in: RoundedRectangle(cornerRadius: AppStyle.controlRadius, style: .continuous)
                        )
                    Text("It wanted to:")
                        .font(.system(size: 12))
                        .foregroundStyle(AppStyle.inkMuted)
                    ForEach(question.blocked, id: \.self) { item in
                        VStack(alignment: .leading, spacing: 2) {
                            Text(verbatim: item.title)
                                .font(.system(size: 13, weight: .medium))
                                .foregroundStyle(AppStyle.ink)
                                .textSelection(.enabled)
                            Text(verbatim: "Blocked because \(item.reason)."
                                + (item.allowable ? "" : " This is only possible without the sandbox."))
                                .font(.system(size: 12))
                                .foregroundStyle(AppStyle.inkMuted)
                        }
                        .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
            .frame(maxHeight: 340)
            .fixedSize(horizontal: false, vertical: question.command.count < 600)
            Text("If you allow it, the command runs again from the start.")
                .font(.system(size: 12))
                .foregroundStyle(AppStyle.inkMuted)
            HStack(spacing: 8) {
                Spacer()
                Button("Keep Blocked") { answer(nil) }
                    .keyboardShortcut(.cancelAction)
                Button("Allow for This Project") { answer(.project) }
                Button("Allow Once") { answer(.once) }
                    .buttonStyle(.appPrimary)
            }
        }
        .padding(20)
        .frame(width: 560)
        .background(AppStyle.canvas)
        .appControlStyles()
        .accessibilityIdentifier("sandbox-question")
    }
}

/// Shows whether commands are confined, and lets the person change that.
struct CodingSandboxMenu: View {
    @State private var asksToTurnOff = false
    let status: CodingSandboxStatus
    let setActive: (Bool) -> Void
    let forget: () -> Void

    var body: some View {
        Menu {
            Section(status.active ? "Sandbox is on" : "Sandbox is off") {
                Text(status.active
                    ? "Commands can change this project only"
                    : "Commands can do anything you can do in Terminal")
            }
            if !status.allowed.isEmpty {
                Section("Also allowed here") {
                    ForEach(status.allowed, id: \.self) { Text(verbatim: $0) }
                    Button("Take all of this back", action: forget)
                }
            }
            if status.active {
                Button("Run without the sandbox…") { asksToTurnOff = true }
            } else if status.available {
                Button("Turn the sandbox on") { setActive(true) }
            }
        } label: {
            BotComposerPill(
                text: status.active ? "" : "No sandbox",
                symbol: status.active ? "lock.shield" : "lock.open",
                isWarning: !status.active
            )
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .accessibilityLabel("Sandbox for commands")
        .accessibilityValue(status.active ? "On" : "Off")
        .accessibilityIdentifier("coding-sandbox")
        .help(status.summary)
        .confirmationDialog("Run commands in this project without the sandbox?", isPresented: $asksToTurnOff) {
            Button("Run Without Sandbox", role: .destructive) { setActive(false) }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Commands can then read your passwords and keys, change any of your files, and reach any site. This stays so for this project until you turn the sandbox on again.")
        }
    }
}

/// Lets Git look at a project without letting the project decide what runs.
/// A repository can name programs for Git to start, and commands can write such settings.
enum ConfinedGit {
    private static let programs = "^(/usr/bin/git|/bin/(sh|bash)|/(Applications|Library|opt|usr/local)/.*/(git|git-[a-z-]+))$"
    private static let profile = """
    (version 1)
    (allow default)
    (deny network*)
    (deny file-write*)
    (allow file-write-data (literal "/dev/null"))
    (deny mach-lookup)
    (deny process-exec*)
    (allow process-exec* (regex "\(programs)"))
    """

    static let executable = URL(fileURLWithPath: "/usr/bin/sandbox-exec")

    /// The Git behind `/usr/bin/git`, which only passes the call on. To find it in Xcode it
    /// starts other programs and writes a file, and in here it can do neither.
    private static let git: String = {
        let process = Process()
        let output = Pipe()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
        process.arguments = ["--find", "git"]
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        guard (try? process.run()) != nil else { return "/usr/bin/git" }
        let found = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        process.waitUntilExit()
        let path = found.trimmingCharacters(in: .whitespacesAndNewlines)
        return process.terminationStatus == 0 && path.hasPrefix("/") ? path : "/usr/bin/git"
    }()

    static func arguments(_ arguments: [String]) -> [String] {
        ["-p", profile, git, "-c", "core.fsmonitor=false"] + arguments
    }
}
