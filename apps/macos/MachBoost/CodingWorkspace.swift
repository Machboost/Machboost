import Foundation
import MachBoostDaemonClient

enum CodingWorkspaceError: LocalizedError {
    case invalidArguments(String)
    case pathOutsideWorkspace
    case pathNotFound(String)

    var errorDescription: String? {
        switch self {
        case let .invalidArguments(message): message
        case .pathOutsideWorkspace: "The requested path is outside the selected repository."
        case let .pathNotFound(path): "No repository file exists at \(path)."
        }
    }
}

struct CodingToolResult: Sendable {
    let callID: String?
    let name: String
    let content: String
    var changes: [CodingFileChange] = []
}

enum CodingToolState: String, Codable, Hashable, Sendable {
    case requested
    case queued
    case running
    case succeeded
    case denied
    case failed
}

struct CodingToolActivity: Codable, Hashable, Identifiable, Sendable {
    let id: String
    let call: APIToolCall
    var state: CodingToolState
    var output: String?
    var changedPath: String?
    var changePatch: String?
    /// Every file one call changed. Older conversations only have the two fields above.
    var changes: [CodingFileChange]?
    /// What the call does, in the tool host's words.
    var title: String?

    var fileChanges: [CodingFileChange] {
        if let changes { return changes }
        guard let changedPath, let changePatch else { return [] }
        return [CodingFileChange(path: changedPath, patch: changePatch)]
    }

    mutating func record(_ changes: [CodingFileChange]) {
        guard !changes.isEmpty else { return }
        self.changes = changes
        changedPath = changes.map(\.path).joined(separator: ", ")
    }

    init(call: APIToolCall, state: CodingToolState = .queued) {
        self.id = call.id ?? "activity-\(UUID().uuidString.lowercased())"
        self.call = call
        self.state = state
        self.output = nil
        self.changedPath = nil
        self.changePatch = nil
    }
}

/// Reuses the result of an identical read while nothing can have changed it.
struct CodingToolResultCache {
    let repeatable: Set<String>
    private var results: [APIToolCall.Function: String] = [:]

    init(repeatable: Set<String>) {
        self.repeatable = repeatable
    }

    func result(for call: APIToolCall) -> String? {
        results[call.function]
    }

    /// Records a call that ran. Anything but a read may have changed what earlier
    /// reads returned, even when it failed part way.
    mutating func record(_ call: APIToolCall, tool: String, result: String, succeeded: Bool) {
        guard repeatable.contains(tool) else {
            // A plan or the output of a server changes nothing, but clearing is always safe.
            results.removeAll()
            return
        }
        if succeeded { results[call.function] = result }
    }
}

/// Keeps a long tool loop inside the context window by shortening old output,
/// which the model can read again.
enum CodingTranscript {
    static let keptToolResults = 4
    static let shortenedCharacters = 200
    private static let usablePercent = 75

    static func estimatedTokens(_ messages: [APIChatMessage]) -> Int {
        let bytes = messages.reduce(0) { total, message in
            let calls = message.toolCalls.flatMap { try? JSONEncoder().encode($0).count } ?? 0
            return total + message.content.utf8.count + calls + 24
        }
        return bytes / 3
    }

    static func isNearLimit(_ messages: [APIChatMessage], contextLength: Int) -> Bool {
        estimatedTokens(messages) > contextLength * usablePercent / 100
    }

    static func fitted(_ messages: [APIChatMessage], contextLength: Int) -> [APIChatMessage] {
        guard isNearLimit(messages, contextLength: contextLength) else { return messages }
        let results = messages.indices.filter { messages[$0].role == "tool" }
        let shortened = Set(results.dropLast(keptToolResults))
        return messages.enumerated().map { index, message in
            guard shortened.contains(index),
                  message.content.count > shortenedCharacters * 2 else { return message }
            let removed = message.content.count - shortenedCharacters
            return APIChatMessage(
                role: message.role,
                content: message.content.prefix(shortenedCharacters)
                    + "\n[\(removed) characters removed to save context; run the tool again if needed]",
                images: message.images,
                toolCalls: message.toolCalls,
                toolName: message.toolName,
                toolCallID: message.toolCallID
            )
        }
    }
}

/// Notices a reply that announces work instead of doing it, as `machboost/coding_turns.py`
/// does. Smaller models often end with "I will now fix the tests" and no tool call.
enum CodingTurn {
    static let maximumNudges = 2
    static let nudge = "You said what you would do but called no tool, so nothing has happened. Do it now by calling a tool. Only if the whole request is already complete, say so in one sentence."
    private static let closingCharacters = 300

    /// Once something was changed or run, earlier sentences usually describe what was
    /// done, so only the end of the reply counts.
    static func announcesWork(_ reply: String, acted: Bool) -> Bool {
        let prose = reply.replacingOccurrences(
            of: #"(?s)```.*?(?:```|\z)"#, with: "", options: .regularExpression
        ).trimmingCharacters(in: .whitespacesAndNewlines)
        let part = acted ? String(prose.suffix(closingCharacters)) : prose
        return part.range(
            of: #"\b(?:I(?:['’]ll| will| am going to|['’]m going to)|let me(?! know)|let['’]s|(?:next|now),? I)\b"#,
            options: [.regularExpression, .caseInsensitive]
        ) != nil
    }
}

extension [APIChatMessage] {
    /// Adds a remark from the user's side. Several chat templates refuse two user
    /// messages in a row, so it joins the last one when there is one.
    mutating func appendUserText(_ text: String) {
        guard let last, last.role == MessageRole.user.rawValue else {
            append(APIChatMessage(role: MessageRole.user.rawValue, content: text))
            return
        }
        self[count - 1] = APIChatMessage(
            role: last.role, content: last.content + "\n\n" + text, images: last.images
        )
    }
}

enum CodingWorkspace {
    static let maximumToolRounds = 100
    static func supports(_ call: APIToolCall) -> Bool {
        let name = call.function.name
        guard !name.isEmpty, name.count <= 64 else { return false }
        return name.range(
            of: #"^[A-Za-z0-9_-]+$"#,
            options: .regularExpression
        ) != nil
    }

    static func summary(of call: APIToolCall) -> String {
        let arguments = object(call.function.arguments)
        let path = string(arguments["path"]) ?? "repository"
        switch call.function.name {
        case "replace_in_file": return "Edit \(path)"
        case "create_file", "write_file": return "Write \(path)"
        case "apply_patch": return "Apply a patch"
        case "delete_file": return "Delete \(path)"
        case "git_diff": return "Review workspace changes"
        case "run_command":
            return "Run \(string(arguments["command"]) ?? "repository command")"
        case "read_file": return "Read \(path)"
        case "search_code": return "Search for \(string(arguments["query"]) ?? "text")"
        case "search_mcp_tools": return "Search connected tools"
        case "call_mcp_tool": return "Use \(string(arguments["name"]) ?? "connected tool")"
        default: return "Run \(call.function.name)"
        }
    }

    /// Everything the user is approving for a connected tool. Nothing is left out.
    static func connectorDetail(of call: APIToolCall) -> String {
        let arguments = object(call.function.arguments)
        let connector = string(arguments["server_id"]) ?? "unknown connector"
        let input = arguments["arguments"].flatMap { try? JSONEncoder().encode($0) }
            .map { String(decoding: $0, as: UTF8.self) } ?? "no input"
        return visible("\(summary(of: call)) on \(connector) with \(input)")
    }

    /// Escapes control and formatting characters that could disguise the text.
    private static func visible(_ text: String) -> String {
        text.unicodeScalars.map { scalar in
            switch scalar.properties.generalCategory {
            case .control, .format, .lineSeparator, .paragraphSeparator:
                scalar.escaped(asASCII: true)
            default:
                String(scalar)
            }
        }.joined()
    }

    static func activitySummary(of call: APIToolCall) -> String {
        let arguments = object(call.function.arguments)
        let path = string(arguments["path"]) ?? "repository root"
        switch call.function.name {
        case "list_files": return "Listed files in \(path)"
        case "read_file": return "Read \(path)"
        case "search_code": return "Searched for \(string(arguments["query"]) ?? "text")"
        case "replace_in_file": return "Edited \(path)"
        case "create_file": return "Created \(path)"
        case "write_file": return "Wrote \(path)"
        case "apply_patch": return "Applied a patch"
        case "background_command": return "Checked a background command"
        case "read_web_page": return "Read \(string(arguments["url"]) ?? "a web page")"
        case "web_search": return "Searched the web for \(string(arguments["query"]) ?? "something")"
        case "update_plan": return "Updated the plan"
        case "delete_file": return "Deleted \(path)"
        case "git_diff": return "Reviewed workspace changes"
        case "run_command": return "Ran \(string(arguments["command"]) ?? "command")"
        case "search_mcp_tools": return "Searched connected tools"
        case "call_mcp_tool": return "Used \(string(arguments["name"]) ?? "connected tool")"
        default: return "Ran \(call.function.name)"
        }
    }

    static func activityDetails(of call: APIToolCall) -> [(String, String)] {
        let arguments = object(call.function.arguments)
        let path = string(arguments["path"])
        switch call.function.name {
        case "list_files":
            return [("Directory", path ?? "Repository root")]
        case "read_file":
            var rows = [("File", path ?? "Unknown")]
            if let start = int(arguments["start_line"]), let end = int(arguments["end_line"]) {
                rows.append(("Lines", "\(start)-\(end)"))
            }
            return rows
        case "search_code":
            return [
                ("Query", string(arguments["query"]) ?? ""),
                ("Location", path ?? "Entire repository"),
            ]
        case "replace_in_file", "create_file", "write_file", "delete_file":
            return [("File", path ?? "Unknown")]
        case "read_web_page":
            return [("Address", string(arguments["url"]) ?? "Unknown")]
        case "git_diff":
            return [("File", path ?? "Entire repository")]
        case "run_command":
            let command = string(arguments["command"]) ?? "Unknown"
            let arguments = stringArray(arguments["arguments"]).joined(separator: " ")
            return [("Command", ([command, arguments].filter { !$0.isEmpty }).joined(separator: " "))]
        case "search_mcp_tools":
            return [("Query", string(arguments["query"]) ?? "")]
        case "call_mcp_tool":
            return [
                ("Tool", string(arguments["name"]) ?? "Unknown"),
                ("Connector", string(arguments["server_id"]) ?? "Unknown"),
            ]
        default:
            return []
        }
    }

    static func displayResult(_ content: String) -> String {
        guard
            let data = content.data(using: .utf8),
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            return content
        }
        if let error = object["error"] as? String { return error }
        if let files = object["files"] as? [String] {
            return files.isEmpty ? "No files found." : files.joined(separator: "\n")
        }
        if let text = object["content"] as? String { return text }
        if let matches = object["matches"] as? [[String: Any]] {
            if matches.isEmpty { return "No matches found." }
            return matches.map { match in
                let path = match["path"] as? String ?? "file"
                let line = match["line"] as? Int ?? 0
                let text = match["text"] as? String ?? ""
                return "\(path):\(line)  \(text)"
            }.joined(separator: "\n")
        }
        if let path = object["path"] as? String, let status = object["status"] as? String {
            return "\(status.capitalized) \(path)"
        }
        if let output = object["output"] as? String { return output }
        return content
    }

    static func visibleAssistantText(_ text: String) -> String {
        var value = text.replacingOccurrences(
            of: #"(?s)<atem:function_calls>.*?</atem:function_calls>"#,
            with: "",
            options: [.regularExpression, .caseInsensitive]
        )
        value = value.replacingOccurrences(
            of: #"(?s)<tool_call\b[^>]*>.*?</tool_call>"#,
            with: "",
            options: [.regularExpression, .caseInsensitive]
        )
        value = value.replacingOccurrences(
            of: #"<\|(?:start|message|end|call|channel|eom|eot)\|>"#,
            with: "",
            options: [.regularExpression, .caseInsensitive]
        )
        value = value.replacingOccurrences(
            of: #"^\s*(?:(?:assistant\s+)?to\s*=\s*user\s*)+"#,
            with: "",
            options: [.regularExpression, .caseInsensitive]
        )
        return value.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func fileURL(relativePath: String, workspaceRoot: String?) -> URL? {
        guard let workspaceRoot else { return nil }
        let root = URL(fileURLWithPath: workspaceRoot, isDirectory: true)
            .standardizedFileURL.resolvingSymlinksInPath()
        guard
            let file = try? safeURL(root: root, relativePath: relativePath, mustExist: true),
            contains(file, root: root)
        else {
            return nil
        }
        return file
    }

    private static func safeURL(
        root: URL,
        relativePath: String,
        mustExist: Bool
    ) throws -> URL {
        let trimmed = relativePath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.hasPrefix("/"), !trimmed.contains("\0") else {
            throw CodingWorkspaceError.pathOutsideWorkspace
        }
        let components = NSString(string: trimmed).pathComponents
        guard !components.contains(".."), !components.contains(".git") else {
            throw CodingWorkspaceError.pathOutsideWorkspace
        }
        let standardized = root.appendingPathComponent(trimmed).standardizedFileURL
        let resolved: URL
        if mustExist || FileManager.default.fileExists(atPath: standardized.path) {
            resolved = standardized.resolvingSymlinksInPath()
        } else {
            let parent = standardized.deletingLastPathComponent().resolvingSymlinksInPath()
            guard contains(parent, root: root) else {
                throw CodingWorkspaceError.pathOutsideWorkspace
            }
            resolved = parent.appendingPathComponent(standardized.lastPathComponent)
        }
        guard contains(resolved, root: root) else {
            throw CodingWorkspaceError.pathOutsideWorkspace
        }
        if mustExist, !FileManager.default.fileExists(atPath: resolved.path) {
            throw CodingWorkspaceError.pathNotFound(trimmed)
        }
        return resolved
    }

    private static func contains(_ candidate: URL, root: URL) -> Bool {
        candidate.path == root.path || candidate.path.hasPrefix(root.path + "/")
    }

    private static func object(_ value: JSONValue?) -> [String: JSONValue] {
        guard case let .object(object) = value else { return [:] }
        return object
    }

    private static func string(_ value: JSONValue?) -> String? {
        guard case let .string(string) = value else { return nil }
        return string
    }

    private static func int(_ value: JSONValue?) -> Int? {
        guard case let .number(number) = value else { return nil }
        return Int(number)
    }

    private static func stringArray(_ value: JSONValue?) -> [String] {
        guard case let .array(values) = value else { return [] }
        return values.compactMap(string)
    }
}
