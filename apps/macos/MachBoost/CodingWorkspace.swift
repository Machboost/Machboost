import Foundation
import MachBoostDaemonClient

enum CodingWorkspaceError: LocalizedError {
    case invalidArguments(String)
    case pathOutsideWorkspace
    case pathNotFound(String)
    case unsupportedFile(String)
    case ambiguousReplacement(Int)
    case fileAlreadyExists(String)
    case commandFailed(Int, String)
    case commandTimedOut(Int)

    var errorDescription: String? {
        switch self {
        case let .invalidArguments(message): message
        case .pathOutsideWorkspace: "The requested path is outside the selected repository."
        case let .pathNotFound(path): "No repository file exists at \(path)."
        case let .unsupportedFile(path): "\(path) is not a readable UTF-8 text file."
        case let .ambiguousReplacement(count):
            "The old text must occur exactly once; MachBoost found \(count) matches."
        case let .fileAlreadyExists(path): "A file already exists at \(path)."
        case let .commandFailed(status, output):
            "Command exited with status \(status).\(output.isEmpty ? "" : "\n\(output)")"
        case let .commandTimedOut(seconds):
            "Command exceeded the \(seconds)-second time limit."
        }
    }
}

struct CodingToolResult: Sendable {
    let callID: String?
    let name: String
    let content: String
    let changedPath: String?
    let changePatch: String?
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

    init(call: APIToolCall, state: CodingToolState = .queued) {
        self.id = call.id ?? "activity-\(UUID().uuidString.lowercased())"
        self.call = call
        self.state = state
        self.output = nil
        self.changedPath = nil
        self.changePatch = nil
    }
}

enum CodingPermissionMode: String, CaseIterable, Identifiable, Sendable {
    case automatic
    case manual
    case acceptEdits
    case plan
    case bypass

    var id: String { rawValue }

    var title: String {
        switch self {
        case .automatic: "Auto"
        case .manual: "Manual"
        case .acceptEdits: "Accept edits"
        case .plan: "Plan"
        case .bypass: "Bypass permissions"
        }
    }

    var subtitle: String {
        switch self {
        case .automatic: "Approve small edits; ask before broader changes"
        case .manual: "Always ask before changing files"
        case .acceptEdits: "Automatically accept repository file edits"
        case .plan: "Inspect and propose changes without editing"
        case .bypass: "Approve every tool inside the selected repository"
        }
    }

    var icon: String {
        switch self {
        case .automatic: "wand.and.sparkles"
        case .manual: "hand.raised"
        case .acceptEdits: "checkmark.square"
        case .plan: "list.bullet.clipboard"
        case .bypass: "bolt.shield"
        }
    }
}

enum CodingPermissionDecision: Equatable, Sendable {
    case allow
    case ask
    case deny(String)
}

/// Reuses the result of an identical read while nothing can have changed it.
struct CodingToolResultCache {
    private static let readOnlyTools: Set<String> = [
        "git_diff", "list_files", "read_file", "search_code", "search_mcp_tools",
    ]
    private var results: [APIToolCall.Function: String] = [:]

    func result(for call: APIToolCall) -> String? {
        results[call.function]
    }

    /// Records a call that ran. Anything but a read may have changed what earlier
    /// reads returned, even when it failed part way.
    mutating func record(_ call: APIToolCall, result: String, succeeded: Bool) {
        guard Self.readOnlyTools.contains(call.function.name) else {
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

enum CodingWorkspace {
    static let maximumToolRounds = 100
    static let mutatingTools: Set<String> = [
        "replace_in_file", "create_file", "delete_file", "run_command",
    ]

    static let tools: [APIToolDefinition] = [
        definition(
            name: "list_files",
            description: "List repository files below an optional relative directory.",
            properties: [
                "path": stringProperty("Relative directory; defaults to the repository root"),
                "limit": numberProperty("Maximum files to return, from 1 to 500"),
            ]
        ),
        definition(
            name: "read_file",
            description: "Read a bounded line range from a UTF-8 repository file.",
            properties: [
                "path": stringProperty("Repository-relative file path"),
                "start_line": numberProperty("First one-based line; defaults to 1"),
                "end_line": numberProperty("Last one-based line; defaults to 120 and at most 400 lines are returned"),
            ],
            required: ["path"]
        ),
        definition(
            name: "search_code",
            description: "Search text files in the repository for a literal query.",
            properties: [
                "query": stringProperty("Literal text to find"),
                "path": stringProperty("Optional relative directory or file"),
                "limit": numberProperty("Maximum matching lines, from 1 to 100"),
            ],
            required: ["query"]
        ),
        definition(
            name: "replace_in_file",
            description: "Replace one exact, unique text block in a repository file.",
            properties: [
                "path": stringProperty("Repository-relative file path"),
                "old_text": stringProperty("Exact existing text; it must occur once"),
                "new_text": stringProperty("Replacement text"),
            ],
            required: ["path", "old_text", "new_text"]
        ),
        definition(
            name: "create_file",
            description: "Create a new UTF-8 text file without overwriting an existing file.",
            properties: [
                "path": stringProperty("Repository-relative new file path"),
                "content": stringProperty("Complete file contents"),
            ],
            required: ["path", "content"]
        ),
        definition(
            name: "delete_file",
            description: "Delete one repository file. Directories cannot be deleted.",
            properties: ["path": stringProperty("Repository-relative file path")],
            required: ["path"]
        ),
        definition(
            name: "git_diff",
            description: "Show the repository working-tree diff, optionally for one path.",
            properties: ["path": stringProperty("Optional repository-relative file path")]
        ),
        definition(
            name: "run_command",
            description: "Run one non-shell command in the repository and return bounded output.",
            properties: [
                "command": stringProperty("Executable name, such as git, rg, npm, go, or swift"),
                "arguments": stringArrayProperty("Argument list; shell syntax is not supported"),
                "timeout_seconds": numberProperty("Time limit from 1 to 120 seconds"),
            ],
            required: ["command"]
        ),
    ]

    static func isMutating(_ call: APIToolCall) -> Bool {
        mutatingTools.contains(call.function.name)
    }

    static func supports(_ call: APIToolCall) -> Bool {
        let name = call.function.name
        guard !name.isEmpty, name.count <= 64 else { return false }
        return name.range(
            of: #"^[A-Za-z0-9_-]+$"#,
            options: .regularExpression
        ) != nil
    }

    static func tools(for mode: CodingPermissionMode) -> [APIToolDefinition] {
        guard mode == .plan else { return tools }
        return tools.filter { !mutatingTools.contains($0.function.name) }
    }

    static func systemPrompt(for mode: CodingPermissionMode) -> String {
        let policy: String
        switch mode {
        case .plan:
            policy = "This is a read-only planning session. Inspect the repository and propose a concrete plan, but do not edit files or claim that changes were applied."
        case .manual:
            policy = "Every file change requires explicit user approval."
        case .automatic:
            policy = "Small exact edits may be approved automatically; broader changes require user approval."
        case .acceptEdits:
            policy = "Repository file edits are approved automatically."
        case .bypass:
            policy = "Repository tools are approved automatically, but the selected repository boundary remains mandatory."
        }
        return """
        Coding mode is active for a repository selected by the user. Use repository tools only when they are needed, and stay within the user's requested scope. Prefer one targeted search or listing followed by only the necessary reads; batch independent calls in the same round. Once there is enough evidence to answer, stop exploring and answer immediately. Never claim a file was changed unless a write tool succeeds. \(policy) Do not request secrets, dependency caches, build output, or .git data. Keep changes focused and report the paths changed.
        """
    }

    static func permissionDecision(
        for call: APIToolCall,
        mode: CodingPermissionMode
    ) -> CodingPermissionDecision {
        guard isMutating(call) else { return .allow }
        if call.function.name == "run_command" {
            switch mode {
            case .plan:
                return .deny("Plan mode does not allow local commands.")
            case .bypass:
                return .allow
            case .automatic, .manual, .acceptEdits:
                return .ask
            }
        }
        switch mode {
        case .plan:
            return .deny("Plan mode does not allow repository changes.")
        case .manual:
            return .ask
        case .acceptEdits, .bypass:
            return .allow
        case .automatic:
            guard call.function.name == "replace_in_file" else { return .ask }
            let arguments = object(call.function.arguments)
            let oldText = string(arguments["old_text"]) ?? ""
            let newText = string(arguments["new_text"]) ?? ""
            let changedLines = max(
                oldText.components(separatedBy: .newlines).count,
                newText.components(separatedBy: .newlines).count
            )
            return max(oldText.count, newText.count) <= 4_000 && changedLines <= 80
                ? .allow
                : .ask
        }
    }

    static func summary(of call: APIToolCall) -> String {
        let arguments = object(call.function.arguments)
        let path = string(arguments["path"]) ?? "repository"
        switch call.function.name {
        case "replace_in_file": return "Edit \(path)"
        case "create_file": return "Create \(path)"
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

    /// Everything the user is approving. Unlike a summary, nothing is left out.
    static func approvalDetail(of call: APIToolCall) -> String {
        let arguments = object(call.function.arguments)
        switch call.function.name {
        case "run_command":
            let words = [string(arguments["command"]) ?? ""] + stringArray(arguments["arguments"])
            return "Run: " + words.map(shellQuoted).joined(separator: " ")
        case "call_mcp_tool":
            let connector = string(arguments["server_id"]) ?? "unknown connector"
            let input = arguments["arguments"].flatMap { try? JSONEncoder().encode($0) }
                .map { String(decoding: $0, as: UTF8.self) } ?? "no input"
            return visible("\(summary(of: call)) on \(connector) with \(input)")
        default:
            return visible(summary(of: call))
        }
    }

    private static func shellQuoted(_ word: String) -> String {
        let shown = visible(word)
        let isPlain = shown.range(
            of: #"^[A-Za-z0-9_@%+=:,./-]+$"#,
            options: .regularExpression
        ) != nil
        return isPlain ? shown : "'" + shown.replacingOccurrences(of: "'", with: #"'\''"#) + "'"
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
        case "replace_in_file", "create_file", "delete_file":
            return [("File", path ?? "Unknown")]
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

    static func execute(_ call: APIToolCall, workspaceRoot: String) async throws -> CodingToolResult {
        try await Task.detached(priority: .userInitiated) {
            try executeSynchronously(call, workspaceRoot: workspaceRoot)
        }.value
    }

    private static func executeSynchronously(
        _ call: APIToolCall,
        workspaceRoot: String
    ) throws -> CodingToolResult {
        let root = URL(fileURLWithPath: workspaceRoot, isDirectory: true)
            .standardizedFileURL.resolvingSymlinksInPath()
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: root.path, isDirectory: &isDirectory),
              isDirectory.boolValue else {
            throw CodingWorkspaceError.pathNotFound(workspaceRoot)
        }
        let arguments = object(call.function.arguments)
        let content: String
        let changedPath: String?
        let changePatch: String?
        switch call.function.name {
        case "list_files":
            content = try listFiles(
                root: root,
                path: string(arguments["path"]),
                limit: boundedInt(arguments["limit"], default: 200, range: 1 ... 500)
            )
            changedPath = nil
            changePatch = nil
        case "read_file":
            let path = try requiredString(arguments, "path")
            content = try readFile(
                root: root,
                path: path,
                startLine: boundedInt(arguments["start_line"], default: 1, range: 1 ... 1_000_000),
                endLine: boundedInt(arguments["end_line"], default: 120, range: 1 ... 1_000_000)
            )
            changedPath = nil
            changePatch = nil
        case "search_code":
            content = try searchCode(
                root: root,
                query: requiredString(arguments, "query"),
                path: string(arguments["path"]),
                limit: boundedInt(arguments["limit"], default: 50, range: 1 ... 100)
            )
            changedPath = nil
            changePatch = nil
        case "replace_in_file":
            let path = try requiredString(arguments, "path")
            let oldText = try requiredString(arguments, "old_text", allowEmpty: false)
            let newText = try requiredString(arguments, "new_text", allowEmpty: true)
            let file = try safeURL(root: root, relativePath: path, mustExist: true)
            let before = try textFile(file, displayPath: path)
            content = try replaceInFile(
                root: root,
                path: path,
                oldText: oldText,
                newText: newText
            )
            changedPath = path
            changePatch = patch(path: path, before: before, after: before.replacingOccurrences(of: oldText, with: newText), created: false)
        case "create_file":
            let path = try requiredString(arguments, "path")
            let newContent = try requiredString(arguments, "content", allowEmpty: true)
            content = try createFile(
                root: root,
                path: path,
                content: newContent
            )
            changedPath = path
            changePatch = patch(path: path, before: "", after: newContent, created: true)
        case "delete_file":
            let path = try requiredString(arguments, "path")
            let previous = try deleteFile(root: root, path: path)
            content = json(["status": "deleted", "path": path])
            changedPath = path
            changePatch = deletionPatch(path: path, content: previous)
        case "git_diff":
            content = try gitDiff(root: root, path: string(arguments["path"]))
            changedPath = nil
            changePatch = nil
        case "run_command":
            content = try runCommand(
                root: root,
                command: requiredString(arguments, "command"),
                arguments: stringArray(arguments["arguments"]),
                timeout: boundedInt(arguments["timeout_seconds"], default: 30, range: 1 ... 120)
            )
            changedPath = ""
            changePatch = nil
        default:
            throw CodingWorkspaceError.invalidArguments(
                "Unknown coding tool: \(call.function.name)"
            )
        }
        return CodingToolResult(
            callID: call.id,
            name: call.function.name,
            content: content,
            changedPath: changedPath,
            changePatch: changePatch
        )
    }

    private static func patch(
        path: String,
        before: String,
        after: String,
        created: Bool
    ) -> String {
        // Diff the complete file so review shows actual line numbers and surrounding code.
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            let original = directory.appendingPathComponent("before")
            let updated = directory.appendingPathComponent("after")
            let output = directory.appendingPathComponent("diff")
            try before.write(to: original, atomically: true, encoding: .utf8)
            try after.write(to: updated, atomically: true, encoding: .utf8)
            FileManager.default.createFile(atPath: output.path, contents: nil)
            let handle = try FileHandle(forWritingTo: output)
            defer { try? handle.close() }
            let process = Process()
            process.executableURL = URL(fileURLWithPath: "/usr/bin/diff")
            process.arguments = ["-u", "--label", created ? "/dev/null" : "a/\(path)", "--label", "b/\(path)", original.path, updated.path]
            process.standardOutput = handle
            process.standardError = FileHandle.nullDevice
            try process.run()
            process.waitUntilExit()
            if process.terminationStatus <= 1 {
                return String(try String(contentsOf: output, encoding: .utf8).prefix(24_000))
            }
        } catch {
            // Preserve an edit preview if the system diff utility cannot run.
        }
        var lines = [
            "--- \(created ? "/dev/null" : "a/\(path)")",
            "+++ b/\(path)",
            "@@ changed block @@",
        ]
        let beforeLines = before.components(separatedBy: .newlines)
        let afterLines = after.components(separatedBy: .newlines)
        lines.append(contentsOf: beforeLines.prefix(200).map { "-\($0)" })
        lines.append(contentsOf: afterLines.prefix(200).map { "+\($0)" })
        if beforeLines.count > 200 || afterLines.count > 200 {
            lines.append("... patch preview truncated ...")
        }
        return String(lines.joined(separator: "\n").prefix(24_000))
    }

    private static func deletionPatch(path: String, content: String) -> String {
        var lines = ["--- a/\(path)", "+++ /dev/null", "@@ deleted file @@"]
        let contentLines = content.components(separatedBy: .newlines)
        lines.append(contentsOf: contentLines.prefix(400).map { "-\($0)" })
        if contentLines.count > 400 { lines.append("... patch preview truncated ...") }
        return String(lines.joined(separator: "\n").prefix(24_000))
    }

    private static func listFiles(
        root: URL,
        path: String?,
        limit: Int
    ) throws -> String {
        let start = try safeURL(root: root, relativePath: path ?? "", mustExist: true)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: start.path, isDirectory: &isDirectory) else {
            throw CodingWorkspaceError.pathNotFound(path ?? ".")
        }
        if !isDirectory.boolValue {
            return json(["files": [relativePath(start, root: root)], "truncated": false])
        }
        let keys: [URLResourceKey] = [.isDirectoryKey, .isRegularFileKey, .isSymbolicLinkKey]
        guard let enumerator = FileManager.default.enumerator(
            at: start,
            includingPropertiesForKeys: keys,
            options: [.skipsHiddenFiles, .skipsPackageDescendants]
        ) else {
            return json(["files": [], "truncated": false])
        }
        var files: [String] = []
        var truncated = false
        for case let file as URL in enumerator {
            let values = try? file.resourceValues(forKeys: Set(keys))
            if values?.isDirectory == true, ignoredDirectory(file.lastPathComponent) {
                enumerator.skipDescendants()
                continue
            }
            if values?.isSymbolicLink == true || values?.isRegularFile != true { continue }
            files.append(relativePath(file, root: root))
            if files.count >= limit {
                truncated = true
                break
            }
        }
        return json(["files": files.sorted(), "truncated": truncated])
    }

    private static func readFile(
        root: URL,
        path: String,
        startLine: Int,
        endLine: Int
    ) throws -> String {
        let file = try safeURL(root: root, relativePath: path, mustExist: true)
        let text = try textFile(file, displayPath: path)
        let lines = text.components(separatedBy: .newlines)
        let start = min(max(1, startLine), max(1, lines.count))
        let requestedEnd = max(start, endLine)
        let end = min(lines.count, min(requestedEnd, start + 399))
        let numbered = (start ... end).map { "\($0):\(lines[$0 - 1])" }
        return json([
            "path": path,
            "start_line": start,
            "end_line": end,
            "total_lines": lines.count,
            "content": numbered.joined(separator: "\n"),
            "truncated": end < requestedEnd || end < lines.count,
        ])
    }

    private static func searchCode(
        root: URL,
        query: String,
        path: String?,
        limit: Int
    ) throws -> String {
        guard !query.isEmpty, query.count <= 500 else {
            throw CodingWorkspaceError.invalidArguments("query must contain 1 to 500 characters")
        }
        let start = try safeURL(root: root, relativePath: path ?? "", mustExist: true)
        let files = try candidateFiles(at: start)
        var matches: [[String: Any]] = []
        var truncated = false
        for file in files {
            guard let text = try? textFile(file, displayPath: relativePath(file, root: root)) else {
                continue
            }
            for (index, line) in text.components(separatedBy: .newlines).enumerated()
            where line.localizedCaseInsensitiveContains(query) {
                matches.append([
                    "path": relativePath(file, root: root),
                    "line": index + 1,
                    "text": String(line.prefix(1_000)),
                ])
                if matches.count >= limit {
                    truncated = true
                    break
                }
            }
            if truncated { break }
        }
        return json(["query": query, "matches": matches, "truncated": truncated])
    }

    private static func replaceInFile(
        root: URL,
        path: String,
        oldText: String,
        newText: String
    ) throws -> String {
        let file = try safeURL(root: root, relativePath: path, mustExist: true)
        let text = try textFile(file, displayPath: path)
        let count = text.components(separatedBy: oldText).count - 1
        guard count == 1 else { throw CodingWorkspaceError.ambiguousReplacement(count) }
        let updated = text.replacingOccurrences(of: oldText, with: newText)
        try Data(updated.utf8).write(to: file, options: .atomic)
        return json(["status": "updated", "path": path, "replacements": 1])
    }

    private static func createFile(root: URL, path: String, content: String) throws -> String {
        let file = try safeURL(root: root, relativePath: path, mustExist: false)
        guard !FileManager.default.fileExists(atPath: file.path) else {
            throw CodingWorkspaceError.fileAlreadyExists(path)
        }
        let parent = file.deletingLastPathComponent().resolvingSymlinksInPath()
        guard contains(parent, root: root) else { throw CodingWorkspaceError.pathOutsideWorkspace }
        try FileManager.default.createDirectory(
            at: parent,
            withIntermediateDirectories: true
        )
        try Data(content.utf8).write(to: file, options: .atomic)
        return json(["status": "created", "path": path, "bytes": content.utf8.count])
    }

    private static func deleteFile(root: URL, path: String) throws -> String {
        let file = try safeURL(root: root, relativePath: path, mustExist: true)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: file.path, isDirectory: &isDirectory),
              !isDirectory.boolValue else {
            throw CodingWorkspaceError.invalidArguments("delete_file only accepts files")
        }
        let previous = try textFile(file, displayPath: path)
        try FileManager.default.removeItem(at: file)
        return previous
    }

    private static func gitDiff(root: URL, path: String?) throws -> String {
        var arguments = ["diff", "--no-ext-diff", "--"]
        if let path, !path.isEmpty {
            _ = try safeURL(root: root, relativePath: path, mustExist: false)
            arguments.append(path)
        }
        return try runCommand(root: root, command: "git", arguments: arguments, timeout: 30)
    }

    private static func runCommand(
        root: URL,
        command: String,
        arguments: [String],
        timeout: Int
    ) throws -> String {
        guard command.range(of: #"^[A-Za-z0-9][A-Za-z0-9._+-]{0,63}$"#, options: .regularExpression) != nil else {
            throw CodingWorkspaceError.invalidArguments("command must be an executable name without a path")
        }
        let blocked = Set([
            "bash", "curl", "env", "fish", "launchctl", "open", "osascript", "rm",
            "scp", "security", "sh", "ssh", "sudo", "zsh",
        ])
        guard !blocked.contains(command.lowercased()) else {
            throw CodingWorkspaceError.invalidArguments("\(command) is not available to repository tools")
        }
        guard arguments.count <= 128,
              arguments.allSatisfy({ !$0.contains("\0") && $0.utf8.count <= 8_192 }) else {
            throw CodingWorkspaceError.invalidArguments("command arguments are too large")
        }

        let temporary = FileManager.default.temporaryDirectory
            .appendingPathComponent("machboost-command-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: temporary, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: temporary) }
        let stdoutURL = temporary.appendingPathComponent("stdout")
        let stderrURL = temporary.appendingPathComponent("stderr")
        FileManager.default.createFile(atPath: stdoutURL.path, contents: nil)
        FileManager.default.createFile(atPath: stderrURL.path, contents: nil)
        let stdout = try FileHandle(forWritingTo: stdoutURL)
        let stderr = try FileHandle(forWritingTo: stderrURL)
        defer {
            try? stdout.close()
            try? stderr.close()
        }

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = [command] + arguments
        process.currentDirectoryURL = root
        process.environment = commandEnvironment()
        process.standardOutput = stdout
        process.standardError = stderr
        try process.run()
        let deadline = Date().addingTimeInterval(TimeInterval(timeout))
        while process.isRunning, Date() < deadline {
            Thread.sleep(forTimeInterval: 0.025)
        }
        if process.isRunning {
            process.terminate()
            process.waitUntilExit()
            throw CodingWorkspaceError.commandTimedOut(timeout)
        }
        process.waitUntilExit()
        try? stdout.synchronize()
        try? stderr.synchronize()
        let output = boundedCommandOutput(stdoutURL: stdoutURL, stderrURL: stderrURL)
        guard process.terminationStatus == 0 else {
            throw CodingWorkspaceError.commandFailed(Int(process.terminationStatus), output)
        }
        return json([
            "status": "completed",
            "command": command,
            "exit_code": Int(process.terminationStatus),
            "output": output.isEmpty ? "Command completed with no output." : output,
        ])
    }

    private static func boundedCommandOutput(stdoutURL: URL, stderrURL: URL) -> String {
        [stdoutURL, stderrURL]
            .map { (try? Data(contentsOf: $0)) ?? Data() }
            .filter { !$0.isEmpty }
            .map(boundedOutput)
            .joined(separator: "\n")
    }

    /// Keeps both ends of long output; test failures are usually at the bottom.
    static func boundedOutput(_ data: Data) -> String {
        let half = 20_000
        guard data.count > half * 2 else { return String(decoding: data, as: UTF8.self) }
        return String(decoding: data.prefix(half), as: UTF8.self)
            + "\n... \(data.count - half * 2) bytes truncated ...\n"
            + String(decoding: data.suffix(half), as: UTF8.self)
    }

    private static func commandEnvironment() -> [String: String] {
        let inherited = ProcessInfo.processInfo.environment
        return [
            "HOME": inherited["HOME"] ?? NSHomeDirectory(),
            "LANG": inherited["LANG"] ?? "en_US.UTF-8",
            "LC_ALL": inherited["LC_ALL"] ?? "en_US.UTF-8",
            "PATH": inherited["PATH"] ?? "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
            "TMPDIR": inherited["TMPDIR"] ?? NSTemporaryDirectory(),
        ]
    }

    private static func candidateFiles(at start: URL) throws -> [URL] {
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: start.path, isDirectory: &isDirectory) else {
            throw CodingWorkspaceError.pathNotFound(start.path)
        }
        if !isDirectory.boolValue { return [start] }
        let keys: [URLResourceKey] = [.isDirectoryKey, .isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey]
        guard let enumerator = FileManager.default.enumerator(
            at: start,
            includingPropertiesForKeys: keys,
            options: [.skipsHiddenFiles, .skipsPackageDescendants]
        ) else { return [] }
        var files: [URL] = []
        for case let file as URL in enumerator {
            let values = try? file.resourceValues(forKeys: Set(keys))
            if values?.isDirectory == true, ignoredDirectory(file.lastPathComponent) {
                enumerator.skipDescendants()
                continue
            }
            guard values?.isSymbolicLink != true,
                  values?.isRegularFile == true,
                  (values?.fileSize ?? 0) <= 1_000_000 else { continue }
            files.append(file)
            if files.count >= 5_000 { break }
        }
        return files.sorted { $0.path < $1.path }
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

    private static func textFile(_ url: URL, displayPath: String) throws -> String {
        let data = try Data(contentsOf: url, options: [.mappedIfSafe])
        guard data.count <= 1_000_000, !data.contains(0), let text = String(data: data, encoding: .utf8) else {
            throw CodingWorkspaceError.unsupportedFile(displayPath)
        }
        return text
    }

    private static func relativePath(_ file: URL, root: URL) -> String {
        String(file.path.dropFirst(min(file.path.count, root.path.count + 1)))
    }

    private static func ignoredDirectory(_ name: String) -> Bool {
        [".git", ".build", ".cache", ".venv", "build", "dist", "node_modules", "Pods"]
            .contains(name)
    }

    private static func requiredString(
        _ values: [String: JSONValue],
        _ key: String,
        allowEmpty: Bool = false
    ) throws -> String {
        guard let value = string(values[key]), allowEmpty || !value.isEmpty else {
            throw CodingWorkspaceError.invalidArguments("\(key) is required")
        }
        guard value.utf8.count <= 1_000_000 else {
            throw CodingWorkspaceError.invalidArguments("\(key) is too large")
        }
        return value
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

    private static func boundedInt(
        _ value: JSONValue?,
        default defaultValue: Int,
        range: ClosedRange<Int>
    ) -> Int {
        let raw: Int
        if case let .number(number) = value { raw = Int(number) } else { raw = defaultValue }
        return min(range.upperBound, max(range.lowerBound, raw))
    }

    private static func definition(
        name: String,
        description: String,
        properties: [String: JSONValue],
        required: [String] = []
    ) -> APIToolDefinition {
        APIToolDefinition(
            function: .init(
                name: name,
                description: description,
                parameters: .object([
                    "type": .string("object"),
                    "properties": .object(properties),
                    "required": .array(required.map(JSONValue.string)),
                    "additionalProperties": .boolean(false),
                ])
            )
        )
    }

    private static func stringProperty(_ description: String) -> JSONValue {
        .object(["type": .string("string"), "description": .string(description)])
    }

    private static func numberProperty(_ description: String) -> JSONValue {
        .object(["type": .string("integer"), "description": .string(description)])
    }

    private static func stringArrayProperty(_ description: String) -> JSONValue {
        .object([
            "type": .string("array"),
            "description": .string(description),
            "items": .object(["type": .string("string")]),
        ])
    }

    private static func json(_ object: Any) -> String {
        guard JSONSerialization.isValidJSONObject(object),
              let data = try? JSONSerialization.data(
                  withJSONObject: object,
                  options: [.sortedKeys, .withoutEscapingSlashes]
              )
        else { return #"{"error":"tool result could not be encoded"}"# }
        return String(decoding: data, as: UTF8.self)
    }
}
