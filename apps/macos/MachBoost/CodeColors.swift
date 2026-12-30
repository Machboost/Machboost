import SwiftUI

/// Colors for code: enough to tell words, text, numbers and comments apart in any language.
enum CodeColors {
    enum Kind: Equatable { case keyword, string, number, comment }

    /// Longer code stays plain, so that a reply being written never waits for its colors.
    private static let maximumLength = 20_000

    private static let hashComments: Set<String> = [
        "python", "py", "ruby", "rb", "bash", "sh", "zsh", "shell", "yaml", "yml", "toml", "r", "perl", "make", "makefile", "dockerfile",
    ]
    private static let plain: Set<String> = ["text", "txt", "plaintext", "output", "markdown", "md", "diff"]
    private static let keywords: Set<String> = [
        "and", "as", "async", "await", "break", "case", "catch", "class", "const", "continue", "def", "default", "defer", "del", "do", "done",
        "elif", "else", "enum", "except", "export", "extends", "extension", "false", "False", "fi", "final", "finally", "fn", "for", "from",
        "func", "function", "global", "guard", "if", "impl", "implements", "import", "in", "init", "interface", "internal", "is", "lambda",
        "let", "match", "mod", "module", "mut", "new", "nil", "None", "not", "null", "or", "package", "pass", "private", "protocol", "pub",
        "public", "raise", "return", "self", "Self", "static", "struct", "super", "switch", "then", "this", "throw", "throws", "trait", "true",
        "True", "try", "type", "typeof", "undefined", "use", "using", "var", "void", "where", "while", "with", "yield",
        "SELECT", "FROM", "WHERE", "INSERT", "INTO", "UPDATE", "DELETE", "JOIN", "ON", "GROUP", "ORDER", "BY", "LIMIT", "CREATE", "TABLE",
        "AND", "OR", "NOT", "NULL", "VALUES", "SET", "AS",
    ]

    static func spans(_ code: String, language: String) -> [(range: Range<String.Index>, kind: Kind)] {
        let language = language.lowercased()
        guard code.utf8.count <= maximumLength, !plain.contains(language) else { return [] }
        let usesHash = hashComments.contains(language)
        let usesDashes = language == "sql" || language == "lua"
        var spans: [(Range<String.Index>, Kind)] = []
        var index = code.startIndex

        func rest(startsWith text: String) -> Bool { code[index...].hasPrefix(text) }
        func end(of text: String, after start: String.Index) -> String.Index {
            code.range(of: text, range: start ..< code.endIndex)?.upperBound ?? code.endIndex
        }
        func lineEnd() -> String.Index { code[index...].firstIndex(where: \.isNewline) ?? code.endIndex }

        while index < code.endIndex {
            let character = code[index]
            var next = code.index(after: index)
            if usesHash ? character == "#" : usesDashes ? rest(startsWith: "--") : rest(startsWith: "//") {
                next = lineEnd()
                spans.append((index ..< next, .comment))
            } else if !usesHash, rest(startsWith: "/*") {
                next = end(of: "*/", after: next)
                spans.append((index ..< next, .comment))
            } else if rest(startsWith: "\"\"\"") || rest(startsWith: "'''") {
                let quote = String(code[index...].prefix(3))
                next = end(of: quote, after: code.index(index, offsetBy: 3))
                spans.append((index ..< next, .string))
            } else if character == "\"" || character == "'" || character == "`" {
                while next < code.endIndex, code[next] != character, character == "`" || !code[next].isNewline {
                    if code[next] == "\\", code.index(after: next) < code.endIndex { next = code.index(after: next) }
                    next = code.index(after: next)
                }
                if next < code.endIndex, code[next] == character { next = code.index(after: next) }
                spans.append((index ..< next, .string))
            } else if character.isLetter || character == "_" {
                next = code[index...].firstIndex { !($0.isLetter || $0.isNumber || $0 == "_") } ?? code.endIndex
                if keywords.contains(String(code[index ..< next])) { spans.append((index ..< next, .keyword)) }
            } else if character.isNumber {
                next = code[index...].firstIndex { !($0.isLetter || $0.isNumber || $0 == "." || $0 == "_") } ?? code.endIndex
                spans.append((index ..< next, .number))
            }
            index = next
        }
        return spans.map { (range: $0.0, kind: $0.1) }
    }

    static func colored(_ code: String, language: String) -> AttributedString {
        var text = AttributedString(code)
        for span in spans(code, language: language) {
            guard let range = Range(span.range, in: text) else { continue }
            text[range].foregroundColor = color(span.kind)
        }
        return text
    }

    private static func color(_ kind: Kind) -> Color {
        switch kind {
        case .keyword: AppStyle.adaptive(light: 0xA0317F, dark: 0xF08BC4)
        case .string: AppStyle.adaptive(light: 0x1B7A3D, dark: 0x8FD9A0)
        case .number: AppStyle.adaptive(light: 0x2A5DB0, dark: 0x8FBBF5)
        case .comment: AppStyle.inkFaint
        }
    }
}
