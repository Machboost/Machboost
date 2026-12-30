import Foundation

/// A piece of an answer that is laid out on its own.
enum MarkdownBlock: Equatable {
    case paragraph(String)
    case heading(level: Int, text: String)
    /// Depth counts how far a list item is nested, from zero.
    case bullet(depth: Int, text: String)
    case numbered(depth: Int, marker: String, text: String)
    case quote(String)
    case code(language: String, code: String)
    case table(header: [String], rows: [[String]])
    case rule

    static func parse(_ source: String) -> [MarkdownBlock] {
        var blocks: [MarkdownBlock] = []
        var prose: [String] = []
        var code: [String] = []
        var language = ""
        /// How far the opening fence was indented, while inside code.
        var fence: Int?

        func flushCode() {
            blocks.append(.code(language: language, code: code.joined(separator: "\n")))
            code.removeAll(keepingCapacity: true)
        }

        for line in source.components(separatedBy: .newlines) {
            let content = line.drop { $0 == " " || $0 == "\t" }
            if content.hasPrefix("```") {
                if fence != nil {
                    flushCode()
                    fence = nil
                } else {
                    appendProse(prose, to: &blocks)
                    prose.removeAll(keepingCapacity: true)
                    language = content.dropFirst(3).trimmingCharacters(in: .whitespaces)
                    fence = line.count - content.count
                }
            } else if let indent = fence {
                // Code inside a list is indented with it.
                let extra = min(indent, line.prefix { $0 == " " || $0 == "\t" }.count)
                code.append(String(line.dropFirst(extra)))
            } else {
                prose.append(line)
            }
        }
        if fence != nil { flushCode() } else { appendProse(prose, to: &blocks) }
        return blocks.isEmpty ? [.paragraph(source)] : blocks
    }

    private static func appendProse(_ lines: [String], to blocks: inout [MarkdownBlock]) {
        var paragraph: [String] = []
        /// The indents of the list items that are open, outermost first.
        var indents: [Int] = []

        func flushParagraph() {
            let text = paragraph.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
            if !text.isEmpty { blocks.append(.paragraph(text)) }
            paragraph.removeAll(keepingCapacity: true)
        }

        func depth(of indent: Int) -> Int {
            while let last = indents.last, last > indent { indents.removeLast() }
            if indents.last != indent { indents.append(indent) }
            return indents.count - 1
        }

        var index = 0
        while index < lines.count {
            let rawLine = lines[index]
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            let indent = rawLine.prefix { $0 == " " || $0 == "\t" }.reduce(0) { $0 + ($1 == "\t" ? 4 : 1) }
            index += 1
            if line.isEmpty {
                flushParagraph()
                continue
            }
            if line.contains("|"), index < lines.count, isTableRule(lines[index]) {
                flushParagraph()
                let header = cells(line)
                var rows: [[String]] = []
                index += 1
                while index < lines.count, lines[index].contains("|") {
                    let row = cells(lines[index])
                    // Rows can be short or long by mistake; the header decides.
                    rows.append((0 ..< header.count).map { row.indices.contains($0) ? row[$0] : "" })
                    index += 1
                }
                blocks.append(.table(header: header, rows: rows))
                continue
            }
            if let block = heading(line) ?? rule(line) ?? quote(line) {
                flushParagraph()
                indents.removeAll()
                blocks.append(block)
                continue
            }
            if line.hasPrefix("- ") || line.hasPrefix("* ") || line.hasPrefix("+ ") {
                flushParagraph()
                blocks.append(.bullet(depth: depth(of: indent), text: String(line.dropFirst(2))))
                continue
            }
            let pieces = line.split(separator: " ", maxSplits: 1)
            if pieces.count == 2, pieces[0].hasSuffix("."), Int(pieces[0].dropLast()) != nil {
                flushParagraph()
                blocks.append(.numbered(depth: depth(of: indent), marker: String(pieces[0]), text: String(pieces[1])))
                continue
            }
            if indent == 0 { indents.removeAll() }
            paragraph.append(line)
        }
        flushParagraph()
    }

    private static func heading(_ line: String) -> MarkdownBlock? {
        let marks = line.prefix { $0 == "#" }.count
        let rest = line.dropFirst(marks)
        guard (1 ... 6).contains(marks), rest.first == " " else { return nil }
        return .heading(level: marks, text: rest.trimmingCharacters(in: .whitespaces))
    }

    private static func rule(_ line: String) -> MarkdownBlock? {
        let marks = Set(line.filter { $0 != " " })
        return line.count >= 3 && (marks == ["-"] || marks == ["*"] || marks == ["_"]) ? .rule : nil
    }

    private static func quote(_ line: String) -> MarkdownBlock? {
        line.hasPrefix("> ") ? .quote(String(line.dropFirst(2))) : nil
    }

    /// The line of dashes between the header of a table and its rows.
    private static func isTableRule(_ line: String) -> Bool {
        let parts = cells(line)
        return line.contains("|") && !parts.isEmpty && parts.allSatisfy { part in
            part.contains("-") && part.allSatisfy { $0 == "-" || $0 == ":" }
        }
    }

    private static func cells(_ line: String) -> [String] {
        var row = line.trimmingCharacters(in: .whitespaces)
        if row.hasPrefix("|") { row.removeFirst() }
        if row.hasSuffix("|"), !row.hasSuffix("\\|") { row.removeLast() }
        // An escaped bar belongs to the text of its cell.
        return row.replacingOccurrences(of: "\\|", with: "\u{1}")
            .components(separatedBy: "|")
            .map { $0.replacingOccurrences(of: "\u{1}", with: "|").trimmingCharacters(in: .whitespaces) }
    }
}
