import XCTest

@testable import MachBoost

final class MarkdownBlockTests: XCTestCase {
    func testTablesKeepTheShapeOfTheirHeader() {
        let source = """
        Results:
        | Engine | tok/s |
        |:--|--:|
        | MachBoost | 131 |
        | a \\| b | 2 | extra |
        | short |
        After.
        """
        XCTAssertEqual(MarkdownBlock.parse(source), [
            .paragraph("Results:"),
            .table(header: ["Engine", "tok/s"], rows: [["MachBoost", "131"], ["a | b", "2"], ["short", ""]]),
            .paragraph("After."),
        ])
    }

    func testABarInASentenceIsNotATable() {
        XCTAssertEqual(MarkdownBlock.parse("Use a | b\nor c"), [.paragraph("Use a | b or c")])
    }

    func testListsNest() {
        let source = "1. One\n   - Inner\n     - Deeper\n   - Inner again\n2. Two\n\n- Fresh"
        XCTAssertEqual(MarkdownBlock.parse(source), [
            .numbered(depth: 0, marker: "1.", text: "One"),
            .bullet(depth: 1, text: "Inner"),
            .bullet(depth: 2, text: "Deeper"),
            .bullet(depth: 1, text: "Inner again"),
            .numbered(depth: 0, marker: "2.", text: "Two"),
            .bullet(depth: 0, text: "Fresh"),
        ])
    }

    func testCodeInsideAListLosesTheIndentOfTheList() {
        let source = "- Run:\n  ```sh\n  cd app\n    ls\n  ```\nDone"
        XCTAssertEqual(MarkdownBlock.parse(source), [
            .bullet(depth: 0, text: "Run:"), .code(language: "sh", code: "cd app\n  ls"), .paragraph("Done"),
        ])
    }

    func testCodeThatIsStillBeingWrittenShows() {
        XCTAssertEqual(MarkdownBlock.parse("```py\nx = 1"), [.code(language: "py", code: "x = 1")])
    }

    func testARuleIsNotAnEmptyList() {
        XCTAssertEqual(MarkdownBlock.parse("One\n\n---\n\n**Bold** start"), [.paragraph("One"), .rule, .paragraph("**Bold** start")])
    }

    // MARK: Code

    private func kinds(_ code: String, _ language: String) -> [String] {
        CodeColors.spans(code, language: language).map { "\($0.kind): \(code[$0.range])" }
    }

    func testCodeIsToldApart() {
        XCTAssertEqual(kinds("let x = 42 // the # answer", "swift"), ["keyword: let", "number: 42", "comment: // the # answer"])
        XCTAssertEqual(kinds("if a == 'it\\'s': # yes // no", "python"), ["keyword: if", "string: 'it\\'s'", "comment: # yes // no"])
        XCTAssertEqual(kinds("\"\"\"\nmany\n\"\"\" for", "py"), ["string: \"\"\"\nmany\n\"\"\"", "keyword: for"])
    }

    func testUnfinishedCodeAndPlainTextAreSafe() {
        XCTAssertEqual(kinds("say(\"half", "js"), ["string: \"half"])
        XCTAssertEqual(kinds("x = \"a\\", "js"), ["string: \"a\\"])
        XCTAssertEqual(kinds("/* open", "c"), ["comment: /* open"])
        XCTAssertEqual(kinds("for you", "text"), [])
        XCTAssertEqual(kinds("", "swift"), [])
    }

    func testVeryLongCodeStaysPlain() {
        XCTAssertEqual(kinds(String(repeating: "let a = 1\n", count: 4_000), "swift").count, 0)
    }
}
