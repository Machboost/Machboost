import MachBoostDaemonClient
import MachBoostPersistence
import SwiftUI
import XCTest

@testable import MachBoost

/// The parts around a conversation: moving between them, finding them, and keeping them going.
@MainActor
final class ConversationShellTests: XCTestCase {
    // MARK: Going back and forward

    func testGoingBackAndForwardKeepsThePlacesInBetween() {
        var history = NavigationHistory<Int>()
        for place in [1, 2, 2, 3] { history.visit(place) }
        XCTAssertEqual(history.back { _ in true }, 2)
        history.visit(2) // Opening the place it went back to is not a new visit.
        XCTAssertTrue(history.canGoForward)
        XCTAssertEqual(history.forward { _ in true }, 3)
        XCTAssertFalse(history.canGoForward)
    }

    func testGoingSomewhereNewForgetsWhatWasAhead() {
        var history = NavigationHistory<Int>()
        for place in [1, 2, 3] { history.visit(place) }
        _ = history.back { _ in true }
        history.visit(9)
        XCTAssertFalse(history.canGoForward)
        XCTAssertEqual(history.back { _ in true }, 2)
    }

    func testDeletedPlacesAreSkipped() {
        var history = NavigationHistory<Int>()
        for place in [1, 2, 3] { history.visit(place) }
        XCTAssertEqual(history.back { $0 != 2 }, 1)
        XCTAssertNil(history.back { _ in true })
    }

    // MARK: Chats at work

    func testAChatThatFinishesOutOfSightIsMarked() {
        let sessions = ChatSessions(), one = UUID(), other = UUID()
        sessions.show(one)
        sessions.setWorking(true, chat: one)
        sessions.show(other)
        XCTAssertEqual(sessions.working, [one])
        sessions.setWorking(false, chat: one)
        XCTAssertEqual(sessions.unseen, [one])
        sessions.show(one)
        XCTAssertTrue(sessions.unseen.isEmpty)
    }

    func testAChatThatFinishesOnScreenIsNotMarked() {
        let sessions = ChatSessions(), chat = UUID()
        sessions.show(chat)
        sessions.setWorking(true, chat: chat)
        sessions.setWorking(false, chat: chat)
        XCTAssertTrue(sessions.unseen.isEmpty)
        // A chat that never worked has no news either.
        sessions.setWorking(false, chat: UUID())
        XCTAssertTrue(sessions.unseen.isEmpty)
    }

    func testDraftsStayWithTheirChatUntilItIsDeleted() {
        let sessions = ChatSessions(), one = UUID(), other = UUID()
        sessions.keep("half a thought", for: one)
        XCTAssertEqual(sessions.draft(for: one), "half a thought")
        XCTAssertEqual(sessions.draft(for: other), "")
        sessions.forget(one)
        XCTAssertEqual(sessions.draft(for: one), "")
    }

    func testAChatThatIsWritingStopsBeforeItIsDeleted() {
        let sessions = ChatSessions(), chat = UUID()
        XCTAssertTrue(sessions.isReadyToDelete(chat))
        sessions.setWorking(true, chat: chat)
        XCTAssertFalse(sessions.isReadyToDelete(chat))
        XCTAssertEqual(sessions.stopping, [chat])
        sessions.setWorking(false, chat: chat)
        XCTAssertTrue(sessions.isReadyToDelete(chat))
        sessions.forget(chat)
        XCTAssertTrue(sessions.stopping.isEmpty)
    }

    // MARK: Finding things

    private func item(_ title: String, _ section: PaletteItem.Section = .chats, detail: String = "") -> PaletteItem {
        PaletteItem(id: title, section: section, title: title, detail: detail, symbol: "circle") {}
    }

    func testTheBestAnswerComesFirst() {
        let items = ["Fix a renewal", "Weekly news", "New chat", "Nice chimes"].map { item($0) }
        XCTAssertEqual(PaletteSearch.results(items, "new").first?.items.map(\.title), ["New chat", "Weekly news", "Fix a renewal"])
        XCTAssertEqual(PaletteSearch.results(items, "nch").first?.items.map(\.title), ["New chat", "Nice chimes"])
        XCTAssertTrue(PaletteSearch.results(items, "zebra").isEmpty)
    }

    func testEachSectionIsShortAndKeepsItsOrder() {
        let items = (0 ..< 20).map { item("Chat \($0)") } + [item("Models", .pages)]
        let results = PaletteSearch.results(items, "")
        XCTAssertEqual(results.map(\.section), [.chats, .pages])
        XCTAssertEqual(results[0].items.map(\.title), (0 ..< PaletteSearch.sectionLimit).map { "Chat \($0)" })
    }

    func testCommandsAppearOnlyForASlashAndOneWord() {
        let commands = [
            ComposerCommand(id: "model", title: "Change the model", symbol: "cpu") {},
            ComposerCommand(id: "files", title: "Add files or photos", symbol: "paperclip") {},
        ]
        func ids(_ draft: String) -> [String] { ComposerCommand.matching(draft, in: commands).map(\.id) }
        XCTAssertEqual(ids("/"), ["model", "files"])
        XCTAssertEqual(ids("/mod"), ["model"])
        XCTAssertEqual(ids("/photos"), ["files"])
        XCTAssertEqual(ids("/usr/bin is a folder"), [])
        XCTAssertEqual(ids("and/or"), [])
        XCTAssertEqual(ids(""), [])
    }

    func testChatsGroupUnderTheirFolderWithTheRestLast() {
        let chats = [("a", "w1"), ("b", nil), ("c", "w2"), ("d", "w1"), ("e", "gone")].map { title, folder in
            Conversation(title: title, workspaceID: folder)
        }
        let groups = ChatGroup.folders(chats, names: ["w1": "atlas", "w2": "site"])
        XCTAssertEqual(groups.map(\.title), ["atlas", "site", "No folder"])
        XCTAssertEqual(groups.map { $0.conversations.map(\.title) }, [["a", "d"], ["c"], ["b", "e"]])
    }

    // MARK: Work with tools

    private func activity(_ tool: String) throws -> CodingToolActivity {
        let json = #"{"id":"\#(UUID())","type":"function","function":{"name":"\#(tool)","arguments":{}}}"#
        return CodingToolActivity(call: try JSONDecoder().decode(APIToolCall.self, from: Data(json.utf8)), state: .succeeded)
    }

    func testWorkInARowBecomesOnePartUntilSomethingIsSaid() throws {
        let read = try activity("read_file"), run = try activity("run_command"), edit = try activity("create_file")
        let timeline = [
            AssistantTimelineEntry(kind: .tools, activities: [read]),
            AssistantTimelineEntry(kind: .reasoning, text: "Hm."),
            AssistantTimelineEntry(kind: .content, text: ""),
            AssistantTimelineEntry(kind: .tools, activities: [run]),
            AssistantTimelineEntry(kind: .content, text: "Now the fix."),
            AssistantTimelineEntry(kind: .tools, activities: [edit]),
        ]
        func shape(_ parts: [AnswerPart]) -> [String] {
            parts.map { part in
                switch part {
                case .reasoning: "thinking"
                case let .words(entry): entry.text
                case let .steps(_, activities): activities.map(\.call.function.name).joined(separator: "+")
                }
            }
        }
        XCTAssertEqual(
            shape(AnswerPart.parts(timeline, showsReasoning: false)), ["read_file+run_command", "Now the fix.", "create_file"]
        )
        XCTAssertEqual(
            shape(AnswerPart.parts(timeline, showsReasoning: true)),
            ["read_file", "thinking", "run_command", "Now the fix.", "create_file"]
        )
    }

    func testStepsAreSummedUpInWords() {
        XCTAssertEqual(ToolStepSummary.text(["read_file", "run_command", "read_file"]), "Read 2 files, ran a command")
        XCTAssertEqual(ToolStepSummary.text(["apply_patch", "create_file", "call_mcp_tool"]), "Made 2 edits, used a tool")
    }
}
