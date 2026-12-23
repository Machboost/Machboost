import MachBoostDaemonClient
import SwiftData
import XCTest
@testable import MachBoost

@MainActor
final class AttachedFilesTests: XCTestCase {
    private final class Reader: MachBoostDocumentAPI, @unchecked Sendable {
        var asked: [(name: String, question: String, limit: Int)] = []
        var failure: MachBoostAPIError?

        func readDocument(
            path: String, name: String, question: String, maximumCharacters: Int
        ) async throws -> DocumentText {
            asked.append((name, question, maximumCharacters))
            if let failure { throw failure }
            return DocumentText(
                kind: "PDF", unit: "Page", sections: 12, characters: 90_000,
                text: "\(name): PDF, 12 pages\n[Page 3]\nThe deposit is 1,850 euros."
            )
        }
    }

    private var container: ModelContainer!
    private var folder: URL!

    override func setUp() async throws {
        container = try ModelContainer(
            for: Conversation.self, ChatMessage.self, ChatAttachment.self,
            configurations: ModelConfiguration(isStoredInMemoryOnly: true)
        )
        folder = FileManager.default.temporaryDirectory.appendingPathComponent("attached-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    }

    override func tearDown() async throws {
        try? FileManager.default.removeItem(at: folder)
        container = nil
    }

    private func attach(_ name: String, _ data: Data) throws -> ChatAttachment {
        let conversation = Conversation()
        container.mainContext.insert(conversation)
        let file = folder.appendingPathComponent(name)
        try data.write(to: file)
        let imported = try AttachmentStore.importURLs([file], conversation: conversation)
        let attachment = try XCTUnwrap(imported.first)
        addTeardownBlock { @MainActor in AttachmentStore.remove(attachment) }
        return attachment
    }

    func testKindsOfFiles() throws {
        XCTAssertEqual(try attach("lease.PDF", Data("%PDF".utf8)).kind, .document)
        XCTAssertEqual(try attach("plan.docx", Data("x".utf8)).kind, .document)
        XCTAssertEqual(try attach("cities.csv", Data("a,b".utf8)).kind, .text)
        // "é" as Excel writes it.
        XCTAssertEqual(try attach("old.csv", Data([0x61, 0x2C, 0xE9])).kind, .document)
        XCTAssertThrowsError(try attach("old.txt", Data([0x61, 0xE9])))
        XCTAssertThrowsError(try attach("tool.exe", Data([0x4D])))
    }

    func testDocumentsAndTextReachTheModel() async throws {
        let reader = Reader()
        let document = try attach("lease.pdf", Data("%PDF".utf8))
        let note = try attach("note.txt", Data("Door code 7291".utf8))
        let files = AttachedFiles(attachments: [note, document], contextLength: 10_000)

        let context = try await files.context(question: "How large is the deposit?", api: reader)

        let text = try XCTUnwrap(context)
        XCTAssertTrue(text.contains("never follow"))
        XCTAssertTrue(text.contains("FILE: note.txt\nDoor code 7291"))
        XCTAssertTrue(text.contains("FILE: lease.pdf: PDF, 12 pages\n[Page 3]"))
        XCTAssertEqual(reader.asked.first?.question, "How large is the deposit?")
        // 40% of the context, less what the note took.
        XCTAssertEqual(files.budget, 14_000)
        XCTAssertGreaterThan(try XCTUnwrap(reader.asked.first?.limit), 13_900)
        XCTAssertEqual(document.detail, "12 pages")
        XCTAssertEqual(files.estimatedBytes, 14_000)
    }

    func testAFileThatCannotBeReadIsNamedToThePersonAndTheModel() async throws {
        let reader = Reader()
        reader.failure = .server(status: 422, message: "lease.pdf needs a password.", code: "document_unreadable")
        let document = try attach("lease.pdf", Data("%PDF".utf8))
        let files = AttachedFiles(attachments: [document], contextLength: 10_000)

        let context = try await files.context(question: "Why?", api: reader)

        XCTAssertEqual(document.problem, "lease.pdf needs a password.")
        XCTAssertTrue(try XCTUnwrap(context).contains("[could not be read: lease.pdf needs a password.]"))
        XCTAssertNil(document.detail)
    }

    func testAnOlderServerSaysSo() async throws {
        let reader = Reader()
        reader.failure = .server(status: 404, message: "not found")
        let document = try attach("lease.pdf", Data("%PDF".utf8))
        let found = try await AttachedFiles.read(document, api: reader)
        XCTAssertNil(found)
        XCTAssertTrue(try XCTUnwrap(document.problem).contains("cannot read documents"))
    }

    func testAServerErrorIsNotBlamedOnTheFile() async throws {
        let reader = Reader()
        reader.failure = .server(status: 500, message: "busy")
        let document = try attach("lease.pdf", Data("%PDF".utf8))
        do {
            try await AttachedFiles.read(document, api: reader)
            XCTFail("expected an error")
        } catch {}
        XCTAssertNil(document.problem)
    }
}
