import Foundation
import MachBoostDaemonClient
import MachBoostPersistence
import XCTest
@testable import MachBoost

final class PictureStoreTests: XCTestCase {
    private var base: URL!

    override func setUp() {
        base = FileManager.default.temporaryDirectory.appendingPathComponent("pictures-\(UUID().uuidString)")
    }

    override func tearDown() { try? FileManager.default.removeItem(at: base) }

    private func save(_ store: PictureStore, group: String, seed: Int = 1) throws -> ChatPicture {
        try store.save(Data([1, 2, 3]), prompt: "A fox", width: 64, height: 32, seed: seed, group: group)
    }

    func testPicturesMadeAgainStayTogetherInOrder() throws {
        let store = try PictureStore(conversationID: UUID(), base: base)
        let first = try save(store, group: "abc")
        let second = try save(store, group: "abc", seed: 2)
        _ = try save(store, group: "abcd")
        XCTAssertEqual(store.pictures(in: "abc").map(\.seed), [1, 2])
        XCTAssertEqual(try store.data(of: second.id), Data([1, 2, 3]))
        store.delete(first.id)
        XCTAssertEqual(store.pictures(in: "abc").map(\.id), [second.id])
        XCTAssertNotEqual(try save(store, group: "abc").id, second.id)
    }

    func testDeletingAChatDeletesOnlyItsPictures() throws {
        let store = try PictureStore(conversationID: UUID(), base: base)
        let other = try PictureStore(conversationID: UUID(), base: base)
        _ = try save(store, group: "a1")
        _ = try save(other, group: "a1")
        store.deleteAll()
        XCTAssertTrue(store.pictures(in: "a1").isEmpty)
        XCTAssertEqual(other.pictures(in: "a1").count, 1)
    }

    func testStoredNamesCannotLeaveTheFolder() throws {
        let store = try PictureStore(conversationID: UUID(), base: base)
        for name in ["../secret", "a/b", "", "a.b", String(repeating: "a", count: 65)] {
            XCTAssertFalse(PictureStore.isGroup(name))
            XCTAssertThrowsError(try save(store, group: name))
            XCTAssertThrowsError(try store.data(of: "\(name)-1"))
        }
        XCTAssertThrowsError(try store.data(of: "a1-../../x"))
    }
}

@MainActor
final class ChatPictureTests: XCTestCase {
    func testProgressSurvivesAsText() {
        let progress = ChatPictures.progress(ChatPictures.progress(step: 3, steps: 8))
        XCTAssertEqual(progress.step, 3)
        XCTAssertEqual(progress.steps, 8)
        XCTAssertEqual(ChatPictures.progress(nil).steps, 0)
    }

    func testOrdersNameTheShapeAndAskForAStream() throws {
        let order = ImageOrder(requestID: "image-1", prompt: "A fox", shape: .wide, seed: 4)
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(order)) as? [String: Any])
        XCTAssertEqual(json["size"] as? String, "wide")
        XCTAssertEqual(json["seed"] as? Int, 4)
        XCTAssertEqual(json["stream"] as? Bool, true)
    }

    func testServerEventsAreRead() throws {
        func event(_ json: String) throws -> ImageEvent { try JSONDecoder().decode(ImageEvent.self, from: Data(json.utf8)) }
        XCTAssertEqual(try event(#"{"type":"image_generation.progress","step":2,"steps":8}"#).step, 2)
        XCTAssertEqual(try event(#"{"type":"image_generation.completed","b64_json":"AQID","seed":9}"#).data, Data([1, 2, 3]))
        XCTAssertEqual(
            try event(#"{"type":"error","error":{"message":"No","code":"image_refused"}}"#).error?.code, "image_refused"
        )
    }

    func testBotsAreSentThePictureSettingOnlyWhenTheServerKnowsIt() throws {
        func keys(_ draft: BotDraft) throws -> Set<String> {
            let object = try JSONSerialization.jsonObject(with: JSONEncoder().encode(draft)) as? [String: Any]
            return Set(try XCTUnwrap(object).keys)
        }
        XCTAssertFalse(try keys(BotDraft(name: "A")).contains("images"))
        XCTAssertTrue(try keys(BotDraft(name: "A", images: false)).contains("images"))
    }

    func testFileNamesComeFromTheDescription() {
        let item = PictureItem(id: "1", prompt: "A red/fox: in ../snow at night today", width: 1216, height: 832)
        XCTAssertEqual(item.fileName, "A red fox in snow at.png")
        XCTAssertEqual(item.shape, .wide)
        XCTAssertEqual(PictureItem(id: "1", prompt: "…", width: 1, height: 1).fileName, "Picture.png")
    }
}
