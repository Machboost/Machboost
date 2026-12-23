import Foundation

/// Speech on the server of this Mac.
public protocol MachBoostSpeechAPI: Sendable {
    func transcribe(wav: Data) async throws -> String
}

extension MachBoostAPI: MachBoostSpeechAPI {
    public func transcribe(wav: Data) async throws -> String {
        struct Response: Decodable { let text: String }
        let boundary = "machboost-\(UUID().uuidString)"
        var body = Data("--\(boundary)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\n\r\n".utf8)
        body.append(wav)
        body.append(Data("\r\n--\(boundary)--\r\n".utf8))
        let response: Response = try await upload(
            "/v1/audio/transcriptions", body: body, contentType: "multipart/form-data; boundary=\(boundary)"
        )
        return response.text
    }
}
