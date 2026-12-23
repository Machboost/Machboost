import Foundation
import MachBoostDaemonClient

/// Collects what bots ask for and reports back what happened.
///
/// An action is carried out once. One that comes back because its report was lost gets
/// the same answer again.
@MainActor
final class BotActionLoop<Action: BotAction, Page: Encodable & Equatable & Sendable> {
    typealias Outcome = BotActionOutcome<Page>

    /// The server calls behind the loop.
    struct Source: Sendable {
        let next: @Sendable (BotActionPoll) async throws -> BotActionAssignment<Action>
        let report: @Sendable (BotActionReport<Page>) async throws -> Bool
    }

    private static var pollSeconds: Double { 15 }
    private static var reportAttempts: Int { 4 }
    private static var rememberedActions: Int { 200 }

    private let clientID = UUID().uuidString
    private var working: Set<String> = []
    private var finished: [String: Outcome] = [:]
    private var poll: Task<BotActionAssignment<Action>, Error>?

    /// Tells the server at once that the owner has taken over or handed back.
    func controlChanged() { poll?.cancel() }

    /// Runs until the surrounding task ends.
    func serve(
        source: @MainActor () -> Source?,
        isNeeded: @MainActor () -> Bool,
        heldBots: @MainActor () -> [String],
        perform: @escaping @MainActor (Action) async -> Outcome
    ) async {
        while !Task.isCancelled {
            guard let source = source(), isNeeded() || !working.isEmpty else {
                try? await Task.sleep(for: .seconds(1))
                continue
            }
            let request = BotActionPoll(
                clientID: clientID,
                holding: working.sorted(),
                heldBots: heldBots().sorted(),
                waitSeconds: Self.pollSeconds
            )
            let poll = Task { try await source.next(request) }
            self.poll = poll
            do {
                let assignment = try await withTaskCancellationHandler {
                    try await poll.value
                } onCancel: {
                    poll.cancel()
                }
                if let action = assignment.action { begin(action, source: source, perform: perform) }
                if !assignment.active { try? await Task.sleep(for: .seconds(3)) }
            } catch MachBoostAPIError.server(status: 404, message: _, code: _) {
                // Older servers do not offer this.
                try? await Task.sleep(for: .seconds(30))
            } catch {
                // Cancelled when control changes, so that the server hears about it now.
                if !poll.isCancelled { try? await Task.sleep(for: .seconds(2)) }
            }
        }
        poll?.cancel()
    }

    private func begin(
        _ action: Action, source: Source, perform: @escaping @MainActor (Action) async -> Outcome
    ) {
        guard working.insert(action.id).inserted else { return }
        Task {
            // Sent twice only if the first answer was lost, so it is never done twice.
            let outcome: Outcome
            if let known = finished[action.id] {
                outcome = known
            } else {
                outcome = await perform(action)
            }
            // The owner stepped in first, so the same action comes back later.
            if outcome.status != .held { finished[action.id] = outcome }
            let report = BotActionReport(clientID: clientID, actionID: action.id, outcome: outcome)
            for attempt in 1 ... Self.reportAttempts {
                if (try? await source.report(report)) != nil { break }
                try? await Task.sleep(for: .seconds(attempt))
            }
            working.remove(action.id)
            if finished.count > Self.rememberedActions { finished = finished.filter { working.contains($0.key) } }
        }
    }
}
