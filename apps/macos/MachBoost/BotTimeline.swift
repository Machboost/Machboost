import Foundation
import MachBoostDaemonClient

/// One entry in a bot conversation, in the order it is shown.
enum BotTimelineItem: Identifiable, Equatable {
    case message(BotMessage)
    /// The tools a finished run used, shown above its reply.
    case activity(BotRun)
    /// A run that ended without a reply.
    case problem(BotRun)

    var id: String {
        switch self {
        case let .message(message): "message-\(message.id)"
        case let .activity(run): "activity-\(run.id)"
        case let .problem(run): "problem-\(run.id)"
        }
    }

    /// Combine messages with what is known about the runs behind them. Both lists
    /// may cover different periods, so runs older than the first message are left out.
    static func items(messages: [BotMessage], runs: [BotRun]) -> [BotTimelineItem] {
        let runsByID = Dictionary(runs.map { ($0.id, $0) }) { first, _ in first }
        let answered = Set(messages.filter { $0.role == .bot }.compactMap(\.runID))
        let start = messages.first?.createdAt ?? .infinity
        // A teammate's run answers the bot that asked, which shows up as a message.
        var problems = runs
            .filter { !$0.state.isActive && !answered.contains($0.id) && $0.trigger != "teammate" }
            .filter { endedAt($0) >= start }
            .sorted { endedAt($0) < endedAt($1) }[...]
        var items: [BotTimelineItem] = []
        for message in messages {
            while let problem = problems.first, endedAt(problem) < message.createdAt {
                items.append(.problem(problem))
                problems.removeFirst()
            }
            if message.role == .bot, let run = message.runID.flatMap({ runsByID[$0] }), run.toolCalls > 0 {
                items.append(.activity(run))
            }
            items.append(.message(message))
        }
        return items + problems.map(BotTimelineItem.problem)
    }

    /// Who a teammate message was addressed to: whoever else spoke in the same run.
    static func recipient(of message: BotMessage, in messages: [BotMessage]) -> String? {
        guard message.role == .peer, message.runID != nil else { return nil }
        return messages.first {
            $0.role == .peer && $0.runID == message.runID && $0.sender != message.sender
        }?.sender
    }

    private static func endedAt(_ run: BotRun) -> Double {
        run.finishedAt ?? run.startedAt ?? run.queuedAt
    }
}

/// Where an entry stands among its neighbors, so messages in a row read as one.
struct BotTimelineEntry: Identifiable {
    /// A pause this long starts a new block, even from the same sender.
    private static let blockGap: TimeInterval = 300

    let item: BotTimelineItem
    let opensDay: Date?
    let joinsAbove: Bool
    let joinsBelow: Bool
    var id: String { item.id }

    static func entries(_ items: [BotTimelineItem], calendar: Calendar = .current) -> [BotTimelineEntry] {
        var lastDay: Date?
        return items.indices.map { index in
            var opensDay: Date?
            // Steps belong to the reply after them, so the day opens above both.
            if let date = messageDate(at: index, in: items) {
                if lastDay.map({ !calendar.isDate($0, inSameDayAs: date) }) ?? true { opensDay = date }
                lastDay = date
            }
            return BotTimelineEntry(
                item: items[index],
                opensDay: opensDay,
                joinsAbove: index > 0 && joins(items[index - 1], items[index], calendar),
                joinsBelow: index < items.count - 1 && joins(items[index], items[index + 1], calendar)
            )
        }
    }

    private static func messageDate(at index: Int, in items: [BotTimelineItem]) -> Date? {
        switch items[index] {
        case let .message(message): return Date(timeIntervalSince1970: message.createdAt)
        case .activity where index < items.count - 1: return messageDate(at: index + 1, in: items)
        case .activity, .problem: return nil
        }
    }

    private static func joins(_ first: BotTimelineItem, _ second: BotTimelineItem, _ calendar: Calendar) -> Bool {
        guard case let .message(first) = first, case let .message(second) = second,
              first.role == second.role, first.sender == second.sender,
              second.createdAt - first.createdAt < blockGap
        else { return false }
        return calendar.isDate(
            Date(timeIntervalSince1970: first.createdAt), inSameDayAs: Date(timeIntervalSince1970: second.createdAt)
        )
    }
}

/// One tool call in words, with its exact arguments and result kept for inspection.
struct BotActivity: Identifiable, Equatable {
    enum State {
        case running, done, denied, failed, unknown
    }

    let id: Int
    let title: String
    let symbol: String
    let state: State
    let arguments: String
    let output: String

    static func activities(in steps: [BotStep]) -> [BotActivity] {
        // Each tool result follows its request, so the two lists line up.
        let calls = steps.flatMap { $0.message.toolCalls ?? [] }
        let results = steps.filter { $0.message.role == "tool" }
        return results.enumerated().map { index, step in
            let call = calls.indices.contains(index) ? calls[index].function : nil
            let name = step.message.name ?? call?.name ?? "tool"
            let description = describe(name, call?.arguments)
            return BotActivity(
                id: step.seq,
                title: description.title,
                symbol: description.symbol,
                state: state(step.state),
                arguments: call?.arguments.map(BotFormat.arguments) ?? "",
                output: step.message.content
            )
        }
    }

    var status: String {
        switch state {
        case .running: "Working"
        case .done: "Done"
        case .denied: "Not allowed"
        case .failed: "Failed"
        case .unknown: "May not have finished"
        }
    }

    private static func state(_ value: String) -> State {
        switch value {
        case "done": .done
        case "started": .running
        case "denied": .denied
        case "unknown": .unknown
        default: .failed
        }
    }

    private static func describe(
        _ name: String,
        _ arguments: JSONValue?
    ) -> (title: String, symbol: String) {
        func text(_ key: String) -> String? {
            guard case let .object(values) = arguments, case let .string(value) = values[key],
                  !value.isEmpty
            else { return nil }
            return value
        }
        switch name {
        case "search_files": return (text("query").map { "Search files for “\($0)”" } ?? "Search files", "magnifyingglass")
        case "read_file": return ("Read \(text("path") ?? "a file")", "doc.text")
        case "list_files": return ("List files", "folder")
        case "save_note": return ("Save a note", "note.text")
        case BotFormat.webTool: return ("Read \(text("url") ?? "a web page")", "globe")
        case BotFormat.webSearchTool: return ("Search the web for “\(text("query") ?? "something")”", "magnifyingglass")
        case "show_dashboard": return ("Make a dashboard", "chart.bar")
        case "show_page": return ("Make a page", "doc.richtext")
        case "open_my_page": return ("Open one of its pages", "doc.richtext")
        case "list_bots": return ("Look at your bots", "person.2")
        case "create_bot": return ("Create \(text("name") ?? "a bot")", "plus.circle")
        case "change_bot": return ("Change \(text("bot") ?? text("name") ?? "a bot")", "slider.horizontal.3")
        case "assign_work": return ("Give work to other bots", "arrow.triangle.branch")
        case "check_bot": return ("Check on \(text("bot") ?? text("name") ?? "a bot")", "eye")
        case "request_access": return ("Ask you for access", "key")
        case "delete_bot": return ("Ask to delete a bot", "trash")
        case "replace_in_file": return ("Edit \(text("path") ?? "a file")", "square.and.pencil")
        case "write_file": return ("Write \(text("path") ?? "a file")", "square.and.pencil")
        case "delete_file": return ("Delete \(text("path") ?? "a file")", "trash")
        case "run_command": return ("Run \(text("command") ?? "a command")", "terminal")
        case "git_diff": return ("Look at what changed", "plus.forwardslash.minus")
        case "browser_open": return ("Open \(text("url") ?? "a page")", "globe")
        case "browser_read": return ("Look at the page", "globe")
        case "browser_click": return ("Click on the page", "cursorarrow.click")
        case "browser_fill": return ("Type on the page", "character.cursor.ibeam")
        case "browser_scroll": return ("Scroll \(text("direction") ?? "down")", "arrow.up.arrow.down")
        case "browser_back": return ("Go back", "chevron.left")
        case "browser_wait": return ("Wait for the page", "clock")
        case "browser_ask_person": return ("Ask you to step in", "hand.raised")
        case ChatPictures.toolName: return ("Make a picture", "photo")
        case "mac_apps": return ("Look at which apps there are", "macwindow.on.rectangle")
        case "mac_open": return ("Open \(text("app") ?? "an app")", "macwindow")
        case "mac_read": return ("Look at the window", "macwindow")
        case "mac_press": return ("Press something in the window", "cursorarrow.click")
        case "mac_type": return ("Type in the window", "character.cursor.ibeam")
        case "mac_menu": return ("Use a menu", "filemenu.and.selection")
        case "mac_keys": return ("Press \(text("keys") ?? "keys")", "keyboard")
        case "mac_scroll": return ("Scroll \(text("direction") ?? "down")", "arrow.up.arrow.down")
        case "mac_wait": return ("Wait for the app", "clock")
        case "ask_teammate": return ("Ask \(text("name") ?? "a teammate")", "person.2")
        default: return ("Use \(name)", "wrench.and.screwdriver")
        }
    }
}
