/// Where someone has been in the window, for going back and forward.
struct NavigationHistory<Place: Equatable> {
    private static var limit: Int { 50 }

    private var places: [Place] = []
    private var index = -1

    var canGoBack: Bool { index > 0 }
    var canGoForward: Bool { index < places.count - 1 }

    /// Notes a place that was opened. Going back or forward opens places too, and those
    /// are where the history already is.
    mutating func visit(_ place: Place) {
        guard index < 0 || places[index] != place else { return }
        places.removeSubrange((index + 1)...)
        places.append(place)
        if places.count > Self.limit { places.removeFirst() }
        index = places.count - 1
    }

    /// The nearest earlier place that still exists.
    mutating func back(where exists: (Place) -> Bool) -> Place? { step(-1, exists) }
    mutating func forward(where exists: (Place) -> Bool) -> Place? { step(1, exists) }

    private mutating func step(_ direction: Int, _ exists: (Place) -> Bool) -> Place? {
        var next = index + direction
        while places.indices.contains(next) {
            if exists(places[next]) {
                index = next
                return places[next]
            }
            next += direction
        }
        return nil
    }
}
