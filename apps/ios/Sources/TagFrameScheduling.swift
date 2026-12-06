import Foundation

/// Main-queue frame admission. One serial writer job, no ARFrame cache. Starting a
/// new epoch invalidates publication but never releases the previous job's slot early.
struct TagFrameGate {
    private var epoch = UInt64(0)
    private var occupied = false
    private var latestTimestamp = -Double.infinity
    private var lastOverlay = -Double.infinity
    var isOccupied: Bool { occupied }

    struct Ticket {
        fileprivate let epoch: UInt64
        let includeOverlay: Bool
    }

    mutating func invalidate() {
        epoch += 1
        latestTimestamp = -.infinity
        lastOverlay = -.infinity
    }

    mutating func reserve(timestamp: Double, capture: Bool, overlayInterval: Double) -> Ticket? {
        let due = timestamp - lastOverlay >= overlayInterval
        guard !occupied, timestamp.isFinite, timestamp > latestTimestamp, capture || due else { return nil }
        occupied = true
        latestTimestamp = timestamp
        if due { lastOverlay = timestamp }
        return Ticket(epoch: epoch, includeOverlay: due)
    }

    mutating func finish(_ ticket: Ticket) -> Bool {
        precondition(occupied)
        occupied = false
        return epoch == ticket.epoch
    }
}

/// One trailing main-queue publication of the latest value per interval. Lifetime
/// boundaries may flush immediately. Do not retain frame buffers in Value.
final class TagDisplayThrottle<Value: Equatable> {
    private let interval: TimeInterval
    private let publish: (Value) -> Void
    private var scheduled: DispatchWorkItem?
    private var last: Value
    var latest: Value

    init(initial: Value, interval: TimeInterval = 0.35, publish: @escaping (Value) -> Void) {
        self.interval = interval
        self.publish = publish
        last = initial
        latest = initial
    }

    func schedule() {
        dispatchPrecondition(condition: .onQueue(.main))
        guard scheduled == nil, latest != last else { return }
        let work = DispatchWorkItem { [weak self] in self?.flush() }
        scheduled = work
        DispatchQueue.main.asyncAfter(deadline: .now() + interval, execute: work)
    }

    func flush() {
        dispatchPrecondition(condition: .onQueue(.main))
        scheduled?.cancel()
        scheduled = nil
        if last != latest {
            last = latest
            publish(latest)
        }
    }
}
