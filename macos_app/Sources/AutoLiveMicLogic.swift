import Foundation

/// The rules for the "start the live mic when an app uses the virtual mic" setting.
/// This type has no audio code and no timer. It only decides. The controller does the work.
///
/// State:
///   enabled       the setting is on
///   readerPresent some other app reads the virtual mic
///   ownsLive      this feature started the live mic that now runs
///   suppressed    the live mic stopped while an app still reads. Do not start again
///                 until the reader is gone and a reader comes again.
///   blocked       a start was due, but a prerequisite was missing. Try again when it changes.
///   stopPending   the stop delay runs
///
/// Event                         Condition                     Result
/// ----------------------------  ----------------------------  ---------------------------------
/// reader comes                  stop delay runs               cancel the stop
/// reader comes                  enabled, live mic off,        start
///                               not suppressed
/// reader comes                  live mic on                   nothing (user keeps control)
/// reader leaves                 -                             suppressed = false, blocked = false
/// reader leaves                 enabled, ownsLive             start the stop delay
/// stop delay ends               no reader, ownsLive           stop the live mic, ownsLive = false
/// stop delay ends               reader is back                nothing
/// user starts (button)          -                             ownsLive = false, cancel the stop
/// user stops (button)           -                             ownsLive = false, suppressed = reader
/// live mic ends by itself       ownsLive                      ownsLive = false, suppressed = reader
/// (no automatic restart)
/// start not possible            -                             blocked = true
/// prerequisite changes          blocked and a start is due    start
/// setting turns on              reader present, live mic off  start
/// setting turns off             -                             cancel the stop, ownsLive = false
///                                                             (a running live mic stays on)
struct AutoLiveMicLogic {
    enum Effect: Equatable {
        /// Start the live mic with the driver feed only. Then call `startRequested()`.
        case start
        /// Stop the live mic. Also cancel a restart that waits.
        case stopNow
        /// Run the stop delay. Then call `stopDelayEnded()`.
        case scheduleStop
        case cancelStop
    }

    /// The time without a reader before the live mic stops, in seconds.
    static let stopDelay: TimeInterval = 5

    private(set) var enabled = false
    private(set) var readerPresent = false
    private(set) var ownsLive = false
    private(set) var suppressed = false
    private(set) var blocked = false
    private(set) var stopPending = false

    mutating func setEnabled(_ on: Bool, live: Bool) -> [Effect] {
        guard on != enabled else { return [] }
        enabled = on
        suppressed = false
        blocked = false
        if on {
            return readerPresent && !live ? [.start] : []
        }
        ownsLive = false
        return cancelPendingStop()
    }

    mutating func readerChanged(_ present: Bool, live: Bool) -> [Effect] {
        guard present != readerPresent else { return [] }
        readerPresent = present
        if present {
            var effects = cancelPendingStop()
            if enabled && !live && !suppressed { effects.append(.start) }
            return effects
        }
        suppressed = false
        blocked = false
        if enabled && ownsLive && !stopPending {
            stopPending = true
            return [.scheduleStop]
        }
        return []
    }

    /// The controller started the live mic for this feature.
    mutating func startRequested() {
        ownsLive = true
        blocked = false
    }

    /// The controller could not start because a prerequisite is missing.
    mutating func startBlocked() {
        blocked = true
    }

    /// A prerequisite can have changed (engine ready, microphone, driver).
    mutating func prerequisitesChanged(live: Bool) -> [Effect] {
        guard enabled, blocked, readerPresent, !live, !suppressed else { return [] }
        return [.start]
    }

    mutating func stopDelayEnded() -> [Effect] {
        guard stopPending else { return [] }
        stopPending = false
        guard !readerPresent, ownsLive else { return [] }
        ownsLive = false
        return [.stopNow]
    }

    mutating func userStarted() -> [Effect] {
        ownsLive = false
        suppressed = false
        blocked = false
        return cancelPendingStop()
    }

    mutating func userStopped() -> [Effect] {
        ownsLive = false
        blocked = false
        suppressed = readerPresent
        return cancelPendingStop()
    }

    /// The live mic that this feature started ended without a restart (for example a microphone error).
    mutating func liveEndedByItself() -> [Effect] {
        guard ownsLive else { return [] }
        ownsLive = false
        suppressed = readerPresent
        return cancelPendingStop()
    }

    private mutating func cancelPendingStop() -> [Effect] {
        guard stopPending else { return [] }
        stopPending = false
        return [.cancelStop]
    }
}
