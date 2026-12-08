import SwiftUI

/// The meter values. The bridge writes them 20 times a second while the window is visible.
/// One snapshot is one publish, so the meter view redraws once for each tick.
final class MeterModel: ObservableObject {
    struct Snapshot: Equatable {
        var inLevel: Float = 0
        var outLevel: Float = 0
        var inWave = [Float](repeating: 0.02, count: 48)
        var outWave = [Float](repeating: 0.02, count: 48)
    }

    @Published private(set) var snapshot = Snapshot()

    func push(inNorm: Float, outNorm: Float) {
        var next = snapshot
        // 0.30 and 0.70 at 20 Hz match the old weights 0.45 and 0.55 at 30 Hz.
        next.inLevel = next.inLevel * 0.30 + inNorm * 0.70
        next.outLevel = next.outLevel * 0.30 + outNorm * 0.70
        next.inWave.removeFirst()
        next.inWave.append(max(0.03, next.inLevel))
        next.outWave.removeFirst()
        next.outWave.append(max(0.03, next.outLevel))
        snapshot = next
    }

    func reset() {
        snapshot = Snapshot()
    }
}

/// The engine figures. The model publishes them at most twice a second and only while the
/// window is visible. The engine sends them 20 times a second.
final class EngineStats: ObservableObject {
    @Published private(set) var computeMs: Double = 0.0
    @Published private(set) var e2eMs: Double = 95.0

    private var windowVisible = true
    private var lastPublish = Date.distantPast

    func setWindowVisible(_ visible: Bool) {
        windowVisible = visible
        if visible { lastPublish = .distantPast }
    }

    func receive(computeMs: Double?, e2eMs: Double?) {
        let now = Date()
        guard windowVisible, now.timeIntervalSince(lastPublish) >= 0.5 else { return }
        lastPublish = now
        if let computeMs = computeMs, abs(computeMs - self.computeMs) >= 0.05 { self.computeMs = computeMs }
        if let e2eMs = e2eMs, abs(e2eMs - self.e2eMs) >= 0.5 { self.e2eMs = e2eMs }
    }
}

/// The level history of one lane as a single path, so 20 updates a second redraw
/// two shapes instead of one view per bar. The values are never animated.
struct LevelBars: Shape {
    let samples: [Float]
    let growsUp: Bool

    func path(in rect: CGRect) -> Path {
        var path = Path()
        let count = samples.count
        guard count > 0, rect.width > 0 else { return path }

        let gap: CGFloat = 3
        let width = max(1, (rect.width - gap * CGFloat(count - 1)) / CGFloat(count))
        let corner = min(width / 2, 2)
        for (index, sample) in samples.enumerated() {
            let level = CGFloat(min(max(sample, 0), 1))
            let height = max(2, rect.height * level)
            let x = rect.minX + CGFloat(index) * (width + gap)
            let y = growsUp ? rect.maxY - height : rect.minY
            path.addRoundedRect(
                in: CGRect(x: x, y: y, width: width, height: height),
                cornerSize: CGSize(width: corner, height: corner)
            )
        }
        return path
    }
}

/// What the microphone hears above the centre line and what leaves the app below it,
/// on one time axis, with the engine's live figures underneath.
/// This view observes nothing. The meter and the figures are small views that observe their own models.
struct SignalPanel: View {
    let meters: MeterModel
    let daemon: DaemonClient
    let isRunning: Bool
    let bypassed: Bool
    /// The chosen mode's delay, shown until the engine reports a measured one.
    let idleDelay: String

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: Radius.panel, style: .continuous)

        VStack(spacing: 0) {
            MeterLanes(meters: meters, bypassed: bypassed)

            Rectangle()
                .fill(Palette.line)
                .frame(height: 1)

            StatsRow(daemon: daemon, stats: daemon.stats, isRunning: isRunning, idleDelay: idleDelay)
        }
        .background(shape.fill(Palette.surface))
        .overlay(shape.strokeBorder(Palette.line, lineWidth: 1))
    }
}

/// The two meter lanes. This is the only view that redraws at the meter rate.
private struct MeterLanes: View {
    @ObservedObject var meters: MeterModel
    let bypassed: Bool

    private let laneLabelWidth: CGFloat = 132

    var body: some View {
        let snap = meters.snapshot
        VStack(spacing: 2) {
            lane(
                name: "Microphone",
                level: snap.inLevel,
                samples: snap.inWave,
                color: Palette.inputBars,
                growsUp: true
            )
            lane(
                name: bypassed ? "Output, unprocessed" : "Cleaned output",
                level: snap.outLevel,
                samples: snap.outWave,
                color: bypassed ? Palette.warning : Palette.accent,
                growsUp: false
            )
        }
        .padding(Space.s4)
    }

    private func lane(name: String, level: Float, samples: [Float], color: Color, growsUp: Bool) -> some View {
        HStack(spacing: Space.s3) {
            VStack(alignment: .leading, spacing: 2) {
                Text(name)
                    .font(Typo.label)
                    .foregroundStyle(Palette.ink)
                Text(String(format: "%.0f%%", level * 100))
                    .font(Typo.figure)
                    .foregroundStyle(Palette.muted)
            }
            .frame(width: laneLabelWidth, alignment: .leading)
            .accessibilityElement(children: .combine)

            LevelBars(samples: samples, growsUp: growsUp)
                .fill(color)
                .frame(minHeight: 40, maxHeight: 84)
                .accessibilityHidden(true)
        }
    }
}

/// The delay, processing time and GPU memory. These change at most twice a second.
private struct StatsRow: View {
    @ObservedObject var daemon: DaemonClient
    @ObservedObject var stats: EngineStats
    let isRunning: Bool
    let idleDelay: String

    var body: some View {
        HStack(spacing: Space.s4) {
            figure("Delay", isRunning ? String(format: "%.0f ms", stats.e2eMs) : "about \(idleDelay)")
            figure("Processing", isRunning ? String(format: "%.1f of 20 ms", stats.computeMs) : "Idle")
            figure("GPU memory", daemon.mlxMemMB > 0 ? String(format: "%.0f MB", daemon.mlxMemMB) : "Not loaded")
        }
        .padding(.horizontal, Space.s4)
        .padding(.vertical, Space.s3)
    }

    private func figure(_ label: String, _ value: String) -> some View {
        HStack(spacing: 6) {
            Text(label)
                .font(Typo.caption)
                .foregroundStyle(Palette.muted)
            Text(value)
                .font(Typo.figure)
                .foregroundStyle(Palette.ink)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }
}
