import AVFoundation
import AppKit
import FreefallCore

/// Answers `ax.query`: the actionable elements of the target app (or, only
/// in a session without a target, the frontmost app) with their frames in
/// screenshot pixels. The brain matches spoken targets ("the search field",
/// "the second result") against these before it pays for a grounding model.
public enum AXSearch {
    static let roles: Set<String> = AXNode.textRoles.union(AXNode.pressRoles).union([
        "AXStaticText", "AXCell", "AXRow", "AXImage", "AXLink", "AXDisclosureTriangle",
    ])

    /// The app AX may read. With a target set, only that target: the process
    /// instance the capture is bound to (pid plus start time) when there is
    /// one, else the target by name, bundle id or pid; nil when it is not
    /// running. Never another app then, not even the frontmost one. Only a
    /// session without a target falls back to the frontmost app.
    public static func app(target: String?, bound: ProcessIdentity? = nil) -> NSRunningApplication? {
        if let t = target {
            if let b = bound {
                guard ProcessIdentity.stillBound(b, current: ProcessIdentity.of(b.pid)) else { return nil }
                return NSRunningApplication(processIdentifier: b.pid)
            }
            return ScreenCapturer.targetProcess(t)
        }
        let own = ProcessInfo.processInfo.processIdentifier
        if let f = Apps.frontmost, f.processIdentifier != own { return f }
        return nil
    }

    /// Password fields (NSSecureTextField reports role AXTextField with
    /// subrole AXSecureTextField) are never listed, so their values never leave.
    public static func isSecure(role: String, subrole: String) -> Bool {
        role == "AXSecureTextField" || subrole == "AXSecureTextField"
    }

    public static func elements(of a: NSRunningApplication?, mapping: Mapping?, limit: Int = maxElements, maxNodes: Int = maxNodes,
                                visible: ((Double, Double) -> Bool)? = nil, budget: Double = 1.5) -> (String?, [AXElementInfo]) {
        let (name, found) = collect(of: a, mapping: mapping, limit: limit, maxNodes: maxNodes, visible: visible,
                                    deadline: Date().addingTimeInterval(budget))
        return (name, found.map(\.1))
    }

    /// A Gmail inbox has about 5,500 nodes, so the old cap of 4,000 ended inside
    /// the page. These only stop a runaway tree; time is what limits a walk.
    public static let maxNodes = 30_000
    public static let maxElements = 3_000

    /// Roles that often have no name of their own in web pages: a mail row or a
    /// result is named by the text inside it.
    static let namedByContent: Set<String> = ["AXRow", "AXLink", "AXButton", "AXMenuItem"]

    /// The visible text under `n`, bounded; never from a password field.
    static func textInside(_ n: AXNode, maxChars: Int = 160, maxNodes: Int = 60) -> String {
        var parts: [String] = []
        var chars = 0, seen = 0
        var stack = Array(n.children.reversed())
        while let c = stack.popLast(), seen < maxNodes, chars < maxChars {
            seen += 1
            let role = c.role
            if AXNode.textRoles.contains(role) { continue }
            let t = role == "AXStaticText" ? (c.value ?? c.title) : ""
            let clean = t.trimmingCharacters(in: .whitespacesAndNewlines)
            if !clean.isEmpty, parts.last != clean {
                parts.append(clean)
                chars += clean.count + 1
            }
            if role != "AXStaticText" { stack.append(contentsOf: c.children.reversed()) }
        }
        return String(parts.joined(separator: " ").prefix(maxChars))
    }

    /// The walk behind `elements` and the element table (`ElementReader`):
    /// each listed element with its AX handle. With `visible`, only elements
    /// whose centre (Quartz global points) it accepts; the front window is
    /// then walked first, so hidden windows cannot use up the budget. The walk
    /// stops at `deadline`.
    static func collect(of a: NSRunningApplication?, mapping: Mapping?, limit: Int, maxNodes: Int,
                        visible: ((Double, Double) -> Bool)? = nil, deadline: Date? = nil) -> (String?, [(AXNode, AXElementInfo)]) {
        guard let a, let m = mapping else { return (nil, []) }
        let root = AXNode.application(pid: a.processIdentifier)
        var out: [(AXNode, AXElementInfo)] = []
        var stack = visible == nil ? root.allWindows : root.allWindows.reversed()
        var seen = 0
        while let n = stack.popLast(), seen < maxNodes, out.count < limit {
            if let deadline, Date() >= deadline { break }
            seen += 1
            let role = n.role
            if isSecure(role: role, subrole: n.subrole) { continue }  // and nothing under it
            if roles.contains(role), let f = n.frame, f.width > 1, f.height > 1, visible?(Double(f.midX), Double(f.midY)) ?? true,
               let p0 = m.toShot(f.minX, f.minY), let p1 = m.toShot(min(f.maxX, m.display.x + m.display.widthPt - 0.5),
                                                                     min(f.maxY, m.display.y + m.display.heightPt - 0.5))
            {
                var title = n.title
                let label = n.label, id = n.identifier
                if title.isEmpty, label.isEmpty, namedByContent.contains(role) { title = textInside(n) }
                let placeholder = n.string("AXPlaceholderValue") ?? ""
                let value = String((n.value ?? "").prefix(120))
                if !(title.isEmpty && label.isEmpty && id.isEmpty && placeholder.isEmpty && value.isEmpty) {
                    out.append((n, AXElementInfo(role: role, title: title.nilIfEmpty, label: label.nilIfEmpty, placeholder: placeholder.nilIfEmpty,
                                                 id: id.nilIfEmpty, value: value.nilIfEmpty,
                                                 x: p0.x, y: p0.y, w: max(1, p1.x - p0.x), h: max(1, p1.y - p0.y))))
                }
            }
            // Text fields and buttons rarely hold more actionable children.
            if !AXNode.textRoles.contains(role) { stack.append(contentsOf: n.children.reversed()) }
        }
        return (a.localizedName, out)
    }

    /// The app's on-screen window rectangles in frame pixels (the same
    /// rectangles the capture mask keeps), so the brain can check that a
    /// frame shows nothing outside them.
    public static func windowRects(of a: NSRunningApplication?, mapping: Mapping?) -> [[Int]] {
        guard let a, let m = mapping else { return [] }
        return CaptureSource.maskRects(windows: ScreenCapturer.windowBounds(pid: a.processIdentifier), mapping: m)
    }
}

extension String {
    var nilIfEmpty: String? { isEmpty ? nil : self }
}

/// Plays the live agent's voice (PCM16 24 kHz mono chunks) as it streams in.
public final class VoicePlayer {
    let engine = AVAudioEngine()
    let node = AVAudioPlayerNode()
    static let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 24_000, channels: 1, interleaved: false)!
    var format: AVAudioFormat { Self.format }
    var started = false
    /// The speaker of an echo-cancelling mic, while one is open. Playing there
    /// is what lets the mic subtract the agent's own voice.
    public var echoCancelled: (() -> AVAudioPlayerNode?)?
    public var onLevel: ((Double) -> Void)?

    public init() {}

    public func play(_ pcm: Data) {
        let n = pcm.count / 2
        guard n > 0, let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(n)) else { return }
        buf.frameLength = AVAudioFrameCount(n)
        var samples = [Int16](repeating: 0, count: n)
        _ = samples.withUnsafeMutableBytes { pcm.copyBytes(to: $0) }
        let dst = buf.floatChannelData![0]
        for i in 0..<n { dst[i] = Float(Int16(littleEndian: samples[i])) / 32768 }
        onLevel?(AudioLevel.level(samples))
        if let speaker = echoCancelled?() {
            stop()  // never two outputs at once
            speaker.scheduleBuffer(buf)
            return
        }
        if !started {
            engine.attach(node)
            engine.connect(node, to: engine.mainMixerNode, format: format)
            do { try engine.start() } catch { return }
            node.play()
            started = true
        }
        node.scheduleBuffer(buf)
    }

    /// Barge-in: drop whatever is still queued.
    public func flush() {
        if let speaker = echoCancelled?() {
            speaker.stop()
            speaker.play()
        }
        guard started else { return }
        node.stop()
        node.play()
    }

    public func stop() {
        guard started else { return }
        node.stop()
        engine.stop()
        started = false
    }
}
