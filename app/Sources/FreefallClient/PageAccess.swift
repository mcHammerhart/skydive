import AppKit

/// Asks Chromium browsers (Chrome, Edge, Brave, ...) and Electron apps to list
/// the contents of their pages in the accessibility tree.
///
/// They build that tree only for assistive software that asks for it: without
/// this, Freefall sees the tabs and the toolbar but nothing inside a web page.
/// The page shows up a few seconds after the request. It costs the browser some
/// work, so it is asked for only while Freefall works, and taken back after.
final class PageAccess {
    static let shared = PageAccess()

    /// Chrome and Edge read the first, Electron apps the second.
    static let attributes = ["AXEnhancedUserInterface", "AXManualAccessibility"]
    /// Ask the same process again at most this often (a browser may switch it off by itself).
    static let retryAfter = 10.0

    private let lock = NSLock()
    private var asked: [pid_t: Date] = [:]
    private var chromium: [String: Bool] = [:]

    /// Replaceable in tests.
    var request: (pid_t, Bool) -> Void = { pid, on in
        let app = AXNode.application(pid: pid)
        // Chrome answers with an error here and still does it, so the result says nothing.
        for a in PageAccess.attributes { app.set(a, on ? kCFBooleanTrue : kCFBooleanFalse) }
    }

    func ensure(_ app: NSRunningApplication?, now: Date = Date()) {
        guard let app, let path = app.bundleURL?.path else { return }
        ensure(pid: app.processIdentifier, bundle: path, now: now)
    }

    func ensure(pid: pid_t, bundle: String, now: Date = Date()) {
        lock.lock()
        let isChromium = chromium[bundle] ?? Self.isChromium(bundle)
        chromium[bundle] = isChromium
        let due = isChromium && now.timeIntervalSince(asked[pid] ?? .distantPast) >= Self.retryAfter
        if due { asked[pid] = now }
        lock.unlock()
        if due { request(pid, true) }
    }

    /// Give every app asked so far its old setting back.
    func release() {
        lock.lock()
        let pids = Array(asked.keys)
        asked.removeAll()
        lock.unlock()
        for p in pids { request(p, false) }
    }

    /// Every Chromium and Electron app ships this resource in its framework.
    static func isChromium(_ bundle: String, fm: FileManager = .default) -> Bool {
        let dir = bundle + "/Contents/Frameworks"
        return ((try? fm.contentsOfDirectory(atPath: dir)) ?? []).contains {
            $0.hasSuffix(".framework") && fm.fileExists(atPath: "\(dir)/\($0)/Resources/chrome_100_percent.pak")
        }
    }
}
