import Foundation
import Testing
@testable import FreefallClient

@Suite struct PageAccessTests {
    func bundle(framework: String?) throws -> String {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".app")
        let res = dir.appendingPathComponent("Contents/Frameworks/\(framework ?? "Other").framework/Resources")
        try FileManager.default.createDirectory(at: res, withIntermediateDirectories: true)
        if framework != nil { try Data().write(to: res.appendingPathComponent("chrome_100_percent.pak")) }
        return dir.path
    }

    @Test func asksOnlyChromiumAppsAndNotTooOften() throws {
        let chrome = try bundle(framework: "Google Chrome Framework"), notes = try bundle(framework: nil)
        defer { for p in [chrome, notes] { try? FileManager.default.removeItem(atPath: p) } }
        let a = PageAccess()
        var calls: [String] = []
        a.request = { calls.append("\($0) \($1)") }
        let t = Date()
        a.ensure(pid: 1, bundle: chrome, now: t)
        a.ensure(pid: 1, bundle: chrome, now: t.addingTimeInterval(5))
        a.ensure(pid: 2, bundle: notes, now: t)
        #expect(calls == ["1 true"])
        a.ensure(pid: 1, bundle: chrome, now: t.addingTimeInterval(11))
        #expect(calls == ["1 true", "1 true"])
        a.release()
        a.release()
        #expect(calls == ["1 true", "1 true", "1 false"])  // given back once
    }
}
