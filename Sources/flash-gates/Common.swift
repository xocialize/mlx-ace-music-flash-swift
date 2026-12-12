// Shared helpers of flash-gates.

import ACEMusicFlashCore
import CryptoKit
import Foundation
import MLX
import MLXNN

func arg(_ name: String) -> String? {
    let a = CommandLine.arguments
    guard let i = a.firstIndex(of: name), i + 1 < a.count else { return nil }
    return a[i + 1]
}

struct Check: Codable {
    let rule: String
    let component: String
    let pass: Bool
    let detail: String
}

nonisolated(unsafe) var checks: [Check] = []
func record(_ rule: String, _ component: String, _ pass: Bool, _ detail: String) {
    checks.append(Check(rule: rule, component: component, pass: pass, detail: detail))
    print("\(pass ? "PASS" : "FAIL")  [\(rule)] \(component): \(detail)")
    fflush(stdout)
}

func sha256(_ url: URL) throws -> String {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    var hasher = SHA256()
    while let chunk = try handle.read(upToCount: 64 << 20), !chunk.isEmpty { hasher.update(data: chunk) }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
}


func writeReceipt(_ path: String?, extra: [String: String] = [:]) {
    guard let path else { return }
    let enc = JSONEncoder(); enc.outputFormatting = [.prettyPrinted, .sortedKeys]
    if let data = try? enc.encode(checks) { try? data.write(to: URL(fileURLWithPath: path)) }
}
