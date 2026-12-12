// Contract.swift — the language model's byte-stable prompt format, plan handling and DiT condition text, ported from
// upstream's lm/contract.py, lm/stages.py and lm/conditions.py (ref/acemusic @ bcd16f8, Apache-2.0). Gated exact
// (V2 lane C). Python's string semantics are kept where they decide bytes: str.strip / splitlines, code-point slicing,
// format(x, ".15g"), str() of values.

import Foundation

public enum ContractError: Error, Equatable, CustomStringConvertible {
    case value(String)  // Python ValueError (upstream retries a plan on it)
    case type(String)  // Python TypeError (likewise)
    public var description: String {
        switch self {
        case .value(let s): return "ValueError: \(s)"
        case .type(let s): return "TypeError: \(s)"
        }
    }
    public var pythonClass: String {
        switch self {
        case .value: return "ValueError"
        case .type: return "TypeError"
        }
    }
}

public enum Contract {
    public static let systemPrompt = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"
    public static let musicTokenRateHz = 25
    public static let musicTokenVocab = 32_768
    public static let minAutomaticDurationSeconds = 30.0
    public static let maxDurationSeconds = 600.0
    public static let maxCodeNewTokens = 600 * 25
    public static let cotRetrySeedStride = 1_000_003

    // MARK: Python string helpers

    /// Python `str.isspace` characters (what `str.strip()` removes).
    static let pythonWhitespace: Set<Unicode.Scalar> = [
        "\u{09}", "\u{0A}", "\u{0B}", "\u{0C}", "\u{0D}", "\u{1C}", "\u{1D}", "\u{1E}", "\u{1F}", "\u{20}", "\u{85}",
        "\u{A0}", "\u{1680}", "\u{2000}", "\u{2001}", "\u{2002}", "\u{2003}", "\u{2004}", "\u{2005}", "\u{2006}",
        "\u{2007}", "\u{2008}", "\u{2009}", "\u{200A}", "\u{2028}", "\u{2029}", "\u{202F}", "\u{205F}", "\u{3000}",
    ]
    /// Python `str.splitlines` separators.
    static let lineBreaks: Set<Unicode.Scalar> = [
        "\n", "\r", "\u{0B}", "\u{0C}", "\u{1C}", "\u{1D}", "\u{1E}", "\u{85}", "\u{2028}", "\u{2029}",
    ]

    public static func strip(_ s: String) -> String {
        let u = Array(s.unicodeScalars)
        var a = 0, b = u.count
        while a < b, pythonWhitespace.contains(u[a]) { a += 1 }
        while b > a, pythonWhitespace.contains(u[b - 1]) { b -= 1 }
        return String(String.UnicodeScalarView(u[a ..< b]))
    }

    public static func rstrip(_ s: String) -> String {
        let u = Array(s.unicodeScalars)
        var b = u.count
        while b > 0, pythonWhitespace.contains(u[b - 1]) { b -= 1 }
        return String(String.UnicodeScalarView(u[..<b]))
    }

    public static func splitlines(_ s: String) -> [String] {
        let u = Array(s.unicodeScalars)
        var out: [String] = []
        var start = 0, i = 0
        while i < u.count {
            if lineBreaks.contains(u[i]) {
                out.append(String(String.UnicodeScalarView(u[start ..< i])))
                if u[i] == "\r", i + 1 < u.count, u[i + 1] == "\n" { i += 1 }
                start = i + 1
            }
            i += 1
        }
        if start < u.count { out.append(String(String.UnicodeScalarView(u[start...]))) }
        return out
    }

    /// `s[:n]` in code points.
    public static func prefix(_ s: String, codePoints n: Int) -> String {
        String(String.UnicodeScalarView(s.unicodeScalars.prefix(n)))
    }

    static func fullMatch(_ pattern: NSRegularExpression, _ s: String) -> Bool {
        let ns = s as NSString
        guard let m = pattern.firstMatch(in: s, options: [.anchored], range: NSRange(location: 0, length: ns.length)) else {
            return false
        }
        return m.range.length == ns.length
    }

    /// `format(x, ".15g")`
    public static func g15(_ x: Double) -> String { String(format: "%.15g", x) }

    // MARK: prompts

    static let starTag = try! NSRegularExpression(pattern: #"\[\s*\*\s*\]"#)
    static let tagLine = try! NSRegularExpression(pattern: #"(?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^\]]+\]\s*)+"#)

    public static func isInstrumentalLyric(_ text: String) -> Bool {
        if strip(text).isEmpty { return true }
        for line in splitlines(text) {
            let stripped = strip(line)
            if stripped.isEmpty { continue }
            if fullMatch(starTag, stripped) || fullMatch(tagLine, stripped) { continue }
            return false
        }
        return true
    }

    public static func prepareUserPrompt(caption: String, lyrics: String) throws -> String {
        let caption = strip(caption)
        if caption.isEmpty { throw ContractError.value("LM caption cannot be empty") }
        var normalized = lyrics.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
        normalized = splitlines(normalized).map(strip).joined(separator: "\n")
        if isInstrumentalLyric(normalized) { normalized = "[Instrumental]" }
        return prefix("# Caption\n\(caption)\n\n# Lyric\n\(normalized)\n", codePoints: 4096)
    }

    public static func buildChatPrompt(_ userPrompt: String, systemPrompt: String = Contract.systemPrompt) -> String {
        "<|im_start|>system\n\(rstrip(systemPrompt))<|im_end|>\n<|im_start|>user\n\(userPrompt)<|im_end|>\n<|im_start|>assistant\n"
    }

    /// The stage-1 chat prompt `LMStages.run_stages` builds.
    public static func stageChat(caption: String, lyrics: String, useABC: Bool) throws -> String {
        buildChatPrompt(try prepareUserPrompt(caption: caption, lyrics: lyrics)
            + "\n\n# Reference\nnone\nuse_abc: \(useABC ? "true" : "false")")
    }

    // MARK: plan

    public static func extractCot(_ text: String) -> (String, Bool) {
        if let r = text.range(of: "</think>") { return (String(text[..<r.lowerBound]) + "</think>", true) }
        return (text, false)
    }

    public static func usableCaption(_ value: PlanValue) -> String? {
        guard case .string(let s) = value else { return nil }
        let text = strip(s)
        return text.isEmpty || ["n/a", "none", "null"].contains(text.lowercased()) ? nil : text
    }

    public static let planKeys = ["caption", "bpm", "keyscale", "timesignature", "duration", "language"]

    /// parse_cot_metadata: the six fields the plan may give, typed as PyYAML reads them.
    public static func parseCotMetadata(_ cotText: String) throws -> [String: PlanValue] {
        let body = strip(cotText.replacingOccurrences(of: "<think>", with: "").replacingOccurrences(of: "</think>", with: ""))
        let parsed: (mapping: [(String, PlanValue)]?, scalar: PlanValue?)
        do { parsed = try PlanYAML.load(body) } catch { throw ContractError.value("CoT is not valid YAML: \(error)") }
        guard let mapping = parsed.mapping else { throw ContractError.type("CoT YAML must be a mapping") }
        var dict: [String: PlanValue] = [:]
        for (k, v) in mapping { dict[k] = v }  // later duplicates win, as in a Python dict
        var result: [String: PlanValue] = [:]
        for key in planKeys {
            guard var value = dict[key] else { continue }
            if key == "caption" { value = usableCaption(value).map(PlanValue.string) ?? .null }
            if value == .null || value == .string("") || value == .string("N/A") { continue }
            if key == "timesignature" { value = .string(value.pythonString) }
            result[key] = value
        }
        return result
    }

    public static func cotRetrySeed(_ seed: Int, _ retry: Int) -> Int { seed + retry * cotRetrySeedStride }

    // MARK: budgets

    public static func codeGenerationBudget(_ duration: Double, configuredMax: Int = maxCodeNewTokens) throws -> Int {
        guard duration.isFinite, duration > 0, duration <= maxDurationSeconds else {
            throw ContractError.value("duration_seconds must be finite and in (0, 600]")
        }
        let budget = Int(floor(duration * Double(musicTokenRateHz)))
        if budget < 2 { throw ContractError.value("duration_seconds must allow at least one music-token pair") }
        if budget > configuredMax { throw ContractError.value("duration requires \(budget) tokens") }
        return budget
    }

    /// Python `float(value)` for the plan's duration (inferred_duration_seconds).
    public static func inferredDurationSeconds(_ meta: [String: PlanValue], unitsPerSecond: Int) throws -> Double {
        guard unitsPerSecond == 1 || unitsPerSecond == 2 else { throw ContractError.value("units must be 1 or 2") }
        let value = meta["duration"] ?? .null
        let duration: Double
        switch value {
        case .bool: throw ContractError.type("CoT duration must be a finite number")
        case .int(let i): duration = Double(i)
        case .float(let d): duration = d
        case .string(let s):
            guard let d = pythonFloat(s) else { throw ContractError.value("CoT duration must be a finite number") }
            duration = d
        case .null, .other: throw ContractError.value("CoT duration must be a finite number")
        }
        guard duration.isFinite else { throw ContractError.value("CoT duration must be a finite number") }
        return unitsPerSecond == 2 ? (duration / 2).rounded(.down) : duration
    }

    /// Python `float(str)`: surrounding whitespace, underscores between digits, inf / nan words.
    static func pythonFloat(_ s: String) -> Double? {
        let t = strip(s).lowercased()
        switch t {
        case "inf", "+inf", "infinity", "+infinity": return .infinity
        case "-inf", "-infinity": return -.infinity
        case "nan", "+nan", "-nan": return .nan
        default: break
        }
        if t.contains("__") || t.hasPrefix("_") || t.hasSuffix("_") { return nil }
        return Double(t.replacingOccurrences(of: "_", with: ""))
    }

    public static func automaticCodeGenerationBudget(_ meta: [String: PlanValue], unitsPerSecond: Int = 1,
                                                     configuredMax: Int = maxCodeNewTokens) throws -> (Int, Double) {
        let duration = try inferredDurationSeconds(meta, unitsPerSecond: unitsPerSecond)
        let ceiling = min(maxDurationSeconds, Double(configuredMax) / Double(musicTokenRateHz))
        let resolved = max(minAutomaticDurationSeconds, min(duration, ceiling))
        return (try codeGenerationBudget(ceiling, configuredMax: configuredMax), resolved)
    }

    // MARK: rewriting the plan

    /// replace_cot_field: change one YAML value of the plan, or add the field when the plan has none.
    public static func replaceCotField(_ cot: String, key: String, value: String) throws -> String {
        let u = Array(cot.unicodeScalars)
        guard let open = indexOf(u, "<think>") else { throw ContractError.value("substring not found") }
        let start = open + 7
        guard let end = indexOf(u, "</think>", from: start) else { throw ContractError.value("substring not found") }
        let body = String(String.UnicodeScalarView(u[start ..< end]))
        let entries: [PlanEntry]?
        do { entries = try PlanYAML.compose(body) } catch { throw ContractError.value("YAML: \(error)") }
        guard let entries else { throw ContractError.type("CoT YAML must be a mapping") }
        let matches = entries.filter { $0.key == key }
        if matches.count > 1 { throw ContractError.value("CoT YAML has duplicate \(key) fields") }
        if let m = matches.first {
            return String(String.UnicodeScalarView(u[..<(start + m.start)])) + value
                + String(String.UnicodeScalarView(u[(start + m.end)...]))
        }
        return rstrip(String(String.UnicodeScalarView(u[..<end]))) + "\n\(key): \(value)\n"
            + String(String.UnicodeScalarView(u[end...]))
    }

    public static func replaceCotDuration(_ cot: String, duration: Double, unitsPerSecond: Int) throws -> String {
        guard unitsPerSecond == 1 || unitsPerSecond == 2 else { throw ContractError.value("units must be 1 or 2") }
        _ = try codeGenerationBudget(duration)
        return try replaceCotField(cot, key: "duration", value: g15(duration * Double(unitsPerSecond)))
    }

    static func indexOf(_ u: [Unicode.Scalar], _ needle: String, from: Int = 0) -> Int? {
        let n = Array(needle.unicodeScalars)
        guard n.count <= u.count else { return nil }
        var i = from
        while i + n.count <= u.count {
            if u[i ..< i + n.count].elementsEqual(n) { return i }
            i += 1
        }
        return nil
    }

    // MARK: stages.py helpers

    public static let planFields = ["bpm", "caption", "duration", "keyscale", "language", "timesignature"]
    static let fieldLine = try! NSRegularExpression(pattern: #"^([a-z_]+):(.*)$"#, options: [.anchorsMatchLines])

    /// given_plan_prefix: where the written plan departs from the given field values (nil when it does not).
    public static func givenPlanPrefix(_ text: String, given: [String: String]) -> String? {
        let ns = text as NSString
        let fields: [(Int, String, String)] = fieldLine.matches(in: text, range: NSRange(location: 0, length: ns.length)).map {
            ($0.range.location, ns.substring(with: $0.range(at: 1)), strip(ns.substring(with: $0.range(at: 2))))
        }
        for key in planFields {
            guard let want = given[key] else { continue }
            let written = fields.first { $0.1 == key }
            if let written, written.2 == want { continue }
            let cut: Int
            if let written { cut = written.0 } else {
                let order = planFields.firstIndex(of: key)!
                let later = fields.filter { f in planFields.firstIndex(of: f.1).map { $0 > order } ?? false }.map(\.0)
                cut = later.min() ?? ns.range(of: "</think>").location
            }
            return ns.substring(to: cut) + "\(key): \(want)\n"
        }
        return nil
    }

    static let abcHeader = try! NSRegularExpression(pattern: #"^K:[^\n]*\n"#, options: [.anchorsMatchLines])
    static let abcExcluded = try! NSRegularExpression(pattern: #"^\s*(?:%|[A-Za-z]:).*?$|"[^"\n]*"|%[^\n]*"#,
                                                      options: [.anchorsMatchLines])
    static let abcBar = try! NSRegularExpression(pattern: #"\|(?:\||\]|:)?|:\|"#)
    static let abcNote = try! NSRegularExpression(pattern: #"[A-Ga-gzZ]"#)

    /// completed_abc_prefix: the score through its last emitted measure separator.
    public static func completedABCPrefix(_ text: String) -> String {
        let ns = text as NSString
        guard let header = abcHeader.firstMatch(in: text, range: NSRange(location: 0, length: ns.length)) else { return "" }
        let headerEnd = header.range.location + header.range.length
        let body = ns.substring(from: headerEnd) as NSString
        // comments and quoted chord names, blanked out with as many spaces (same length in UTF-16, so offsets agree)
        let notation = NSMutableString(string: body)
        for m in abcExcluded.matches(in: body as String, range: NSRange(location: 0, length: body.length)).reversed() {
            notation.replaceCharacters(in: m.range, with: String(repeating: " ", count: m.range.length))
        }
        var boundary: Int?
        for m in abcBar.matches(in: notation as String, range: NSRange(location: 0, length: notation.length)) {
            boundary = m.range.location + m.range.length
        }
        guard let boundary, abcNote.firstMatch(in: notation as String, range: NSRange(location: 0, length: boundary)) != nil
        else { return "" }
        return ns.substring(to: headerEnd + boundary)
    }

    public static func rawMusicTokens(_ ids: [Int], offset: Int, max: Int) -> [Int] {
        ids.filter { $0 >= offset && $0 <= max }.map { $0 - offset }
    }
}

// MARK: - conditions.py

/// The text conditions handed from the language model to the DiT (lm/conditions.Condition).
public struct DiTCondition: Sendable, Equatable {
    public var caption: String
    public var lyrics: String
    public var durationSeconds: Double
    public var bpm: PlanValue
    public var timesignature: PlanValue
    public var keyscale: PlanValue
    public var vocalLanguage: PlanValue
    public var captionSource: String

    public init(caption: String, lyrics: String, durationSeconds: Double, bpm: PlanValue = .null,
                timesignature: PlanValue = .null, keyscale: PlanValue = .null, vocalLanguage: PlanValue = .null,
                captionSource: String = "cot") {
        self.caption = caption
        self.lyrics = lyrics
        self.durationSeconds = durationSeconds
        self.bpm = bpm
        self.timesignature = timesignature
        self.keyscale = keyscale
        self.vocalLanguage = vocalLanguage
        self.captionSource = captionSource
    }
}

public enum Conditions {
    public static let instruction = "Generate audio semantic tokens based on the given conditions:"

    static let tags = try! NSRegularExpression(pattern: #"\[[^\]]*\]"#)

    /// `re.sub(r"\[[^\]]*\]", " ", lyrics).strip()`
    public static func words(_ lyrics: String) -> String {
        let ns = lyrics as NSString
        return Contract.strip(tags.stringByReplacingMatches(in: lyrics, range: NSRange(location: 0, length: ns.length),
                                                           withTemplate: " "))
    }

    /// dit_language: the DiT's language line, always one language code.
    public static func ditLanguage(_ planned: PlanValue, lyrics: String, identifier: LanguageIdentifier) -> String {
        let w = words(lyrics)
        if w.isEmpty { return "zxx" }
        let plannedText: String
        switch planned {
        case .null, .bool(false), .string(""), .int(0), .float(0): plannedText = ""
        default: plannedText = planned.pythonString
        }
        let first = Contract.strip(plannedText.components(separatedBy: ",")[0])
        if !first.isEmpty, !["unknown", "und", "zxx", "None", "none", "null", "N/A"].contains(first) { return first }
        return identifier.classify(w).language
    }

    static func metaText(_ value: PlanValue) -> String {
        if case .null = value { return "N/A" }
        if case .float(let d) = value, d.isNaN { return "N/A" }
        let text = Contract.strip(value.pythonString)
        return ["", "-1", "None", "none", "null", "N/A"].contains(text) ? "N/A" : text
    }

    /// format_condition: the caption text and the lyric text the DiT's two encoders read.
    public static func format(_ c: DiTCondition, identifier: LanguageIdentifier) -> (String, String) {
        var timesignature = metaText(c.timesignature)
        if timesignature != "N/A" {
            let t = Contract.strip(timesignature.replacingOccurrences(of: "time signature", with: ""))
            timesignature = t.isEmpty ? "N/A" : t
        }
        let metadata = "- bpm: \(metaText(c.bpm))\n- timesignature: \(timesignature)\n- keyscale: \(metaText(c.keyscale))\n"
            + "- duration: \(Int(c.durationSeconds.rounded(.up))) seconds\n"
        let prompt = "# Instruction\n\(instruction)\n\n# Caption\n\(c.caption)\n\n# Metas\n\(metadata)<|endoftext|>\n"
        let lyric = "# Languages\n\(ditLanguage(c.vocalLanguage, lyrics: c.lyrics, identifier: identifier))\n\n# Lyric\n\(c.lyrics)<|endoftext|>\n"
        return (prompt, lyric)
    }
}
