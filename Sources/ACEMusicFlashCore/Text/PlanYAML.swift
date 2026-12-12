// PlanYAML.swift — the YAML the language model's plan is written in, read the way PyYAML 6 reads it.
//
// Upstream parses the plan with `yaml.safe_load` (lm/contract.parse_cot_metadata) and rewrites one value with
// `yaml.compose` marks (replace_cot_field). This is a hand-written reader for the subset that format uses, not a YAML
// library (MEASUREMENTS.md, V2 golden 2): a block mapping at column 0 whose values are plain scalars (folded over
// indented continuation lines), single- or double-quoted scalars, or nested blocks; PyYAML's YAML 1.1 implicit typing
// (null, bool, int with sexagesimal / octal / hex / binary, float) for plain scalars; later duplicate keys win; the
// value spans compose reports. Anything outside the subset raises `.invalid`, which upstream's caller treats like
// PyYAML's errors (a ValueError: the plan is retried).

import Foundation

/// A YAML value with Python's `str()` and equality where upstream relies on them.
public enum PlanValue: Equatable, Sendable {
    case null
    case bool(Bool)
    case int(Int)
    case float(Double)
    case string(String)
    case other(String)  // a nested mapping or sequence: kept opaque

    /// Python's `str(value)`.
    public var pythonString: String {
        switch self {
        case .null: return "None"
        case .bool(let b): return b ? "True" : "False"
        case .int(let i): return String(i)
        case .float(let d): return PlanValue.pythonFloatRepr(d)
        case .string(let s): return s
        case .other(let s): return s
        }
    }

    public static func pythonFloatRepr(_ d: Double) -> String {
        if d.isNaN { return "nan" }
        if d.isInfinite { return d < 0 ? "-inf" : "inf" }
        // Python repr: shortest round-trip; scientific when exponent < -4 or >= 16.
        let exponent = d == 0 ? 0 : Int(floor(log10(abs(d))))
        if exponent < -4 || exponent >= 16 {
            var s = String(format: "%.17g", d)
            // shortest round-trip mantissa
            for p in 1 ... 17 {
                let t = String(format: "%.\(p - 1)e", d)
                if Double(t) == d { s = t; break }
            }
            // Python writes e+16 / e-05 with at least two exponent digits, as C does.
            return s
        }
        var s = "\(d)"  // Swift: shortest round-trip, "120.0"
        if s.contains("e") { s = String(format: "%.17g", d) }
        return s
    }
}

public enum PlanYAMLError: Error, Equatable {
    case invalid(String)  // PyYAML would raise a YAMLError (upstream: ValueError)
}

/// One value of the top-level mapping: its key, its value, and the span compose reports for the value node
/// (unicode-scalar offsets into the body).
public struct PlanEntry: Sendable {
    public let key: String
    public let value: PlanValue
    public let start: Int
    public let end: Int
}

public enum PlanYAML {
    /// `yaml.safe_load(body)`: nil when the document is empty, `.other` when it is not a mapping.
    public static func load(_ body: String) throws -> (mapping: [(String, PlanValue)]?, scalar: PlanValue?) {
        let doc = try parse(body)
        switch doc {
        case .empty: return (nil, .null)
        case .scalar(let v): return (nil, v)
        case .sequence: return (nil, .other("[...]"))
        case .mapping(let entries): return (entries.map { ($0.key, $0.value) }, nil)
        }
    }

    /// `yaml.compose(body)` as a mapping, or nil when the root is not a mapping.
    public static func compose(_ body: String) throws -> [PlanEntry]? {
        if case .mapping(let entries) = try parse(body) { return entries }
        return nil
    }

    enum Document {
        case empty
        case scalar(PlanValue)
        case sequence
        case mapping([PlanEntry])
    }

    struct Line {
        let scalars: [Unicode.Scalar]
        let offset: Int  // offset of the line's first scalar in the body
        var indent: Int { scalars.prefix { $0 == " " }.count }
        var isBlank: Bool { scalars.allSatisfy { $0 == " " || $0 == "\t" } }
        var isComment: Bool {
            let rest = scalars.drop { $0 == " " || $0 == "\t" }
            return rest.first == "#"
        }
    }

    static func lines(_ body: [Unicode.Scalar]) -> [Line] {
        var out: [Line] = []
        var start = 0
        var i = 0
        while i <= body.count {
            if i == body.count || body[i] == "\n" || body[i] == "\r" {
                var lineEnd = i
                out.append(Line(scalars: Array(body[start ..< lineEnd]), offset: start))
                if i < body.count, body[i] == "\r", i + 1 < body.count, body[i + 1] == "\n" { i += 1 }
                lineEnd = i
                start = lineEnd + 1
            }
            i += 1
        }
        return out
    }

    static func parse(_ text: String) throws -> Document {
        let body = Array(text.unicodeScalars)
        if body.contains("\t") { throw PlanYAMLError.invalid("tab") }
        let all = lines(body)
        let content = all.enumerated().filter { !$0.element.isBlank && !$0.element.isComment }
        guard let first = content.first else { return .empty }
        let firstLine = first.element
        if firstLine.indent != 0 { throw PlanYAMLError.invalid("indented root") }
        if firstLine.scalars.first == "-" && (firstLine.scalars.count == 1 || firstLine.scalars[1] == " ") {
            return .sequence
        }
        // A root that is a single scalar (no "key:" on the first line).
        guard keyColon(firstLine.scalars) != nil else {
            let (value, _, _) = try scalarValue(all, fromLine: first.offset, column: 0, keyIndent: -1)
            return .scalar(value)
        }
        var entries: [PlanEntry] = []
        var index = first.offset
        while index < all.count {
            let line = all[index]
            if line.isBlank || line.isComment { index += 1; continue }
            if line.indent != 0 { throw PlanYAMLError.invalid("unexpected indentation at line \(index + 1)") }
            guard let colon = keyColon(line.scalars) else {
                throw PlanYAMLError.invalid("could not find expected ':' at line \(index + 1)")
            }
            let keyText = String(String.UnicodeScalarView(line.scalars[..<colon]))
            let key = try keyString(keyText)
            var column = colon + 1
            while column < line.scalars.count, line.scalars[column] == " " { column += 1 }
            let rest = Array(line.scalars[column...])
            if rest.isEmpty || rest.first == "#" {
                // an empty value, or a nested block on the following more-indented lines
                var j = index + 1
                var nested = false
                while j < all.count, all[j].isBlank || all[j].isComment || all[j].indent > 0 {
                    if !all[j].isBlank && !all[j].isComment { nested = true }
                    j += 1
                }
                let at = line.offset + line.scalars.count
                entries.append(PlanEntry(key: key, value: nested ? .other("{...}") : .null, start: at, end: at))
                index = j
                continue
            }
            let (value, endLine, endOffset) = try scalarValue(all, fromLine: index, column: column, keyIndent: 0)
            entries.append(PlanEntry(key: key, value: value, start: line.offset + column, end: endOffset))
            index = endLine + 1
        }
        return .mapping(entries)
    }

    /// The column of the mapping colon: the first ":" followed by a space or the end of the line, outside quotes.
    static func keyColon(_ s: [Unicode.Scalar]) -> Int? {
        if let f = s.first, f == "'" || f == "\"" { return nil }
        var i = 0
        while i < s.count {
            if s[i] == ":" && (i + 1 == s.count || s[i + 1] == " ") { return i > 0 ? i : nil }
            if s[i] == " " && i + 1 < s.count && s[i + 1] == "#" { return nil }
            i += 1
        }
        return nil
    }

    static func keyString(_ raw: String) throws -> String {
        raw.trimmingCharacters(in: .whitespaces)
    }

    /// A scalar value starting at (line, column): quoted or plain, folded over continuation lines indented more than
    /// `keyIndent`. Returns the value, the last line it used and the end offset of the value node.
    static func scalarValue(_ all: [Line], fromLine: Int, column: Int, keyIndent: Int) throws
        -> (PlanValue, Int, Int)
    {
        let line = all[fromLine]
        let first = line.scalars[column]
        if first == "'" || first == "\"" { return try quoted(all, fromLine: fromLine, column: column, keyIndent: keyIndent) }
        if "[{&*!|>%@`".unicodeScalars.contains(first) {
            throw PlanYAMLError.invalid("indicator \(first) outside the plan subset")
        }
        if first == "-" || first == "?" || first == ":" {
            let next = column + 1 < line.scalars.count ? line.scalars[column + 1] : " "
            if next == " " { throw PlanYAMLError.invalid("block indicator in a value") }
        }
        // Plain scalar: this line's text up to a comment, then indented continuation lines.
        var pieces: [String] = []
        var endLine = fromLine
        var endOffset = line.offset + column
        func takeLine(_ s: ArraySlice<Unicode.Scalar>, base: Int, startColumn: Int) throws -> (String, Int)? {
            var t = Array(s)
            // a comment starts at " #"
            var cut = t.count
            for k in 0 ..< t.count where t[k] == "#" && (k == 0 ? startColumn > 0 : t[k - 1] == " ") {
                cut = k; break
            }
            t = Array(t[..<cut])
            while let l = t.last, l == " " { t.removeLast() }
            if t.isEmpty { return nil }
            for k in 0 ..< t.count where t[k] == ":" && (k + 1 == t.count || t[k + 1] == " ") {
                throw PlanYAMLError.invalid("mapping values are not allowed here")
            }
            return (String(String.UnicodeScalarView(t)), base + startColumn + t.count)
        }
        guard let (head, headEnd) = try takeLine(line.scalars[column...], base: line.offset, startColumn: column) else {
            return (.null, fromLine, endOffset)
        }
        pieces.append(head)
        endOffset = headEnd
        let headHadComment = line.scalars[column...].enumerated().contains { k, c in
            c == "#" && k > 0 && line.scalars[column + k - 1] == " "
        }
        var j = fromLine + 1
        var blanks = 0
        while j < all.count, !headHadComment {
            let l = all[j]
            if l.isBlank { blanks += 1; j += 1; continue }
            if l.indent <= keyIndent || l.isComment { break }
            let start = l.indent
            guard let (piece, pieceEnd) = try takeLine(l.scalars[start...], base: l.offset, startColumn: start) else { break }
            pieces.append(blanks > 0 ? String(repeating: "\n", count: blanks) + piece : " " + piece)
            blanks = 0
            endLine = j
            endOffset = pieceEnd
            if l.scalars[start...].enumerated().contains(where: { k, c in c == "#" && k > 0 && l.scalars[start + k - 1] == " " }) {
                break
            }
            j += 1
        }
        let text = pieces.joined()
        return (resolve(text), endLine, endOffset)
    }

    static func quoted(_ all: [Line], fromLine: Int, column: Int, keyIndent: Int) throws -> (PlanValue, Int, Int) {
        let quote = all[fromLine].scalars[column]
        var out = String.UnicodeScalarView()
        var lineIndex = fromLine
        var k = column + 1
        var pendingBreaks = 0
        var pendingSpace = false
        while lineIndex < all.count {
            let s = all[lineIndex].scalars
            while k < s.count {
                let c = s[k]
                if pendingSpace || pendingBreaks > 0 {
                    if pendingBreaks > 0 { out.append(contentsOf: String(repeating: "\n", count: pendingBreaks).unicodeScalars) }
                    else { out.append(" ") }
                    pendingSpace = false; pendingBreaks = 0
                }
                if quote == "'" {
                    if c == "'" {
                        if k + 1 < s.count, s[k + 1] == "'" { out.append("'"); k += 2; continue }
                        let end = all[lineIndex].offset + k + 1
                        try trailing(s, after: k + 1)
                        return (.string(String(out)), lineIndex, end)
                    }
                    out.append(c); k += 1
                } else {
                    if c == "\"" {
                        let end = all[lineIndex].offset + k + 1
                        try trailing(s, after: k + 1)
                        return (.string(String(out)), lineIndex, end)
                    }
                    if c == "\\" {
                        guard k + 1 < s.count else { k += 1; continue }
                        let e = s[k + 1]
                        k += 2
                        switch e {
                        case "0": out.append("\u{0}")
                        case "a": out.append("\u{7}")
                        case "b": out.append("\u{8}")
                        case "t": out.append("\t")
                        case "n": out.append("\n")
                        case "v": out.append("\u{B}")
                        case "f": out.append("\u{C}")
                        case "r": out.append("\r")
                        case "e": out.append("\u{1B}")
                        case " ": out.append(" ")
                        case "\"": out.append("\"")
                        case "/": out.append("/")
                        case "\\": out.append("\\")
                        case "N": out.append("\u{85}")
                        case "_": out.append("\u{A0}")
                        case "L": out.append("\u{2028}")
                        case "P": out.append("\u{2029}")
                        case "x", "u", "U":
                            let n = e == "x" ? 2 : (e == "u" ? 4 : 8)
                            guard k + n <= s.count, let v = UInt32(String(String.UnicodeScalarView(s[k ..< k + n])), radix: 16),
                                  let u = Unicode.Scalar(v) else { throw PlanYAMLError.invalid("bad escape") }
                            out.append(u); k += n
                        default: throw PlanYAMLError.invalid("unknown escape \\\(e)")
                        }
                        continue
                    }
                    out.append(c); k += 1
                }
            }
            // the line ended inside the quotes: fold
            while let l = out.last, l == " " { out.removeLast() }
            lineIndex += 1
            guard lineIndex < all.count else { break }
            var breaks = 0
            while lineIndex < all.count, all[lineIndex].isBlank { breaks += 1; lineIndex += 1 }
            guard lineIndex < all.count else { break }
            if all[lineIndex].indent <= keyIndent { throw PlanYAMLError.invalid("unclosed quote") }
            k = all[lineIndex].indent
            if breaks > 0 { pendingBreaks = breaks } else { pendingSpace = true }
        }
        throw PlanYAMLError.invalid("unclosed quote")
    }

    static func trailing(_ s: [Unicode.Scalar], after: Int) throws {
        var k = after
        while k < s.count, s[k] == " " { k += 1 }
        if k < s.count, s[k] != "#" { throw PlanYAMLError.invalid("text after a quoted scalar") }
        if k < s.count, k == after { throw PlanYAMLError.invalid("comment without a space") }
    }

    // MARK: PyYAML 6 implicit resolvers (YAML 1.1), plain scalars only

    static let nullRE = try! NSRegularExpression(pattern: #"^(?:~|null|Null|NULL|)$"#)
    static let boolRE = try! NSRegularExpression(pattern: #"^(?:yes|Yes|YES|no|No|NO|true|True|TRUE|false|False|FALSE|on|On|ON|off|Off|OFF)$"#)
    static let intRE = try! NSRegularExpression(pattern:
        #"^(?:[-+]?0b[0-1_]+|[-+]?0[0-7_]+|[-+]?(?:0|[1-9][0-9_]*)|[-+]?0x[0-9a-fA-F_]+|[-+]?[1-9][0-9_]*(?::[0-5]?[0-9])+)$"#)
    static let floatRE = try! NSRegularExpression(pattern:
        #"^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+][0-9]+)?|\.[0-9_]+(?:[eE][-+][0-9]+)?|[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"#)

    static func matches(_ re: NSRegularExpression, _ s: String) -> Bool {
        re.firstMatch(in: s, range: NSRange(location: 0, length: (s as NSString).length)) != nil
    }

    static func resolve(_ s: String) -> PlanValue {
        if matches(nullRE, s) { return .null }
        if matches(boolRE, s) { return .bool(["yes", "true", "on"].contains(s.lowercased())) }
        if matches(intRE, s), let v = constructInt(s) { return .int(v) }
        if matches(floatRE, s), let v = constructFloat(s) { return .float(v) }
        return .string(s)
    }

    static func constructInt(_ raw: String) -> Int? {
        var v = raw.replacingOccurrences(of: "_", with: "")
        var sign = 1
        if v.first == "-" { sign = -1; v.removeFirst() } else if v.first == "+" { v.removeFirst() }
        if v == "0" { return 0 }
        if v.hasPrefix("0b") { return Int(v.dropFirst(2), radix: 2).map { sign * $0 } }
        if v.hasPrefix("0x") { return Int(v.dropFirst(2), radix: 16).map { sign * $0 } }
        if v.hasPrefix("0") { return Int(v.dropFirst(1), radix: 8).map { sign * $0 } }
        if v.contains(":") {
            var base = 1, value = 0
            for part in v.split(separator: ":").reversed() {
                guard let d = Int(part) else { return nil }
                value += d * base; base *= 60
            }
            return sign * value
        }
        return Int(v).map { sign * $0 }
    }

    static func constructFloat(_ raw: String) -> Double? {
        var v = raw.replacingOccurrences(of: "_", with: "").lowercased()
        var sign = 1.0
        if v.first == "-" { sign = -1; v.removeFirst() } else if v.first == "+" { v.removeFirst() }
        if v == ".inf" { return sign * .infinity }
        if v == ".nan" { return .nan }
        if v.contains(":") {
            var base = 1.0, value = 0.0
            for part in v.split(separator: ":").reversed() {
                guard let d = Double(part) else { return nil }
                value += d * base; base *= 60
            }
            return sign * value
        }
        return Double(v).map { sign * $0 }
    }
}
