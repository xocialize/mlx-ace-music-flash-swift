// V2 lanes T (tokenizers), C (contract) and L (language identification) against oracle/v2/text.json
// (MEASUREMENTS.md, "Gates: V2", goldens 1-3).
//
//   flash-gates text --oracle <port>/oracle/v2 --weights <ACE-Music-V1-Flash dir> [--out <receipt.json>]

import ACEMusicFlashCore
import Foundation

func planValue(_ any: Any?) -> PlanValue {
    guard let any, !(any is NSNull) else { return .null }
    if let n = any as? NSNumber {
        if CFGetTypeID(n) == CFBooleanGetTypeID() { return .bool(n.boolValue) }
        let t = String(cString: n.objCType)
        return (t == "d" || t == "f") ? .float(n.doubleValue) : .int(n.intValue)
    }
    if let s = any as? String {
        // jsonable() writes non-finite floats as their repr
        if s == "nan" { return .float(.nan) }
        return .string(s)
    }
    return .other("\(any)")
}

func sameValue(_ a: PlanValue, _ b: PlanValue) -> Bool {
    if case .float(let x) = a, case .float(let y) = b, x.isNaN, y.isNaN { return true }
    return a == b
}

func describe(_ d: [String: PlanValue]) -> String {
    d.keys.sorted().map { "\($0)=\(d[$0]!)" }.joined(separator: ", ")
}

/// A golden outcome {"value": …} or {"error": "ValueError"} against a Swift result.
func outcomeMatches<T>(_ golden: [String: Any], _ body: () throws -> T, _ same: (T, Any) -> Bool) -> (Bool, String) {
    do {
        let v = try body()
        guard let g = golden["value"] else { return (false, "Swift returned \(v), golden error \(golden["error"] ?? "?")") }
        return (same(v, g), "\(v)")
    } catch let e as ContractError {
        let want = golden["error"] as? String
        return (want == e.pythonClass, "Swift \(e.pythonClass), golden \(want ?? "a value")")
    } catch {
        return (false, "Swift error \(error)")
    }
}

func runText() throws {
    guard let oraclePath = arg("--oracle"), let weightsPath = arg("--weights") else {
        print("need --oracle <port>/oracle/v2 and --weights <dir>"); exit(2)
    }
    let root = URL(fileURLWithPath: oraclePath), weights = URL(fileURLWithPath: weightsPath)
    let doc = try JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("text.json"))) as! [String: Any]
    let T = doc["T"] as! [String: Any], Cg = doc["C"] as! [String: Any], L = doc["L"] as! [[String: Any]]
    let lmTok = try BPETokenizer(directory: weights.appendingPathComponent("lm"))
    let ditTok = try BPETokenizer(directory: weights.appendingPathComponent("dit/tokenizer"))
    let langid = try LanguageIdentifier(directory: root.appendingPathComponent("langid"))

    // ---- T
    var bad: [String] = []
    var n = 0
    for row in T["rows"] as! [[String: Any]] {
        let id = row["id"] as! String
        for (field, textKey) in [("ids", "chat")] {
            n += 1
            if lmTok.encode(row[textKey] as! String, addSpecialTokens: false) != (row[field] as! [Int]) { bad.append("\(id).\(field)") }
        }
    }
    record("T tokenizers", "LM: 12 rows' stage-1 chat prompts", bad.isEmpty, "\(n - bad.count)/\(n) id-exact \(bad.prefix(4))")
    // plan / score texts: the golden holds ids only, encoded from V0's texts; the texts are in C's goldens.
    bad = []; n = 0
    let pc = Cg["parse_cot_metadata"] as! [String: [String: Any]]
    let abc = Cg["completed_abc_prefix"] as! [String: [String: Any]]
    for row in T["rows"] as! [[String: Any]] {
        let id = row["id"] as! String
        if let plan = pc["v0.\(id)"]?["text"] as? String {
            n += 1; if lmTok.encode(plan, addSpecialTokens: false) != (row["plan_ids"] as! [Int]) { bad.append("\(id).plan") }
        }
        if let score = abc["\(id)@1.0"]?["text"] as? String {
            n += 1; if lmTok.encode(score, addSpecialTokens: false) != (row["abc_ids"] as! [Int]) { bad.append("\(id).abc") }
        }
    }
    record("T tokenizers", "LM: V0 plans and scores", bad.isEmpty, "\(n - bad.count)/\(n) id-exact \(bad.prefix(4))")
    bad = []; n = 0
    for (k, v) in (T["prefixes"] as! [String: [String: Any]]).sorted(by: { $0.key < $1.key }) {
        n += 1; if lmTok.encode(v["text"] as! String, addSpecialTokens: false) != (v["ids"] as! [Int]) { bad.append(k) }
    }
    for (k, v) in (T["decode"] as! [String: [String: Any]]).sorted(by: { $0.key < $1.key }) {
        n += 1; if lmTok.decode(v["ids"] as! [Int]) != (v["text"] as! String) { bad.append("decode \(k)") }
    }
    for (tok, id) in T["special"] as! [String: Int] {
        n += 1; if lmTok.addedTokens[tok] != id { bad.append("special \(tok)") }
    }
    record("T tokenizers", "LM: rollout prefixes, decode, special ids", bad.isEmpty, "\(n - bad.count)/\(n) exact \(bad.prefix(4))")
    bad = []; n = 0
    for (k, v) in (T["dit"] as! [String: [String: Any]]).sorted(by: { $0.key < $1.key }) {
        let texts = v["texts"] as! [String], ids = v["ids"] as! [[Int]]
        for (j, limit) in [512, 2048].enumerated() {
            n += 1
            if ditTok.encode(texts[j], addSpecialTokens: true, maxLength: limit) != ids[j] { bad.append("\(k).\(j)") }
        }
    }
    record("T tokenizers", "DiT: 14 conditions' caption and lyric texts", bad.isEmpty, "\(n - bad.count)/\(n) id-exact \(bad.prefix(4))")

    // ---- C
    func group(_ name: String, _ items: [(String, Bool, String)]) {
        let failed = items.filter { !$0.1 }
        record("C contract", name, failed.isEmpty,
               "\(items.count - failed.count)/\(items.count) exact" + (failed.isEmpty ? "" : "; e.g. \(failed.prefix(3).map { "\($0.0): \($0.2.prefix(160))" })"))
    }
    let rows = (T["rows"] as! [[String: Any]])
    // the chat text itself: Contract.stageChat on the prompts file
    let prompts = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: arg("--prompts")
        ?? root.appendingPathComponent("../../../acestep-eval/cues/prompts.json").path))) as! [String: Any]
    var chatItems: [(String, Bool, String)] = []
    let promptRows = prompts["prompts"] as! [[String: Any]]
    let userGold = Dictionary(uniqueKeysWithValues: (Cg["prepare_user_prompt"] as! [[String: Any]]).map { ($0["id"] as! String, $0["value"] as! String) })
    for (p, row) in zip(promptRows, rows) {
        let id = p["id"] as! String
        let caption = p["caption"] as! String, lyrics = p["lyrics"] as! String
        let user = (try? Contract.prepareUserPrompt(caption: caption, lyrics: lyrics)) ?? "<error>"
        let chat = (try? Contract.stageChat(caption: caption, lyrics: lyrics, useABC: true)) ?? "<error>"
        chatItems.append(("\(id) user", user == userGold[id], user))
        chatItems.append(("\(id) chat", chat == (row["chat"] as! String), chat))
    }
    group("prepare_user_prompt / build_chat_prompt (12 rows)", chatItems)
    let edge = Cg["prepare_user_prompt_edge"] as! [String: [String: Any]]
    let edgeInputs: [String: (String, String)] = [
        "instrumental_tags": ("Lo-fi beat", "[Intro]\n[Outro]\n\n[*]"),
        "timed_tags": ("Lo-fi beat", "[00:12] [Verse]\n"),
        "crlf": ("  Caption  ", "line one \r\n  line two\rthree"),
        "empty_caption": ("   ", "words"),
        "long": (String(repeating: "c", count: 3000), String(repeating: "l", count: 3000)),
    ]
    group("prepare_user_prompt edge cases", edge.keys.sorted().map { k in
        let (c, l) = edgeInputs[k]!
        let (ok, d) = outcomeMatches(edge[k]!, { try Contract.prepareUserPrompt(caption: c, lyrics: l) }) { $0 == ($1 as? String) }
        return (k, ok, d)
    })
    group("parse_cot_metadata (12 V0, 2 reference, 14 adversarial)", pc.keys.sorted().map { k in
        let g = pc[k]!
        var text = g["text"] as! String
        var completeOK = true
        if k.hasPrefix("adv.") {
            let (plan, complete) = Contract.extractCot(text)
            text = plan
            completeOK = complete == (g["complete"] as! Bool)
        }
        let (ok, d) = outcomeMatches(g, { try Contract.parseCotMetadata(text) }) { mine, gold in
            guard let gd = gold as? [String: Any], Set(gd.keys) == Set(mine.keys) else { return false }
            return gd.allSatisfy { sameValue(mine[$0.key]!, planValue($0.value)) }
        }
        return (k, ok && completeOK, d)
    })
    let gp = Cg["given_plan_prefix"] as! [String: [String: Any]]
    group("given_plan_prefix (8 cases)", gp.keys.sorted().map { k in
        let g = gp[k]!
        let v = Contract.givenPlanPrefix(g["text"] as! String, given: g["given"] as! [String: String])
        return (k, v == (g["value"] as? String), v ?? "nil")
    })
    let rc = Cg["replace_cot"] as! [String: [String: Any]]
    let rcCall: [String: (String) throws -> String] = [
        "duration_plain": { try Contract.replaceCotDuration($0, duration: 600, unitsPerSecond: 1) },
        "duration_units2": { try Contract.replaceCotDuration($0, duration: 31, unitsPerSecond: 2) },
        "duration_quoted": { try Contract.replaceCotDuration($0, duration: 30, unitsPerSecond: 1) },
        "duration_absent": { try Contract.replaceCotDuration($0, duration: 30, unitsPerSecond: 1) },
        "duration_duplicate": { try Contract.replaceCotDuration($0, duration: 30, unitsPerSecond: 1) },
        "field_folded": { try Contract.replaceCotField($0, key: "caption", value: "new caption") },
    ]
    group("replace_cot_duration / replace_cot_field (6 cases)", rc.keys.sorted().map { k in
        let g = rc[k]!
        let text = g["text"] as! String
        let (ok, d) = outcomeMatches(g, { try rcCall[k]!(text) }) { $0 == ($1 as? String) }
        return (k, ok, d)
    })
    let seeds = Cg["cot_retry_seed"] as! [Int]
    group("cot_retry_seed", [("0...4", (0 ..< 5).map { Contract.cotRetrySeed(1004, $0) } == seeds, "\(seeds)")])
    group("completed_abc_prefix (72 cuts)", abc.keys.sorted().map { k in
        let v = Contract.completedABCPrefix(abc[k]!["text"] as! String)
        return (k, v == (abc[k]!["value"] as! String), String(v.suffix(40)))
    })
    let cgb = Cg["code_generation_budget"] as! [String: [String: Any]]
    group("code_generation_budget (11 values)", cgb.keys.sorted().map { k in
        let x = Double(k) ?? .nan
        let (ok, d) = outcomeMatches(cgb[k]!, { try Contract.codeGenerationBudget(x) }) { $0 == ($1 as? Int) }
        return (k, ok, d)
    })
    let acgb = Cg["automatic_code_generation_budget"] as! [String: [String: Any]]
    group("automatic_code_generation_budget (11 cases)", acgb.keys.sorted().map { k in
        let g = acgb[k]!
        var meta: [String: PlanValue] = [:]
        for (mk, mv) in g["meta"] as! [String: Any] { meta[mk] = planValue(mv) }
        let units = g["units"] as! Int
        let (ok, d) = outcomeMatches(g, { try Contract.automaticCodeGenerationBudget(meta, unitsPerSecond: units) }) { mine, gold in
            guard let a = gold as? [Any], a.count == 2 else { return false }
            return mine.0 == (a[0] as? Int) && mine.1 == (a[1] as? NSNumber)?.doubleValue
        }
        return (k, ok, d)
    })
    let fc = Cg["format_condition"] as! [String: [String: Any]]
    group("format_condition (12 V0, 2 reference)", fc.keys.sorted().map { k in
        let g = fc[k]!, c = g["condition"] as! [String: Any], want = g["value"] as! [String]
        let cond = DiTCondition(caption: c["caption"] as! String, lyrics: c["lyrics"] as! String,
                                durationSeconds: (c["duration_seconds"] as! NSNumber).doubleValue,
                                bpm: planValue(c["bpm"]), timesignature: planValue(c["timesignature"]),
                                keyscale: planValue(c["keyscale"]), vocalLanguage: planValue(c["vocal_language"]),
                                captionSource: c["caption_source"] as? String ?? "cot")
        let (p, l) = Conditions.format(cond, identifier: langid)
        return (k, p == want[0] && l == want[1], p == want[0] ? String(l.prefix(60)) : String(p.suffix(160)))
    })
    let dl = Cg["dit_language"] as! [String: String]
    let lyrics0 = promptRows[0]["lyrics"] as! String
    group("dit_language (7 planned values + instrumental)", dl.keys.sorted().map { k -> (String, Bool, String) in
        let planned: PlanValue = k == "None" ? .null : .string(String(k.dropFirst().dropLast()))
        let v = Conditions.ditLanguage(planned, lyrics: lyrics0, identifier: langid)
        return (k, v == dl[k]!, v)
    } + [("instrumental", Conditions.ditLanguage(.string("en"), lyrics: "[Intro]\n[Outro]", identifier: langid)
            == (Cg["dit_language_instrumental"] as! String), "")])

    // ---- L
    var lBad: [String] = [], excluded: [String] = []
    var worst = 0.0
    for g in L {
        let name = g["name"] as! String
        let r = langid.classify(g["words"] as! String)
        let margin = (g["margin"] as! NSNumber).doubleValue
        let dit = Conditions.ditLanguage(.null, lyrics: g["text"] as! String, identifier: langid)
        if margin < 1e-2 { excluded.append(name); continue }
        let dp = abs(r.probability - (g["probability"] as! NSNumber).doubleValue)
        worst = max(worst, dp)
        if r.language != (g["language"] as! String) || dit != (g["dit_language"] as! String) || dp > 1e-3 {
            lBad.append("\(name): \(r.language)/\(dit) p=\(r.probability) vs \(g["language"]!) p=\(g["probability"]!)")
        }
    }
    record("L langid", "60 strings", lBad.isEmpty,
           "\(L.count - lBad.count - excluded.count)/\(L.count - excluded.count) agree (excluded near-ties \(excluded.count)); probability max |Δ| \(String(format: "%.2e", worst))"
               + (lBad.isEmpty ? "" : "; e.g. \(lBad.prefix(3))"))

    let pass = checks.allSatisfy(\.pass)
    print("\nT/C/L \(pass ? "PASS" : "FAIL"): \(checks.filter(\.pass).count)/\(checks.count) checks")
    writeReceipt(arg("--out"))
    exit(pass ? 0 : 1)
}
