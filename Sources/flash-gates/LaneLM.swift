// V2 lanes P (looped LM, teacher-forced) and K (cached decoding) against oracle/v2/<case>/<tag>/p_logits.safetensors
// (MEASUREMENTS.md, "Gates: V2", goldens 4 and 5).
//
//   flash-gates lm --oracle <port>/oracle/v2 --weights <dir> --tag fp32|shipped [--out <receipt.json>]
//
// P: for every sample() call, one forward with no cache over prefix + the call's ids, under the call's head; the logits
//    at the golden positions. Rule (fp32): relL2 ≤ 1e-3 per call on the golden's finite entries, the same -inf pattern,
//    100 % argmax outside positions whose golden top-2 margin is below 1e-3.
// K: prefill prefix + starting ids, then up to 31 generated ids one at a time through the caches; each step against
//    P's one-shot golden row. Same rule (fp32).
// The shipped tag (bf16) is reported against upstream's bf16 goldens, with no rule.

import ACEMusicFlashCore
import Foundation
import MLX

struct PositionsJSON: Decodable {}

func argmaxAndMargin(_ golden: MLXArray) -> (MLXArray, MLXArray) {
    let g = golden.asType(.float32)
    let idx = argMax(g, axis: -1)
    let top = g.max(axis: -1)
    let cols = MLXArray(Int32(0) ..< Int32(g.dim(-1)))
    let rest = which(cols.reshaped([1, -1]) .== idx.reshaped([-1, 1]).asType(.int32), MLXArray(-Float.infinity), g)
    return (idx, top - rest.max(axis: -1))
}

struct RowCompare {
    var rel: Float
    var infPatternOK: Bool
    var argmaxBad: [Int]
    var nearTies: [Int]
}

func compareRows(_ mine: MLXArray, _ golden: MLXArray) -> RowCompare {
    let rel = relL2(mine, golden)
    let gInf = isFinite(golden.asType(.float32)) .== MLXArray(false)
    let mInf = isFinite(mine.asType(.float32)) .== MLXArray(false)
    let patternOK = all(gInf .== mInf).item(Bool.self)
    let (gIdx, margin) = argmaxAndMargin(golden)
    let mIdx = argMax(mine.asType(.float32), axis: -1)
    let g = gIdx.asArray(Int32.self), m = mIdx.asArray(Int32.self), mg = margin.asArray(Float.self)
    var bad: [Int] = [], ties: [Int] = []
    for r in 0 ..< g.count {
        if mg[r] < 1e-3 { ties.append(r); continue }
        if g[r] != m[r] { bad.append(r) }
    }
    return RowCompare(rel: rel, infPatternOK: patternOK, argmaxBad: bad, nearTies: ties)
}

func runLM() throws {
    guard let oraclePath = arg("--oracle"), let weightsPath = arg("--weights"), let tag = arg("--tag") else {
        print("need --oracle, --weights, --tag fp32|shipped"); exit(2)
    }
    let gated = tag == "fp32"
    let root = URL(fileURLWithPath: oraclePath), weights = URL(fileURLWithPath: weightsPath)
    let t0 = Date()
    let lm = try FlashLanguageModel(directory: weights.appendingPathComponent("lm"))
    if gated { lm.setParameterDType(.float32) }
    print("loaded LM (\(tag)) in \(String(format: "%.1f", Date().timeIntervalSince(t0))) s")

    for name in ["folk", "ballad"] {
        let dir = root.appendingPathComponent(name)
        let rollout = try loadRollout(dir)
        let doc = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("rollout.json"))) as! [String: Any]
        let range = rollout.music_token_range
        let textLimit = doc["text_limit"] as! Int, stopIDs = doc["stop_ids"] as! [Int]
        let golden = try loadArrays(url: dir.appendingPathComponent("\(tag)/p_logits.safetensors"))
        let positions = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("\(tag)/p_positions.json"))) as! [[Int]]
        for (i, call) in rollout.calls.enumerated() {
            let restriction = FlashLanguageModel.stageRestriction(call.stage, musicRange: range[0] ... range[1],
                                                                  textLimit: textLimit, stopIDs: stopIDs)
            let key = call.stage == "music" ? "scored" : "full"
            guard let gold = golden["c\(i).\(key)"], let goldFull = golden["c\(i).full"] else {
                record("P \(tag)", "\(name) c\(i)", false, "golden missing"); continue
            }
            // ---- P
            let tp = Date()
            let seq = MLXArray((call.prefix + call.ids_after).map { Int32($0) }).reshaped([1, -1])
            let pos = MLXArray(positions[i].map { Int32($0) })
            let hidden = lm.hidden(seq)
            let out = lm.head(hidden[0..., pos], restriction: restriction)
            let mine = (call.stage == "music" ? out.scored! : out.logits)[0]
            eval(mine, out.logits)
            var c = compareRows(mine, gold)
            let fullPattern = compareRows(out.logits[0], goldFull).infPatternOK
            c.infPatternOK = c.infPatternOK && fullPattern
            let pPass = c.rel <= 1e-3 && c.infPatternOK && c.argmaxBad.isEmpty
            let pDetail = "\(call.stage), \(positions[i].count) positions over \(seq.dim(1)) tokens: relL2 \(String(format: "%.2e", c.rel)); "
                + "argmax \(positions[i].count - c.nearTies.count - c.argmaxBad.count)/\(positions[i].count - c.nearTies.count)"
                + (c.nearTies.isEmpty ? "" : " (near-ties excluded \(c.nearTies.count))")
                + (c.infPatternOK ? "" : "; -inf pattern differs") + (c.argmaxBad.isEmpty ? "" : "; argmax differs at rows \(c.argmaxBad.prefix(5))")
                + String(format: "; %.1f s", Date().timeIntervalSince(tp))
            record(gated ? "P LM" : "P shipped (reported)", "\(name) c\(i)", gated ? pPass : true, pDetail)

            // ---- K
            let tk = Date()
            let caches = lm.makeCaches()
            let ctx = call.prefix + call.ids_before
            let gen = Array(call.ids_after.dropFirst(call.ids_before.count))
            var rows: [MLXArray] = []
            var h = lm.hidden(MLXArray(ctx.map { Int32($0) }).reshaped([1, -1]), caches: caches)
            var o = lm.head(h[0..., (h.dim(1) - 1)...], restriction: restriction)
            rows.append((call.stage == "music" ? o.scored! : o.logits).reshaped([1, -1]))
            eval(rows.last!)
            for t in gen.prefix(31) {
                h = lm.hidden(MLXArray([Int32(t)]).reshaped([1, 1]), caches: caches)
                o = lm.head(h, restriction: restriction)
                rows.append((call.stage == "music" ? o.scored! : o.logits).reshaped([1, -1]))
                eval(rows.last!)
            }
            let k = concatenated(rows, axis: 0)
            let n = rows.count
            var worst: Float = 0
            for r in 0 ..< n { worst = max(worst, relL2(k[r], gold[r])) }
            let kc = compareRows(k, gold[0 ..< n])
            let kPass = worst <= 1e-3 && kc.argmaxBad.isEmpty && kc.infPatternOK
            let kDetail = "\(n) cached steps: worst step relL2 \(String(format: "%.2e", worst)); argmax \(n - kc.nearTies.count - kc.argmaxBad.count)/\(n - kc.nearTies.count)"
                + (kc.argmaxBad.isEmpty ? "" : "; argmax differs at steps \(kc.argmaxBad.prefix(5))")
                + (kc.infPatternOK ? "" : "; -inf pattern differs")
                + String(format: "; %.1f s", Date().timeIntervalSince(tk))
            record(gated ? "K cached" : "K shipped (reported)", "\(name) c\(i)", gated ? kPass : true, kDetail)
            MLX.GPU.clearCache()
        }
    }
    let pass = checks.allSatisfy(\.pass)
    print("\nP/K \(tag) \(pass ? "PASS" : "FAIL"): \(checks.filter(\.pass).count)/\(checks.count) checks")
    writeReceipt(arg("--out"))
    exit(pass ? 0 : 1)
}
