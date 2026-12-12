// V2 lanes E (text towers), N (velocity) and W (window solve) against oracle/v2/<case>/<tag>/{e,n,w}.safetensors
// (MEASUREMENTS.md, "Gates: V2", goldens 7–9).
//
//   flash-gates dit --oracle <port>/oracle/v2 --weights <dir> --prompts <prompts.json> --tag fp32|shipped [--out <r.json>]
//
// E: the prompt and lyric tower outputs, `text`, `null`; relL2 ≤ 1e-3 each.
// N: generate's velocity at (window 0, 1) × (grid index 0, 7), evaluated on upstream's recorded solver state with
//    upstream's reference; relL2 ≤ 1e-3 each.
// W: each window's generate with upstream's reference and upstream's recorded noise (golden 9); relL2 ≤ 1e-3 per window,
//    the locked prefix bit-equal to the reference. Whether Swift's own key(seed) noise equals the recorded noise is
//    reported, not gated (it differs by 1 ULP at 81 of 98 304 values between MLX 0.32.5 and 0.33.2).
// fp32 is gated; shipped (bf16 DiT) is reported.

import ACEMusicFlashCore
import Foundation
import MLX

struct AudioCase {
    let name: String
    let tokens: [Int]
    let condition: DiTCondition
    let seed: Int
}

func ditCondition(_ c: [String: Any]) -> DiTCondition {
    DiTCondition(caption: c["caption"] as! String, lyrics: c["lyrics"] as! String,
                 durationSeconds: (c["duration_seconds"] as! NSNumber).doubleValue,
                 bpm: planValue(c["bpm"]), timesignature: planValue(c["timesignature"]),
                 keyscale: planValue(c["keyscale"]), vocalLanguage: planValue(c["vocal_language"]),
                 captionSource: c["caption_source"] as? String ?? "cot")
}

func loadAudioCase(_ root: URL, _ name: String, prompts: [[String: Any]]) throws -> AudioCase {
    let doc = try JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("\(name)/rollout.json"))) as! [String: Any]
    let rowID = doc["row_id"] as! String
    let row = prompts.first { ($0["id"] as! String) == rowID }!
    return AudioCase(name: name, tokens: doc["music_tokens"] as! [Int], condition: ditCondition(doc["condition"] as! [String: Any]),
                     seed: (row["seed"] as! NSNumber).intValue)
}

func loadPrompts() throws -> [[String: Any]] {
    guard let p = arg("--prompts") else { print("need --prompts <prompts.json>"); exit(2) }
    let doc = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: p))) as! [String: Any]
    return doc["prompts"] as! [[String: Any]]
}

func f2(_ x: Float) -> String { String(format: "%.2e", x) }

func runDiT() throws {
    guard let oraclePath = arg("--oracle"), let weightsPath = arg("--weights"), let tag = arg("--tag") else {
        print("need --oracle, --weights, --prompts, --tag"); exit(2)
    }
    let gated = tag == "fp32"
    let root = URL(fileURLWithPath: oraclePath), weights = URL(fileURLWithPath: weightsPath)
    let prompts = try loadPrompts()
    let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("meta_audio.json"))) as! [String: Any]
    let identifier = try LanguageIdentifier(directory: root.appendingPathComponent("langid"))
    let dit = try FlashDiT(directory: weights.appendingPathComponent("dit"), identifier: identifier)
    if gated { dit.castFloat32() }
    let rule = { (lane: String) in gated ? lane : "\(lane) shipped (reported)" }

    // the solver grid against upstream's
    let goldGrid = (meta["grid"] as! [NSNumber]).map(\.doubleValue)
    let grid = dit.grid(steps: 15)
    record(rule("W solve"), "time grid", gated ? grid == goldGrid : true, grid == goldGrid ? "16 values equal" : "differs: \(grid)")

    for name in ["folk", "ballad"] {
        let c = try loadAudioCase(root, name, prompts: prompts)
        let dir = root.appendingPathComponent("\(name)/\(tag)")
        // ---- E
        let e = try loadArrays(url: dir.appendingPathComponent("e.safetensors"))
        let (prompt, lyric) = dit.conditions(c.condition)
        let (text, null) = dit.textSequences(prompt: prompt, lyric: lyric)
        eval(prompt, lyric, text, null)
        for (k, mine) in [("prompt", prompt), ("lyric", lyric), ("text", text), ("null", null)] {
            let g = e[k]!
            let shapeOK = g.shape == mine.shape
            let r = shapeOK ? relL2(mine, g) : .infinity
            record(rule("E text"), "\(name) \(k)", gated ? (shapeOK && r <= 1e-3) : true,
                   shapeOK ? "\(mine.shape): relL2 \(f2(r))" : "shape \(mine.shape) vs \(g.shape)")
        }
        // ---- N and W
        let n = try loadArrays(url: dir.appendingPathComponent("n.safetensors"))
        let wg = try loadArrays(url: dir.appendingPathComponent("w.safetensors"))
        let schedule = (meta["schedule"] as! [String: Any])["\(name)/\(tag)"] as! [[String: Any]]
        for (i, s) in schedule.enumerated() where s["start"] != nil {
            let start = s["start"] as! Int, end = s["end"] as! Int, redo = s["redo"] as! Int
            let ids = Array(c.tokens[start ..< end])
            let reference = wg["w\(i).reference"]!
            let recorded = wg["w\(i).noise"]!
            let win = dit.window(ids: ids, condition: c.condition, seed: c.seed, noise: recorded)
            let own = MLXRandom.normal([FlashDiT.windowFrames, 128], key: MLXRandom.key(UInt64(c.seed)))
            let noiseEqual = arrayEqual(own, recorded).item(Bool.self)
            if i < 2 {
                for idx in [0, 7] {
                    guard let x = n["w\(i).i\(idx).x"], let v = n["w\(i).i\(idx).v"] else { continue }
                    let mine = dit.velocity(win, reference: reference, locked: reference.dim(0) - redo, state: x,
                                            time: goldGrid[idx])
                    eval(mine)
                    let r = relL2(mine, v)
                    record(rule("N velocity"), "\(name) window \(i) grid \(idx)", gated ? r <= 1e-3 : true, "relL2 \(f2(r))")
                }
            }
            let t0 = Date()
            let latent = dit.generate(ids: ids, condition: c.condition, reference: reference, seed: c.seed, redo: redo, steps: 15,
                                      noise: wg["w\(i).noise"]!)
            let golden = wg["w\(i).latent"]!
            let locked = reference.dim(0) - redo
            let lockedEqual = locked == 0 || arrayEqual(latent[..<locked], reference[..<locked]).item(Bool.self)
            let r = relL2(latent, golden)
            record(rule("W solve"), "\(name) window \(i) [\(start), \(end)) redo \(redo)",
                   gated ? (r <= 1e-3 && lockedEqual && latent.shape == golden.shape) : true,
                   "relL2 \(f2(r)); locked \(locked) rows \(lockedEqual ? "bit-equal" : "DIFFER"); recorded noise in; "
                       + "Swift's own key(seed) noise \(noiseEqual ? "bit-equal" : "differs (reported)")"
                       + String(format: "; %.1f s", Date().timeIntervalSince(t0)))
            MLX.GPU.clearCache()
        }
    }
    let pass = checks.allSatisfy(\.pass)
    print("\nE/N/W \(tag) \(pass ? "PASS" : "FAIL"): \(checks.filter(\.pass).count)/\(checks.count) checks")
    writeReceipt(arg("--out"))
    exit(pass ? 0 : 1)
}

/// Diagnostic, not a gate: velocity at each of upstream's recorded solver evaluations (oracle/probe_w_steps.py).
func runProbeW() throws {
    let root = URL(fileURLWithPath: arg("--oracle")!), weights = URL(fileURLWithPath: arg("--weights")!)
    let prompts = try loadPrompts()
    let identifier = try LanguageIdentifier(directory: root.appendingPathComponent("langid"))
    let dit = try FlashDiT(directory: weights.appendingPathComponent("dit"), identifier: identifier)
    dit.castFloat32()
    let c = try loadAudioCase(root, "folk", prompts: prompts)
    let rec = try loadArrays(url: root.appendingPathComponent("probe/folk_w0_steps.safetensors"))
    let info = try JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("probe/folk_w0_steps.json"))) as! [[String: Any]]
    let win = dit.window(ids: Array(c.tokens[0 ..< 256]), condition: c.condition, seed: c.seed)
    let empty = MLXArray.zeros([0, 128])
    for (i, e) in info.enumerated() {
        let t = (e["t"] as! NSNumber).doubleValue
        let v = dit.velocity(win, reference: empty, locked: 0, state: rec["e\(i).x"]!, time: t)
        eval(v)
        print("eval \(i) index \(e["index"]!) midpoint \(e["midpoint"]!) t \(t): velocity relL2 \(f2(relL2(v, rec["e\(i).v"]!)))")
    }
    // the Swift solve, its state against upstream's state at each evaluation
    var k = 0
    let latent = dit.generate(ids: Array(c.tokens[0 ..< 256]), condition: c.condition, reference: empty, seed: c.seed, redo: 0,
                              steps: 15, noise: rec["e0.x"]!) { index, time, x, v in
        while k < info.count, (info[k]["midpoint"] as! Bool) { k += 1 }
        print("solve index \(index): state relL2 \(f2(relL2(x, rec["e\(k).x"]!))), velocity relL2 \(f2(relL2(v, rec["e\(k).v"]!)))")
        k += 1
    }
    print("latent relL2 \(f2(relL2(latent, rec["latent"]!)))")
}
