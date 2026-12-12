// V2's reported rollout R and the real render (MEASUREMENTS.md, "Gates: V2": "Reported beside the gate" and "V2 PASSES
// when … a real render passes").
//
//   flash-gates rollout --oracle <port>/oracle/v2 --weights <dir> --prompts <prompts.json> [--out <r>]
//       Swift's shipped-tier (bf16) target-only stages for folk and ballad at 32 s, against the reference rollouts:
//       the first divergence index per sample() call. Reported, never gated.
//   flash-gates render --weights <dir> --prompts <prompts.json> --row p04_folk --duration 120 --out-dir <dir>
//                      [--reference <rollout.json>] [--out <r>]
//       The whole Swift pipeline at the shipped tier, drafter off: the three stages, the bf16 DiT, the portable fp16
//       decoder and the timeline, then upstream's write_wav. Passes when it terminates on the end token or the limit
//       and writes finite 48 kHz stereo with the output gain; records footprints and stage wall-clock.

import ACEMusicFlashCore
import Darwin
import Foundation
import MLX

struct Footprint {
    static func now() -> (current: UInt64, peak: UInt64) {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
        }
        return kr == KERN_SUCCESS ? (info.phys_footprint, info.ledger_phys_footprint_peak > 0 ? UInt64(info.ledger_phys_footprint_peak) : info.phys_footprint) : (0, 0)
    }
    static func gib(_ b: UInt64) -> String { String(format: "%.2f GiB", Double(b) / 1_073_741_824) }
    static func gib(_ b: Int) -> String { gib(UInt64(max(0, b))) }
}

func firstDivergence(_ a: [Int], _ b: [Int]) -> Int? {
    for i in 0 ..< min(a.count, b.count) where a[i] != b[i] { return i }
    return a.count == b.count ? nil : min(a.count, b.count)
}

func describeCalls(_ mine: [StageCall], _ reference: [[String: Any]]) -> [String] {
    var lines: [String] = []
    for (i, c) in mine.enumerated() {
        var line = "call \(i) \(c.stage) seed \(c.seed): \(c.generated.count) tokens, \(c.reason)"
            + (c.stop.map { " (\($0))" } ?? "") + String(format: ", %.1f s (%.1f tok/s)", c.seconds, Double(c.generated.count) / max(c.seconds, 1e-9))
        if i < reference.count {
            let r = reference[i]
            let refGenerated = r["generated"] as! [Int]
            let samePrefix = (r["prefix"] as! [Int]) == c.prefix && (r["ids_before"] as! [Int]) == c.idsBefore
            let d = firstDivergence(c.generated, refGenerated)
            line += "; reference \(r["stage"]!) \(refGenerated.count) tokens; prefix \(samePrefix ? "same" : "differs"); "
                + (d.map { "first divergence at token \($0)" } ?? "identical")
        } else {
            line += "; no reference call"
        }
        lines.append(line)
    }
    if reference.count > mine.count { lines.append("reference has \(reference.count - mine.count) more call(s)") }
    return lines
}

func loadStages(_ weights: URL) throws -> FlashStages {
    let tokenizer = try BPETokenizer(directory: weights.appendingPathComponent("lm"))
    let lm = try FlashLanguageModel(directory: weights.appendingPathComponent("lm"))
    return try FlashStages(lm: lm, tokenizer: tokenizer)
}

func runRollout() throws {
    guard let oraclePath = arg("--oracle"), let weightsPath = arg("--weights") else { print("need --oracle, --weights"); exit(2) }
    let root = URL(fileURLWithPath: oraclePath)
    let prompts = try loadPrompts()
    let stages = try loadStages(URL(fileURLWithPath: weightsPath))
    var divergences: [[String: Any]] = []
    for name in ["folk", "ballad"] {
        let doc = try JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("\(name)/rollout.json"))) as! [String: Any]
        let row = prompts.first { ($0["id"] as! String) == doc["row_id"] as! String }!
        let options = doc["options"] as! [String: Any]
        let t0 = Date()
        let result = try stages.run(caption: row["caption"] as! String, lyrics: row["lyrics"] as! String,
                                    seed: (row["seed"] as! NSNumber).intValue,
                                    duration: (options["duration"] as! NSNumber).doubleValue,
                                    maxDuration: (options["max_duration"] as! NSNumber).doubleValue)
        let lines = describeCalls(result.calls, doc["calls"] as! [[String: Any]])
        let refTokens = doc["music_tokens"] as! [Int]
        let d = firstDivergence(result.musicTokens, refTokens)
        record("R rollout (reported)", name, true,
               "\(result.calls.count) calls, \(result.musicTokens.count) music tokens; music tokens "
                   + (d.map { "first differ at \($0)" } ?? "identical") + String(format: "; %.1f s", Date().timeIntervalSince(t0)))
        for l in lines { print("    \(l)") }
        // The production sampler itself on each reference call's own prefix and starting ids, and the hand-offs
        // (plan → score prompt → music prompt) rebuilt from the reference's text through `run`'s code path.
        let refCalls = doc["calls"] as! [[String: Any]]
        let chatText = try Contract.stageChat(caption: row["caption"] as! String, lyrics: row["lyrics"] as! String, useABC: true)
        for (i, r) in refCalls.enumerated() {
            var ids = r["ids_before"] as! [Int]
            let (reason, stop) = stages.sample(stage: r["stage"] as! String, prefix: r["prefix"] as! [Int], ids: &ids,
                                               seed: (r["seed"] as! NSNumber).intValue, limit: (r["limit"] as! NSNumber).intValue)
            let generated = Array(ids[(r["ids_before"] as! [Int]).count...])
            let d = firstDivergence(generated, r["generated"] as! [Int])
            print("    sample() on reference call \(i) \(r["stage"]!) prefix: \(generated.count) tokens, \(reason)"
                  + (stop.map { " (\($0))" } ?? "") + "; " + (d.map { "first divergence at token \($0)" } ?? "identical to the reference"))
            MLX.GPU.clearCache()
        }
        let planCall = refCalls.last { ($0["stage"] as! String) == "plan" }!
        let abcCall = refCalls.first { ($0["stage"] as! String) == "abc" }!
        let musicCall = refCalls.first { ($0["stage"] as! String) == "music" }!
        let plan = stages.planText((planCall["ids_before"] as! [Int]) + (planCall["generated"] as! [Int]), stop: planCall["stop"] as? String)!
        let score = stages.closedScore(abcCall["generated"] as! [Int], stop: abcCall["stop"] as? String)
        let abcOK = stages.tokenizer.encode(FlashStages.abcPrefixText(chat: chatText, plan: plan), addSpecialTokens: false) == abcCall["prefix"] as! [Int]
        let musicOK = stages.tokenizer.encode(FlashStages.musicPrefixText(chat: chatText, plan: plan, score: score), addSpecialTokens: false)
            == musicCall["prefix"] as! [Int]
        print("    hand-offs from the reference text: score prompt \(abcOK ? "equal" : "DIFFERS"), music prompt \(musicOK ? "equal" : "DIFFERS")")
        // Each reference call replayed teacher-forced to its first disagreement with Swift's own draws.
        for (i, r) in (doc["calls"] as! [[String: Any]]).enumerated() {
            let steps = stages.replay(stage: r["stage"] as! String, prefix: r["prefix"] as! [Int], idsBefore: r["ids_before"] as! [Int],
                                      seed: (r["seed"] as! NSNumber).intValue, reference: r["generated"] as! [Int], maxSteps: 4096)
            let last = steps.last!
            if last.chosen != last.reference {
                divergences.append(["case": name, "call": i, "step": last.step, "u": last.u, "chosen": last.chosen,
                                    "reference": last.reference, "swift_p_chosen": last.pChosen, "swift_p_reference": last.pReference,
                                    "swift_raw_chosen": last.rawChosen, "swift_raw_reference": last.rawReference,
                                    "swift_interval": [last.interval.0, last.interval.1]])
            }
            let cdfOK = steps.allSatisfy(\.cdfMatchesDraw)
            if last.chosen == last.reference {
                print("    replay call \(i) \(r["stage"]!): all \(steps.count) reference tokens reproduced; inverse-CDF reading \(cdfOK ? "matches every draw" : "MISMATCH")")
            } else {
                print("    replay call \(i) \(r["stage"]!): \(steps.count - 1) reference tokens reproduced; step \(last.step) draws "
                      + "\(last.chosen) not \(last.reference): u \(String(format: "%.6f", last.u)) in [\(String(format: "%.6f", last.interval.0)), "
                      + "\(String(format: "%.6f", last.interval.1))), edge distance \(String(format: "%.2e", last.edgeDistance)); "
                      + "p \(String(format: "%.4f", last.pChosen)) vs \(String(format: "%.4f", last.pReference)) "
                      + "(before truncation \(String(format: "%.4f", last.rawChosen)) vs \(String(format: "%.4f", last.rawReference))); "
                      + "inverse-CDF reading \(cdfOK ? "matches every draw" : "MISMATCH")")
            }
            MLX.GPU.clearCache()
        }
        MLX.GPU.clearCache()
    }
    if let path = arg("--divergences") {
        try JSONSerialization.data(withJSONObject: divergences, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: path))
    }
    writeReceipt(arg("--out"))
}

func runRender() throws {
    guard let weightsPath = arg("--weights"), let rowID = arg("--row"), let outDir = arg("--out-dir") else {
        print("need --weights, --prompts, --row, --out-dir"); exit(2)
    }
    let duration = Double(arg("--duration") ?? "120")!
    let weights = URL(fileURLWithPath: weightsPath), out = URL(fileURLWithPath: outDir)
    try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
    let prompts = try loadPrompts()
    let row = prompts.first { ($0["id"] as! String) == rowID }!
    let seed = (row["seed"] as! NSNumber).intValue
    var report: [String: Any] = ["row": rowID, "seed": seed, "duration": duration, "tier": "shipped: LM bf16, DiT bf16, decoder portable fp16, drafter off"]
    // Upstream's workers cap MLX's buffer cache at 2 GiB (backend/mlx/lm.py: without it the cache grew ~1 GB per song).
    let cacheLimit = Int(arg("--cache-limit-gib").map { Double($0)! * 1_073_741_824 } ?? 2 * 1_073_741_824)
    MLX.GPU.set(cacheLimit: cacheLimit)
    report["mlx_cache_limit_gib"] = Double(cacheLimit) / 1_073_741_824
    var footprints: [String: String] = ["start": Footprint.gib(Footprint.now().current)]
    func mark(_ name: String) {
        footprints[name] = Footprint.gib(Footprint.now().current)
            + " (MLX active \(Footprint.gib(MLX.GPU.activeMemory)), cache \(Footprint.gib(MLX.GPU.cacheMemory)))"
    }
    let wall0 = Date()

    // ---- language model
    var t = Date()
    var stages: FlashStages? = try loadStages(weights)
    report["lm_load_s"] = Date().timeIntervalSince(t)
    mark("lm_loaded")
    MLX.GPU.resetPeakMemory()
    t = Date()
    let result = try stages!.run(caption: row["caption"] as! String, lyrics: row["lyrics"] as! String, seed: seed,
                                 duration: duration, maxDuration: duration)
    report["lm_s"] = Date().timeIntervalSince(t)
    footprints["lm_peak_mlx"] = Footprint.gib(MLX.GPU.peakMemory)
    mark("lm_done")
    let music = result.calls.last!
    let terminated = music.stage == "music" && (music.reason == "stop" || (music.reason == "length" && music.generated.count == music.limit))
    record("render LM", rowID, terminated,
           "\(result.calls.count) sample() calls; music \(music.generated.count)/\(music.limit) tokens, \(music.reason); "
               + "\(result.musicTokens.count) music tokens" + String(format: "; %.1f s", report["lm_s"] as! Double))
    let reference = arg("--reference").flatMap { try? JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: $0))) as? [String: Any] }
    for l in describeCalls(result.calls, (reference?["calls"] as? [[String: Any]]) ?? []) { print("    \(l)") }
    report["calls"] = result.calls.map { c -> [String: Any] in
        ["stage": c.stage, "seed": c.seed, "limit": c.limit, "ids_before": c.idsBefore.count, "generated": c.generated,
         "reason": c.reason, "stop": c.stop as Any, "seconds": c.seconds]
    }
    report["plan"] = result.plan
    report["condition"] = ["caption": result.condition.caption, "duration_seconds": result.condition.durationSeconds,
                           "bpm": result.condition.bpm.pythonString, "keyscale": result.condition.keyscale.pythonString,
                           "timesignature": result.condition.timesignature.pythonString,
                           "vocal_language": result.condition.vocalLanguage.pythonString,
                           "caption_source": result.condition.captionSource]
    report["music_tokens"] = result.musicTokens
    stages = nil
    MLX.GPU.clearCache()
    mark("lm_released")

    // ---- DiT, decoder, timeline
    t = Date()
    let identifier = try arg("--langid").map { try LanguageIdentifier(directory: URL(fileURLWithPath: $0)) } ?? LanguageIdentifier.bundled()
    let dit = try FlashDiT(directory: weights.appendingPathComponent("dit"), identifier: identifier)
    let decoder = try FlashDecoder(directory: weights.appendingPathComponent("decoder"), dtype: .float16)
    report["audio_load_s"] = Date().timeIntervalSince(t)
    mark("audio_loaded")
    MLX.GPU.resetPeakMemory()
    t = Date()
    let timeline = StreamTimeline(redo: 16)
    var committed: [Float] = []
    var windows: [[String: Any]] = []
    while let w = timeline.nextWindow(available: result.musicTokens.count, closed: true) {
        let w0 = Date()
        let reference = timeline.reference(w)
        let latent = dit.generate(ids: Array(result.musicTokens[w.start ..< w.end]), condition: result.condition,
                                  reference: reference, seed: seed, redo: w.redo, steps: 15)
        eval(latent)
        let ditSeconds = Date().timeIntervalSince(w0)
        let pcmStart = timeline.committed - w.start * StreamTimeline.samplesPerFrame
        let pcm = decoder.decode(latent, startSample: pcmStart)
        committed += try timeline.accept(w, latent: latent, pcm: pcm, pcmStart: pcmStart, codecTail: 0).piece
        windows.append(["start": w.start, "end": w.end, "redo": w.redo, "final": w.final, "dit_s": ditSeconds,
                        "decode_s": Date().timeIntervalSince(w0) - ditSeconds])
        MLX.GPU.clearCache()
    }
    committed += timeline.finish().piece
    report["audio_s"] = Date().timeIntervalSince(t)
    report["windows"] = windows
    footprints["audio_peak_mlx"] = Footprint.gib(MLX.GPU.peakMemory)
    mark("audio_done")
    let finite = committed.allSatisfy(\.isFinite)
    let raw = out.appendingPathComponent("committed.f32")
    try committed.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: raw)
    t = Date()
    let gain = finite ? try AudioOutput.writeWAV(committed, to: out.appendingPathComponent("music.wav")) : .nan
    report["write_s"] = Date().timeIntervalSince(t)
    report["gain"] = gain
    report["samples"] = committed.count / 2
    report["wall_s"] = Date().timeIntervalSince(wall0)
    footprints["peak_phys_footprint"] = Footprint.gib(Footprint.now().peak)
    report["footprints"] = footprints
    record("render audio", rowID, finite && committed.count / 2 == result.musicTokens.count * StreamTimeline.samplesPerFrame,
           "\(committed.count / 2) samples (\(String(format: "%.2f", Double(committed.count / 2) / 48_000)) s) 48 kHz stereo, "
               + "\(finite ? "finite" : "NON-FINITE"); write_wav gain \(String(format: "%.4f", gain)) (\(String(format: "%+.2f dB", 20 * log10(gain)))); "
               + String(format: "LM %.1f s, audio %.1f s, wall %.1f s", report["lm_s"] as! Double, report["audio_s"] as! Double, report["wall_s"] as! Double))
    print("    footprints: \(footprints.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }.joined(separator: ", "))")
    let data = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: out.appendingPathComponent("render.json"))
    let pass = checks.allSatisfy(\.pass)
    print("\nrender \(pass ? "PASS" : "FAIL"): \(checks.filter(\.pass).count)/\(checks.count) checks")
    writeReceipt(arg("--out"))
    exit(pass ? 0 : 1)
}
