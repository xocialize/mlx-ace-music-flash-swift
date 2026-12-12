// V2 lanes Q (decoder) and D (end to end) against oracle/v2/<case>/<tag>/{q,d}.safetensors and meta_audio.json
// (MEASUREMENTS.md, "Gates: V2", goldens 10 and 11).
//
//   flash-gates audio --oracle <port>/oracle/v2 --weights <dir> --prompts <prompts.json> --tag fp32|shipped [--out <r>]
//
// Q: decode(golden latent, pcm_start) for each window; SNR ≥ 80 dB, sample counts exact (fp32: the fp32 decoder against
//    upstream's fp32 decoder).
// D: Swift's DiT, decoder and timeline driven in pipeline.render_window's order from the reference music tokens,
//    condition and seed (Swift's own key(seed) noise); committed PCM SNR ≥ the calibrated floor, every schedule integer
//    exact.
// shipped (reported): Swift's portable fp16 decoder against upstream's portable fp16 and its tensor_conv fp16; D with the
// bf16 DiT and the portable fp16 decoder against upstream's shipped D (tensor_conv).

import ACEMusicFlashCore
import Foundation
import MLX

func snrDB(_ x: [Float], _ ref: [Float]) -> Double {
    var num = 0.0, den = 0.0
    for i in 0 ..< min(x.count, ref.count) {
        let d = Double(x[i]) - Double(ref[i])
        num += d * d
        den += Double(ref[i]) * Double(ref[i])
    }
    return num == 0 ? .infinity : -20 * log10((num / den).squareRoot())
}

func floats(_ a: MLXArray) -> [Float] { a.asType(.float32).asArray(Float.self) }

func runAudio() throws {
    guard let oraclePath = arg("--oracle"), let weightsPath = arg("--weights"), let tag = arg("--tag") else {
        print("need --oracle, --weights, --prompts, --tag"); exit(2)
    }
    let gated = tag == "fp32"
    let root = URL(fileURLWithPath: oraclePath), weights = URL(fileURLWithPath: weightsPath)
    let prompts = try loadPrompts()
    let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("meta_audio.json"))) as! [String: Any]
    let floor = (meta["d_floor_db"] as! NSNumber).doubleValue
    let decoder = try FlashDecoder(directory: weights.appendingPathComponent("decoder"), dtype: gated ? .float32 : .float16)
    let identifier = try LanguageIdentifier(directory: root.appendingPathComponent("langid"))
    let dit = try FlashDiT(directory: weights.appendingPathComponent("dit"), identifier: identifier)
    if gated { dit.castFloat32() }

    for name in ["folk", "ballad"] {
        let c = try loadAudioCase(root, name, prompts: prompts)
        let dir = root.appendingPathComponent("\(name)/\(tag)")
        let schedule = (meta["schedule"] as! [String: Any])["\(name)/\(tag)"] as! [[String: Any]]
        let wg = try loadArrays(url: dir.appendingPathComponent("w.safetensors"))
        let q = try loadArrays(url: dir.appendingPathComponent("q.safetensors"))
        // ---- Q
        for (i, s) in schedule.enumerated() where s["start"] != nil {
            let pcmStart = s["pcm_start"] as! Int
            let t0 = Date()
            let pcm = decoder.decode(wg["w\(i).latent"]!, startSample: pcmStart)
            let mine = floats(pcm)
            let elapsed = Date().timeIntervalSince(t0)
            if gated {
                let g = q["w\(i).pcm"]!
                let countOK = pcm.shape == g.shape
                let snr = snrDB(mine, floats(g))
                record("Q decoder", "\(name) window \(i)", countOK && snr >= 80,
                       "\(pcm.dim(0)) samples (\(countOK ? "exact" : "golden \(g.dim(0))")); SNR \(String(format: "%.1f", snr)) dB"
                           + String(format: "; %.1f s", elapsed))
            } else {
                let portable = snrDB(mine, floats(q["w\(i).pcm_portable_fp16"]!))
                let tensor = snrDB(mine, floats(q["w\(i).pcm"]!))
                record("Q shipped (reported)", "\(name) window \(i)", true,
                       "Swift portable fp16 vs upstream portable fp16 \(String(format: "%.1f", portable)) dB; vs upstream tensor_conv fp16 \(String(format: "%.1f", tensor)) dB")
            }
        }
        // ---- the decoder and timeline alone: upstream's golden window latents through Swift's decoder and timeline
        if gated {
            let tl = StreamTimeline(redo: 16)
            var out: [Float] = []
            var i = 0
            while let w = tl.nextWindow(available: c.tokens.count, closed: true) {
                let latent = wg["w\(i).latent"]!
                let pcmStart = tl.committed - w.start * StreamTimeline.samplesPerFrame
                out += try tl.accept(w, latent: latent, pcm: decoder.decode(latent, startSample: pcmStart), pcmStart: pcmStart,
                                     codecTail: 0).piece
                i += 1
            }
            out += tl.finish().piece
            let golden = floats(try loadArrays(url: dir.appendingPathComponent("d.safetensors"))["committed"]!)
            let snr = snrDB(out, golden)
            record("D decoder+timeline (reported)", name, true,
                   "golden latents → Swift decoder and timeline: committed SNR \(snr.isInfinite ? "inf (bit-equal)" : String(format: "%.1f dB", snr))")
        }
        // ---- D
        let t0 = Date()
        let timeline = StreamTimeline(redo: 16)
        var mineSchedule: [[String: Int]] = []
        var committed: [Float] = []
        while true {
            guard let w = timeline.nextWindow(available: c.tokens.count, closed: true) else {
                let (begin, tail) = timeline.finish()
                committed += tail
                mineSchedule.append(["finish_begin": begin, "finish_samples": tail.count / 2, "committed": timeline.committed])
                break
            }
            let reference = timeline.reference(w)
            let latent = dit.generate(ids: Array(c.tokens[w.start ..< w.end]), condition: c.condition, reference: reference,
                                      seed: c.seed, redo: w.redo, steps: 15)
            let pcmStart = timeline.committed - w.start * StreamTimeline.samplesPerFrame
            let pcm = decoder.decode(latent, startSample: pcmStart)
            let (begin, piece) = try timeline.accept(w, latent: latent, pcm: pcm, pcmStart: pcmStart, codecTail: 0)
            committed += piece
            mineSchedule.append(["start": w.start, "end": w.end, "overlap": w.overlap, "redo": w.redo, "final": w.final ? 1 : 0,
                                 "locked": w.locked, "stable_pcm_end": w.stablePCMEnd, "pcm_start": pcmStart,
                                 "pcm_samples": pcm.dim(0), "begin": begin, "committed": timeline.committed,
                                 "pending": timeline.pendingFrames, "reference_frames": reference.dim(0)])
            MLX.GPU.clearCache()
        }
        var mismatches: [String] = []
        for (i, (m, g)) in zip(mineSchedule, schedule).enumerated() {
            for (k, v) in g {
                let want: Int = (v as? Bool).map { $0 ? 1 : 0 } ?? (v as! NSNumber).intValue
                if m[k] != want { mismatches.append("\(i).\(k): \(m[k].map(String.init) ?? "nil") vs \(want)") }
            }
        }
        if mineSchedule.count != schedule.count { mismatches.append("entries \(mineSchedule.count) vs \(schedule.count)") }
        let golden = floats(try loadArrays(url: dir.appendingPathComponent("d.safetensors"))["committed"]!)
        let snr = snrDB(committed, golden)
        let countOK = committed.count == golden.count
        let detail = "\(mineSchedule.count) schedule entries \(mismatches.isEmpty ? "exact" : "differ: \(mismatches.prefix(4))"); "
            + "committed \(committed.count / 2) samples (\(countOK ? "exact" : "golden \(golden.count / 2)")); "
            + "SNR \(String(format: "%.1f", snr)) dB (floor \(String(format: "%.2f", floor)))"
            + String(format: "; %.1f s", Date().timeIntervalSince(t0))
        record(gated ? "D end to end" : "D shipped (reported)", name, gated ? (mismatches.isEmpty && countOK && snr >= floor) : true, detail)
    }
    let pass = checks.allSatisfy(\.pass)
    print("\nQ/D \(tag) \(pass ? "PASS" : "FAIL"): \(checks.filter(\.pass).count)/\(checks.count) checks")
    writeReceipt(arg("--out"))
    exit(pass ? 0 : 1)
}
