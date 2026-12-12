// V2 lane S: the sampler on fixed logits (MEASUREMENTS.md, "Gates: V2", golden 6).
//
// For every sample() call of each reference rollout: seed the global random state with the call's seed, then for the
// recorded steps (up to 48, contiguous from the call's start) run Sampler.distribution + Sampler.draw on the golden
// logits row and window. Rule: every token equals upstream's. The probabilities are compared too (reported).

import ACEMusicFlashCore
import Foundation
import MLX

struct RolloutJSON: Decodable {
    let case_: String
    let calls: [Call]
    let music_tokens: [Int]
    let music_token_range: [Int]
    enum CodingKeys: String, CodingKey { case case_ = "case", calls, music_tokens, music_token_range }

    struct Call: Decodable {
        let stage: String
        let seed: Int
        let limit: Int
        let prefix: [Int]
        let ids_before: [Int]
        let ids_after: [Int]
        let generated: [Int]
        let reason: String
        let sampling: Sampling
        let s_steps: [Step]
    }
    struct Sampling: Decodable {
        let temperature: Double
        let top_k: Int
        let top_p: Double
        let penalty: Double
        let window: Int
        var settings: SamplingSettings {
            SamplingSettings(temperature: temperature, topK: top_k, topP: top_p, penalty: penalty, window: window)
        }
    }
    struct Step: Decodable {
        let kind: String
        let window: [Int]?
        let token: Int
        let width: Int
    }
}

func relL2(_ a: MLXArray, _ ref: MLXArray) -> Float {
    let a = a.asType(.float32), r = ref.asType(.float32)
    let finite = isFinite(r)
    let d = which(finite, a - r, MLXArray(Float(0)))
    let rr = which(finite, r, MLXArray(Float(0)))
    return (sqrt((d * d).sum()) / sqrt((rr * rr).sum())).item(Float.self)
}

func loadRollout(_ dir: URL) throws -> RolloutJSON {
    try JSONDecoder().decode(RolloutJSON.self, from: Data(contentsOf: dir.appendingPathComponent("rollout.json")))
}

func runS() throws {
    guard let oraclePath = arg("--oracle") else { print("need --oracle <port>/oracle/v2"); exit(2) }
    let root = URL(fileURLWithPath: oraclePath)
    for name in ["folk", "ballad"] {
        let dir = root.appendingPathComponent(name)
        let rollout = try loadRollout(dir)
        let rows = try loadArrays(url: dir.appendingPathComponent("s_rows.safetensors"))
        for (i, call) in rollout.calls.enumerated() {
            MLXRandom.seed(UInt64(call.seed))
            let settings = call.sampling.settings
            var mismatches: [String] = []
            var worstProbs: Float = 0
            for (j, step) in call.s_steps.enumerated() {
                guard let logits = rows["c\(i).s\(j).logits"], let gold = rows["c\(i).s\(j).probs"] else {
                    mismatches.append("s\(j): golden row missing"); continue
                }
                let p = Sampler.distribution(logits.reshaped([1, -1]), window: step.window, settings: settings)
                let token = Sampler.draw(p)
                eval(token, p)
                let got = token.reshaped([-1])[0].item(Int.self)
                worstProbs = max(worstProbs, relL2(p.reshaped([-1]), gold))
                if got != step.token { mismatches.append("s\(j): \(got) vs \(step.token)") }
            }
            let n = call.s_steps.count
            record("S sampler", "\(name) call \(i) (\(call.stage), seed \(call.seed))", mismatches.isEmpty,
                   "\(n - mismatches.count)/\(n) tokens equal; probabilities max relL2 \(String(format: "%.2e", worstProbs))"
                       + (mismatches.isEmpty ? "" : "; first mismatches \(mismatches.prefix(4))"))
        }
    }
    let pass = checks.allSatisfy(\.pass)
    print("\nS \(pass ? "PASSES" : "FAILS"): \(checks.filter(\.pass).count)/\(checks.count) calls")
    writeReceipt(arg("--out"))
    exit(pass ? 0 : 1)
}
