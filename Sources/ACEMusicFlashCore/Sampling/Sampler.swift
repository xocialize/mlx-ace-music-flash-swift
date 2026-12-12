// The language model's sampler: the arithmetic of upstream's target-only round
// (acemusic/backend/mlx/batch_round.py with sampled_round.penalize_rows / truncate),
// op for op, so the draws follow the same random stream as Python-MLX.
//
// One draw per token: penalize (optional) -> softmax(logits_f32 * (1/T)) -> truncate
// (exactly top-k, renormalise, top-p, ties by id) -> categorical(log(p + 1e-20)) with the
// global random state, which the caller seeds once per sample() call.

import Foundation
import MLX

public struct SamplingSettings: Sendable, Equatable, Codable {
    public var temperature: Double
    public var topK: Int
    public var topP: Double
    public var penalty: Double
    public var window: Int

    public init(temperature: Double, topK: Int, topP: Double, penalty: Double, window: Int) {
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.penalty = penalty
        self.window = window
    }

    /// upstream options.SAMPLING_DEFAULTS
    public static let plan = SamplingSettings(temperature: 1.0, topK: 30, topP: 0.9, penalty: 1.0, window: 0)
    public static let abc = SamplingSettings(temperature: 0.7, topK: 30, topP: 0.9, penalty: 1.005, window: 100)
    public static let music = SamplingSettings(temperature: 1.0, topK: 100, topP: 0.95, penalty: 1.2, window: 50)

    /// The window penalty rule, or nil when the stage has none (`rule = (penalty, window) if window else None`).
    public var rule: (penalty: Double, window: Int)? { window > 0 ? (penalty, window) : nil }
}

public enum Sampler {
    /// sampled_round.penalize_rows for one row with no drafted tokens (`first = 0`, `draft = None`):
    /// each distinct token among the last `window` history tokens has its logit scaled by
    /// `penalty ** count` away from being chosen. Returns float32 logits `[1, V]`.
    public static func penalize(_ logits: MLXArray, history: [Int], penalty: Double, window: Int) -> MLXArray {
        let count = history.count
        if count == 0 || penalty == 1 { return logits }
        let tokens = MLXArray(history.map { Int32($0) })
        // Row 0 sees positions [end - window, end), end = len(history).
        let position = MLXArray(Int32(0) ..< Int32(count)).reshaped([1, count])
        let end = MLXArray([Int32(count)]).reshaped([1, 1])
        let visible = logicalAnd(position .< end, position .>= (end - Int32(window))).asType(.float32)
        let same = (tokens.reshaped([count, 1]) .== tokens.reshaped([1, count])).asType(.float32)
        let occurrences = matmul(visible, same)
        let multiplier = pow(MLXArray(Float(penalty)), occurrences)
        let index = broadcast(tokens.reshaped([1, count]), to: [1, count])
        let f = logits.asType(.float32)
        let values = takeAlong(f, index, axis: -1)
        let scaled = which(values .< 0, values * multiplier, values / multiplier)
        return putAlong(f, index, values: scaled, axis: -1)
    }

    /// sampled_round.truncate: top-k keeps exactly k tokens (ties at the k-th value by lowest id),
    /// renormalises, then top-p takes tokens from the most likely down until their mass reaches
    /// top_p (the crossing token included; ties at the last value by lowest id).
    public static func truncate(_ probs: MLXArray, topP: Double, topK: Int) -> MLXArray {
        let size = probs.dim(-1)
        let limited = topK > 0 && topK < size
        if topP >= 1.0 && !limited { return probs }
        // The candidates in descending order: the k largest values, or the whole row.
        let top = limited ? MLX.top(probs, k: topK, axis: -1) : probs
        let ordered = negative(sorted(negative(top), axis: -1))
        let inside: MLXArray
        if topP < 1.0 {
            let before = cumsum(ordered, axis: -1) - ordered
            inside = before .< (Float(topP) * ordered.sum(axis: -1, keepDims: true))
        } else {
            inside = MLXArray.ones(ordered.shape, type: Bool.self)
        }
        let taken = inside.sum(axis: -1, keepDims: true)
        let cutoff = which(inside, ordered, MLXArray(Float.infinity)).min(axis: -1, keepDims: true)
        let budget = taken - (ordered .> cutoff).sum(axis: -1, keepDims: true)
        let mass = which(inside, ordered, MLXArray(Float(0))).sum(axis: -1, keepDims: true)
        let tied = probs .== cutoff
        let rank = cumsum(tied.asType(.float32), axis: -1)
        let keep = logicalOr(probs .> cutoff, logicalAnd(tied, rank .<= budget))
        return which(keep, probs, MLXArray(Float(0))) / maximum(mass, MLXArray(Float(1e-12)))
    }

    /// batch_round._distribution for one row: the probabilities a token is drawn from. `logits`
    /// is `[1, V]` in the space the head scored (whole vocabulary or the stage vocabulary);
    /// `window` is the penalty history in that same space, or nil.
    public static func distribution(_ logits: MLXArray, window: [Int]?, settings: SamplingSettings) -> MLXArray {
        var x = logits
        if let rule = settings.rule, let window {
            x = penalize(x, history: window, penalty: rule.penalty, window: rule.window)
        }
        let scaled = x.asType(.float32) * Float(1.0 / settings.temperature)
        return truncate(softmax(scaled, axis: -1), topP: settings.topP, topK: settings.topK)
    }

    /// mlx_dspark.sampling.sample_probs: a categorical draw from (possibly truncated)
    /// probabilities `[1, V]`, with the global random state. Returns the index, `[1]`.
    public static func draw(_ probs: MLXArray) -> MLXArray {
        categorical(log(probs + Float(1e-20)))
    }
}
