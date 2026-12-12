// FlashLMForward.swift — the looped language model's forward pass and output head, as upstream's
// `acemusic/lm/flash_loop.py` builds them on mlx-lm's Qwen3.5 (V2 lanes P and K).
//
// The logical layer list for depth 2 is 0–7, the core 8–15 twice, then 16–23 (32 visits, one cache each). The first
// full-attention layer of the prelude notes its cache offset (the position of the call's first token); a boundary runs
// in front of the first core layer of every visit:
//   first visit:  write = (h @ Pᵀ) · scale;  retained = initial[start ..< start+L] · decay
//   later visits: retained = h · decay
//   orthoinj:     retained -= (⟨retained, write⟩ / (⟨write, write⟩ + eps)) · write   (in fp32, cast back)
//   layer input:  retained + write

import Foundation
import MLX
import MLXNN

/// What the tied head scores (`Head.restrict`): everything, everything but an inclusive id range, or only some rows.
public enum HeadRestriction: Equatable {
    case none
    case block(ClosedRange<Int>)
    case allow([Int])
}

/// The head's output: full-width logits, and for an allow list the scores of the allowed rows in sorted id order.
public struct HeadOutput {
    public let logits: MLXArray
    public let scored: MLXArray?
}

public struct LogicalLayer {
    public let physical: Int
    public let boundary: Bool      // the loop boundary runs in front of it
    public let firstVisit: Bool
    public let positionTap: Bool
}

extension FlashLanguageModel {
    /// The visit list `Model._expand` builds.
    public var logicalLayers: [LogicalLayer] {
        let prelude = loop.layout[0], core = loop.layout[1]
        let tap = (0 ..< prelude).first { !config.isLinear($0) }
        var out: [LogicalLayer] = (0 ..< prelude).map { LogicalLayer(physical: $0, boundary: false, firstVisit: false, positionTap: $0 == tap) }
        for visit in 0 ..< loop.depth {
            for i in 0 ..< core {
                out.append(LogicalLayer(physical: prelude + i, boundary: i == 0, firstVisit: visit == 0, positionTap: false))
            }
        }
        for i in (prelude + core) ..< config.numHiddenLayers {
            out.append(LogicalLayer(physical: i, boundary: false, firstVisit: false, positionTap: false))
        }
        return out
    }

    public func makeCaches() -> [LayerCache] { logicalLayers.map { _ in LayerCache() } }

    /// `language_model.model(ids, cache)`: embeddings → 32 visits → final norm. ids [B, L].
    public func hidden(_ ids: MLXArray, caches: [LayerCache]? = nil) -> MLXArray {
        var h = model.embedTokens(ids)
        let layers = logicalLayers
        var start = 0
        var write: MLXArray? = nil
        for (i, entry) in layers.enumerated() {
            let cache = caches?[i]
            if entry.positionTap { start = cache?.offset ?? 0 }
            var input = h
            if entry.boundary {
                let state: MLXArray
                if entry.firstVisit {
                    write = matmul(h, loop.projection.T) * loop.scale
                    state = loop.initial[start ..< (start + h.dim(1))]
                } else {
                    state = h
                }
                var retained = state * loop.decay
                if let eps = loop.orthoEps {
                    let value = retained.asType(.float32), anchor = write!.asType(.float32)
                    let coefficient = (value * anchor).sum(axis: -1, keepDims: true)
                        / ((anchor * anchor).sum(axis: -1, keepDims: true) + eps)
                    retained = (value - coefficient * anchor).asType(retained.dtype)
                }
                input = retained + write!
            }
            h = model.layers[entry.physical](input, cache: cache)
        }
        return model.norm(h)
    }

    /// The stage head over hidden [..., D] (`Head.as_linear`).
    public func head(_ hidden: MLXArray, restriction: HeadRestriction) -> HeadOutput {
        let table = model.embedTokens
        let size = table.weight.dim(0)
        switch restriction {
        case .none:
            return HeadOutput(logits: table.asLinear(hidden), scored: nil)
        case .block(let range):
            let logits = table.asLinear(hidden)
            var mask = MLXArray.zeros([size], dtype: .float32)
            mask[range.lowerBound ..< (range.upperBound + 1)] = MLXArray(-Float.infinity)
            return HeadOutput(logits: logits + mask.asType(logits.dtype), scored: nil)
        case .allow(let ids):
            let sorted = ids.sorted()
            let index = MLXArray(sorted.map { Int32($0) })
            let scored: MLXArray
            if let q = table as? QuantizedEmbedding {
                scored = quantizedMM(hidden, q.weight[index], scales: q.scales[index], biases: q.biases?[index],
                                     transpose: true, groupSize: q.groupSize, bits: q.bits, mode: q.mode)
            } else {
                scored = matmul(hidden, table.weight[index].T)
            }
            var shape = hidden.shape
            shape[shape.count - 1] = size
            var logits = MLXArray.full(shape, values: MLXArray(-Float.infinity), dtype: scored.dtype)
            logits[.ellipsis, index] = scored
            return HeadOutput(logits: logits, scored: scored)
        }
    }

    /// The stage's head as upstream's runtime selects it (`select_head`): music scores only the music tokens and the
    /// stop ids; the score blocks everything from the text limit up; the plan blocks the music range.
    public static func stageRestriction(_ stage: String, musicRange: ClosedRange<Int>, textLimit: Int,
                                        stopIDs: [Int]) -> HeadRestriction {
        switch stage {
        case "music": return .allow(Array(musicRange) + stopIDs)
        case "abc": return .block(textLimit ... musicRange.upperBound)
        default: return .block(musicRange)
        }
    }

    /// Cast every model parameter to `dtype` (`model.set_dtype`); the loop constants stay as loaded, as upstream's are
    /// attributes outside the parameter tree.
    public func setParameterDType(_ dtype: DType) {
        let cast = model.parameters().mapValues { $0.asType(dtype) }
        model.update(parameters: cast)
        eval(model)
    }
}
