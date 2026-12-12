// FlashDiT.swift — the streaming DiT (music tokens → audio latents), op for op with upstream's
// acemusic/backend/mlx/dit.py and solver.py (ref/acemusic @ bcd16f8, Apache-2.0). V2 lanes E, N and W gate it.
//
// Kept as upstream has it: the offset RMS norm in fp32 (`_rms`), the DiT's own gated-delta path (`_gdn`: left-padded
// convolution, rsqrt L2 normalisation, fp32 recurrence inputs, the output rounded to the input dtype before its gated
// norm), the backbone's odd linear layers run on the reversed valid sequence, the refiner read at audio positions only,
// the explicit bf16 casts of `_forward` (they stay in the fp32 lane, as upstream's code keeps them), and ab3's Python
// arithmetic order.

import Foundation
import MLX
import MLXFast
import MLXNN
import MLXRandom

/// The attention mask a tower runs with: causal for the text towers, an additive row for the backbone.
public enum DiTMask {
    case causal
    case additive(MLXArray)  // [1, 1, 1, S], 0 on valid positions and -inf past them

    var mode: MLXFast.ScaledDotProductAttentionMaskMode {
        switch self {
        case .causal: return .causal
        case .additive(let m): return .array(m)
        }
    }
}

/// `_rms`: Qwen's learned offset, normalised in fp32, rounded back to the input dtype.
func offsetRMS(_ x: MLXArray, _ weight: MLXArray, eps: Float) -> MLXArray {
    MLXFast.rmsNorm(x.asType(.float32), weight: 1 + weight.asType(.float32), eps: eps).asType(x.dtype)
}

extension DiTTower {
    /// `_gdn`: (update, the post-convolution query the refiner reads).
    func gdn(_ layer: GatedDeltaNet, _ x: MLXArray) -> (MLXArray, MLXArray) {
        let c = layer.config
        let B = x.dim(0), T = x.dim(1)
        let keyDim = c.linearKeyHeadDim * c.linearNumKeyHeads
        var qkv = layer.inProjQKV(x)
        qkv = silu(layer.conv1d(padded(qkv, widths: [.init((0, 0)), .init((c.linearConvKernelDim - 1, 0)), .init((0, 0))])))
        let parts = split(qkv, indices: [keyDim, 2 * keyDim], axis: -1)
        var q = parts[0].reshaped(B, T, c.linearNumKeyHeads, c.linearKeyHeadDim)
        var k = parts[1].reshaped(q.shape)
        let v = parts[2].reshaped(B, T, c.linearNumValueHeads, c.linearValueHeadDim)
        let refinerQuery = q
        q = q * rsqrt((q * q).sum(axis: -1, keepDims: true) + Float(1e-6))
        k = k * rsqrt((k * k).sum(axis: -1, keepDims: true) + Float(1e-6))
        let a = layer.inProjA(x).asType(.float32)
        let beta = sigmoid(layer.inProjB(x)).asType(.float32)
        let logDecay = -exp(layer.aLog.asType(.float32)) * softplus(a + layer.dtBias)
        let recurrent = MLXArray.zeros([B, c.linearNumValueHeads, c.linearValueHeadDim, c.linearKeyHeadDim], dtype: .float32)
        let (out, _) = GatedDeltaKernel.run(
            q: q.asType(.float32) * Float(pow(Double(c.linearKeyHeadDim), -0.5)), k: k.asType(.float32),
            v: v.asType(.float32), g: exp(logDecay), beta: beta, state: recurrent)
        let o = out.asType(x.dtype).asType(.float32)
        let ones = MLXArray.ones([o.dim(-1)], dtype: .float32)
        let normalized = MLXFast.rmsNorm(o, weight: ones, eps: c.rmsNormEps).asType(x.dtype) * layer.norm.weight
        let gate = silu(layer.inProjZ(x).reshaped(v.shape).asType(.float32))
        return (layer.outProj((normalized * gate).asType(x.dtype).reshaped(B, T, -1)), refinerQuery)
    }

    /// mlx-lm attention with offset q/k norms; with `wantQuery` also the normalised, rotated query [B, L, H, D].
    func attention(_ layer: GatedAttention, _ x: MLXArray, mask: DiTMask, wantQuery: Bool) -> (MLXArray, MLXArray?) {
        let c = layer.config
        let B = x.dim(0), L = x.dim(1)
        let halves = split(layer.qProj(x).reshaped(B, L, c.numAttentionHeads, -1), parts: 2, axis: -1)
        let gate = halves[1].reshaped(B, L, -1)
        let dims = Int(Float(c.headDim) * c.partialRotaryFactor)
        let queries = MLXFast.RoPE(offsetRMS(halves[0], layer.qNorm.weight, eps: layer.qNorm.eps).transposed(0, 2, 1, 3),
                                   dimensions: dims, traditional: false, base: c.ropeTheta, scale: 1, offset: 0)
        var keys = offsetRMS(layer.kProj(x).reshaped(B, L, c.numKeyValueHeads, -1), layer.kNorm.weight, eps: layer.kNorm.eps)
            .transposed(0, 2, 1, 3)
        keys = MLXFast.RoPE(keys, dimensions: dims, traditional: false, base: c.ropeTheta, scale: 1, offset: 0)
        let values = layer.vProj(x).reshaped(B, L, c.numKeyValueHeads, -1).transposed(0, 2, 1, 3)
        let out = MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values,
                                                     scale: Float(pow(Double(c.headDim), -0.5)), mask: mask.mode)
            .transposed(0, 2, 1, 3).reshaped(B, L, -1)
        return (layer.oProj(out * sigmoid(gate)), wantQuery ? queries.transposed(0, 2, 1, 3) : nil)
    }

    /// `_apply_refiner`
    func applyRefiner(_ output: MLXArray, query: MLXArray, constants: (key: MLXArray, value: MLXArray, scale: MLXArray),
                      audioStart: Int, mask: DiTMask) -> MLXArray {
        let B = query.dim(0), heads = query.dim(2), dim = query.dim(3)
        let q = query[0..., audioStart...].transposed(0, 2, 1, 3)
        let delta = MLXFast.scaledDotProductAttention(
            queries: q, keys: constants.key.expandedDimensions(axis: 0), values: constants.value.expandedDimensions(axis: 0),
            scale: Float(pow(Double(dim), -0.5)), mask: .none)
            .transposed(0, 2, 1, 3).reshaped(B, -1, heads * dim)
        let audio = output[0..., audioStart...]
        var refined = audio + (delta.asType(.float32) * constants.scale).asType(audio.dtype)
        if case .additive(let m) = mask {
            let valid = isFinite(m[.ellipsis, audioStart...]).reshaped(1, -1, 1)
            refined = which(valid, refined, audio)
        }
        return concatenated([output[0..., ..<audioStart], refined], axis: 1)
    }

    /// `Tower.forward`
    public func forward(_ input: MLXArray, mask: DiTMask, reverse: MLXArray? = nil, audioStart: Int? = nil) -> MLXArray {
        var x = input
        let eps = config.rmsNormEps
        for (index, layer) in layers.enumerated() {
            let normalized = offsetRMS(x, layer.inputLayernorm.weight, eps: eps)
            let constants = refiner[index]
            var update: MLXArray
            var query: MLXArray? = nil
            if let attn = layer.selfAttn {
                (update, query) = attention(attn, normalized, mask: mask, wantQuery: constants != nil)
            } else if bidirectional && index % 2 == 1, let reverse {
                var q: MLXArray
                (update, q) = gdn(layer.linearAttn!, normalized.take(reverse, axis: 1))
                update = update.take(reverse, axis: 1)
                if constants != nil { q = q.take(reverse, axis: 1) }
                query = q
            } else {
                (update, query) = gdn(layer.linearAttn!, normalized)
            }
            if let constants {
                update = applyRefiner(update, query: query!, constants: constants, audioStart: audioStart!, mask: mask)
            }
            x = x + update
            x = x + layer.mlp(offsetRMS(x, layer.postAttentionLayernorm.weight, eps: eps))
        }
        return offsetRMS(x, norm, eps: eps)
    }
}

// MARK: - solver.py

public enum Solver {
    /// `ab_weights`: integrate the Lagrange velocity interpolant over [start, end] with 2-point Gauss quadrature.
    public static func abWeights(_ nodes: [Double], start: Double, end: Double) -> [Double] {
        let middle = (start + end) / 2, half = (start - end) / 2
        let quadrature = [middle - half / 3.0.squareRoot(), middle + half / 3.0.squareRoot()]
        return nodes.enumerated().map { index, node in
            var total = 0.0
            for point in quadrature {
                var product = 1.0
                for (j, other) in nodes.enumerated() where j != index { product *= (point - other) / (node - other) }
                total += product
            }
            return total / 2
        }
    }

    /// `ab3`: midpoint start, then AB2 and variable-step AB3. `velocity(state, time, index, midpoint)`,
    /// `update(state, value, delta)`.
    public static func ab3(_ initial: MLXArray, grid: [Double],
                           velocity: (MLXArray, Double, Int, Bool) -> MLXArray,
                           update: (MLXArray, MLXArray, Double) -> MLXArray) -> MLXArray {
        var state = initial
        var history: [(Double, MLXArray)] = []
        for index in 0 ..< grid.count - 1 {
            let current = grid[index], following = grid[index + 1]
            let h = current - following
            var value = velocity(state, current, index, false)
            history = [(current, value)] + history.prefix(2)
            if index == 0 {
                let midpoint = update(state, value, h / 2)
                value = velocity(midpoint, current - h / 2, index, true)
            } else {
                let weights = abWeights(history.map(\.0), start: current, end: following)
                // Python `sum(w * v ...)`: 0 + w0·v0 + w1·v1 (+ w2·v2), left to right.
                var total = Float(weights[0]) * history[0].1
                for i in 1 ..< weights.count { total = total + Float(weights[i]) * history[i].1 }
                value = total
            }
            state = update(state, value, h)
        }
        return state
    }
}

// MARK: - AceMusicFlashDiT

public final class FlashDiT {
    public static let windowFrames = 768
    public let towers: FlashDiTWeights
    public private(set) var weights: [String: MLXArray]
    public private(set) var inputWeight: MLXArray
    public private(set) var embed: [String: MLXArray]
    public let tokenizer: BPETokenizer
    public let identifier: LanguageIdentifier
    public var patch: Int { towers.patch }
    public var settings: DiTConfig.Sampler { towers.config.sampler }
    private var textCache: [String: MLXArray] = [:]

    public init(directory: URL, identifier: LanguageIdentifier) throws {
        towers = try FlashDiTWeights(directory: directory)
        weights = towers.weights
        inputWeight = towers.inputWeight
        embed = towers.embed
        tokenizer = try BPETokenizer(directory: directory.appendingPathComponent("tokenizer"))
        self.identifier = identifier
    }

    /// The fp32 gate lane (`cast_dit_fp32`): towers, norms, refiner constants, embeddings, every floating weight.
    public func castFloat32() {
        for t in [towers.prompt, towers.lyric, towers.backbone] { t.cast(to: .float32) }
        embed = embed.mapValues { $0.asType(.float32) }
        weights = weights.mapValues { $0.dtype.isFloatingPoint ? $0.asType(.float32) : $0 }
        inputWeight = inputWeight.asType(.float32)
        eval(Array(embed.values) + Array(weights.values) + [inputWeight])
        textCache = [:]
    }

    func w(_ key: String) -> MLXArray { weights[key]! }

    /// `_linear`: addmm(bias, x, Wᵀ).
    func linear(_ x: MLXArray, _ name: String) -> MLXArray {
        addMM(w("model.\(name).bias"), x, w("model.\(name).weight").T)
    }

    /// The two tower outputs for a condition: prompt [Lp, 1024], lyric [Ll, 1024].
    public func conditions(_ condition: DiTCondition) -> (MLXArray, MLXArray) {
        let (caption, lyrics) = Conditions.format(condition, identifier: identifier)
        var out: [MLXArray] = []
        for (name, text, limit, tower) in [("prompt", caption, 512, towers.prompt), ("lyric", lyrics, 2048, towers.lyric)] {
            let key = name + "\u{0}" + text
            if let hit = textCache[key] { out.append(hit); continue }
            let ids = tokenizer.encode(text, addSpecialTokens: true, maxLength: limit)
            let x = embed[name]!.take(MLXArray(ids.map { Int32($0) }), axis: 0).expandedDimensions(axis: 0)
            let value = tower.forward(x, mask: .causal)[0]
            eval(value)
            textCache[key] = value
            out.append(value)
        }
        return (out[0], out[1])
    }

    /// `text` and `null` of `generate`.
    public func textSequences(prompt: MLXArray, lyric: MLXArray) -> (text: MLXArray, null: MLXArray) {
        let vocal = w("model.vocal_ref_encoder.null_token").reshaped(1, -1)
        let text = concatenated([linear(prompt, "prompt_proj"), linear(lyric, "lyric_proj"), vocal], axis: 0)
        let null = concatenated([
            linear(broadcast(w("prompt_null_emb"), to: prompt.shape), "prompt_proj"),
            linear(broadcast(w("lyrics_null_emb"), to: lyric.shape), "lyric_proj"), vocal,
        ], axis: 0)
        return (text, null)
    }

    /// `_forward`
    public func forward(latent: MLXArray, staticPart: MLXArray, music: MLXArray, text: MLXArray, time: MLXArray,
                        attention: DiTMask, reverse: MLXArray) -> MLXArray {
        let target = linear(latent.asType(.bfloat16), "target_proj")
        let patches = concatenated([target, staticPart], axis: 1).reshaped(latent.dim(0) / patch, -1)
        let audio = addMM(w("model.proj_in.bias"), patches, inputWeight.T) + music
        let frequencies = exp(Float(-log(10000.0)) * MLXArray(0 ..< 128).asType(.float32) / Float(128))
        let theta = time * frequencies
        var timeEmbedding = concatenated([cos(theta), sin(theta)], axis: 0).expandedDimensions(axis: 0).asType(.bfloat16)
        timeEmbedding = linear(silu(linear(timeEmbedding, "t_embed.mlp.0")), "t_embed.mlp.2")
        let sequence = concatenated([text, timeEmbedding, audio], axis: 0).expandedDimensions(axis: 0)
        let full = towers.backbone.forward(sequence, mask: attention, reverse: reverse, audioStart: text.dim(0) + 1)
        let hidden = full[0, (full.dim(1) - audio.dim(0))...]
        let weight = w("model.proj_out.weight"), bias = w("model.proj_out.bias")
        let expanded = stacked((0 ..< patch).map { addMM(bias, hidden, weight[.ellipsis, $0]) }, axis: 1)
        return linear(expanded.reshaped(latent.dim(0), -1), "flow_head")
    }

    /// The per-window constants `generate` builds before solving.
    public struct Window {
        public let frames: Int
        public let staticPart: MLXArray
        public let music: MLXArray
        public let text: MLXArray
        public let null: MLXArray
        public let attention: DiTMask
        public let reverse: MLXArray
        public let valid: MLXArray
        public let noise: MLXArray
    }

    public func window(ids: [Int], condition: DiTCondition, seed: Int, noise given: MLXArray? = nil) -> Window {
        let modelFrames = Self.windowFrames
        let frames = ids.count
        precondition(frames > 0 && frames <= modelFrames && ids.allSatisfy { 0 ..< 32768 ~= $0 }, "invalid DiT window")
        let patches = (frames + patch - 1) / patch
        let (prompt, lyric) = conditions(condition)
        let pos = MLXArray(Int32(0) ..< Int32(modelFrames))
        let marks = which(pos % 5 .== 0, floorDivide(pos, 5) + 1, MLXArray(Int32(0)))
        let silence = w("silence_latents")[0]
        let reps = Int((Double(modelFrames) / Double(silence.dim(0))).rounded(.up))
        let source = tiled(silence, repetitions: [reps, 1])[..<modelFrames]
        let staticPart = concatenated([
            linear(source.asType(.bfloat16), "src_proj"),
            w("model.embeddings.mask_embed.weight").take(MLXArray.ones(like: pos), axis: 0),
            w("model.embeddings.time_embed.weight").take(marks, axis: 0),
        ], axis: 1)
        let codes = MLXArray((ids + Array(repeating: ids.last!, count: modelFrames - frames)).map { Int32($0) })
        var music = w("model.embeddings.ace_music_token_embed.weight").take(codes, axis: 0).reshaped(modelFrames / patch, -1)
        music = matmul(music, w("model.embeddings.ace_music_token_proj.weight").T)
        let (text, null) = textSequences(prompt: prompt, lyric: lyric)
        let length = text.dim(0) + 1 + modelFrames / patch
        let sequence = MLXArray(Int32(0) ..< Int32(length))
        let validEnd = Int32(text.dim(0) + 1 + patches)
        let attention = which(sequence .< validEnd, MLXArray(Float(0)), MLXArray(-Float.infinity))
            .asType(.bfloat16).reshaped(1, 1, 1, -1)
        let reverse = which(sequence .< validEnd, validEnd - 1 - sequence, sequence)
        let valid = (pos .< Int32(frames)).expandedDimensions(axis: 1)
        let noise = given ?? MLXRandom.normal([modelFrames, 128], key: MLXRandom.key(UInt64(seed)))
        eval(staticPart, music, text, null, attention, reverse, noise)
        return Window(frames: frames, staticPart: staticPart, music: music, text: text, null: null,
                      attention: .additive(attention), reverse: reverse, valid: valid, noise: noise)
    }

    /// The solver's time grid: `linspace(1, 0, steps + 1)`, shifted, as Python floats of the fp32 values.
    public func grid(steps: Int) -> [Double] {
        let g = linspace(Float(1), Float(0), count: steps + 1)
        let shift = settings.shift
        let shifted = Float(shift) * g / (1 + (Float(shift) - 1) * g)
        return shifted.asArray(Float.self).map { Double($0) }
    }

    /// generate's `velocity` closure at guidance scale 1: the locked rows re-noised from the reference, one forward.
    public func velocity(_ win: Window, reference: MLXArray, locked: Int, state: MLXArray, time: Double) -> MLXArray {
        var x = state
        if locked > 0 {
            x = concatenated([Float(1 - time) * reference[..<locked] + Float(time) * win.noise[..<locked], x[locked...]],
                             axis: 0)
        }
        let pred = forward(latent: x, staticPart: win.staticPart, music: win.music, text: win.text,
                           time: MLXArray(Float(time)), attention: win.attention, reverse: win.reverse)
        return pred.asType(.float32) * win.valid
    }

    /// `generate` (streaming shape, guidance scale 1 — the only scale V0 and V2 run). `tap(window, index, time, x, v)` sees
    /// every non-midpoint velocity evaluation.
    public func generate(ids: [Int], condition: DiTCondition, reference: MLXArray, seed: Int, redo: Int, steps: Int,
                         noise given: MLXArray? = nil, velocityTap: ((Int, Double, MLXArray, MLXArray) -> Void)? = nil) -> MLXArray {
        let frames = ids.count
        precondition(redo >= 0 && redo <= reference.dim(0) && reference.dim(0) < frames, "invalid DiT window")
        let win = window(ids: ids, condition: condition, seed: seed, noise: given)
        let locked = reference.dim(0) - redo
        let noise = win.noise
        func velocity(_ state: MLXArray, _ time: Double, _ index: Int, _ midpoint: Bool) -> MLXArray {
            let value = self.velocity(win, reference: reference, locked: locked, state: state, time: time)
            if let velocityTap, !midpoint { eval(state, value); velocityTap(index, time, state, value) }
            return value
        }
        func update(_ state: MLXArray, _ value: MLXArray, _ delta: Double) -> MLXArray {
            let s = state - Float(delta) * value
            eval(s)
            return s
        }
        var result = Solver.ab3(noise, grid: grid(steps: steps), velocity: velocity, update: update)
        let refFrames = reference.dim(0)
        if redo > 0 {
            let blend = linspace(Float(0), Float(1), count: redo).expandedDimensions(axis: 1)
            result = concatenated([
                reference[..<locked],
                reference[locked...] * (1 - blend) + result[locked ..< refFrames] * blend,
                result[refFrames ..< frames],
            ], axis: 0)
        } else {
            result = concatenated([reference, result[locked ..< frames]], axis: 0)
        }
        eval(result)
        return result
    }
}
