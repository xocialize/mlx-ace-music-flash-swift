// Qwen35Forward.swift — the forward passes of the Qwen3.5 blocks, op for op with mlx-lm 0.32.2's `qwen3_5` /
// `qwen3_next` / `gated_delta` (MIT), which upstream's language model and DiT towers run. V2 lanes P and K (language
// model) and E (DiT towers) gate them.
//
// Kept as upstream has it: the explicit fp32 casts (`compute_g`, `precise_swiglu`), `normalize_qk`'s folded scale, the
// conv state of the last kernel-1 inputs, and the gated-delta recurrence as mlx-lm's Metal kernel (the one-row-per-SIMD-
// group kernel; mlx-lm documents its packed Dk=128 variant as bitwise identical to it on current Apple GPUs).

import Foundation
import MLX
import MLXFast
import MLXNN

// MARK: caches

/// One logical layer visit's cache: KV for full attention, (conv, recurrent) for a gated-delta layer.
public final class LayerCache {
    public var keys: MLXArray?
    public var values: MLXArray?
    public var conv: MLXArray?
    public var state: MLXArray?
    public private(set) var offset = 0
    public init() {}

    func updateAndFetch(_ k: MLXArray, _ v: MLXArray) -> (MLXArray, MLXArray) {
        if let keys, let values {
            self.keys = concatenated([keys, k], axis: 2)
            self.values = concatenated([values, v], axis: 2)
        } else {
            keys = k
            values = v
        }
        return (keys!, values!)
    }

    func advance(_ n: Int) { offset += n }
}

// MARK: gated delta

enum GatedDeltaKernel {
    static let kernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "flash_gated_delta_step",
        inputNames: ["q", "k", "v", "g", "beta", "state_in", "T"],
        outputNames: ["y", "state_out"],
        source: """
            auto n = thread_position_in_grid.z;
            auto b_idx = n / Hv;
            auto hv_idx = n % Hv;
            auto hk_idx = hv_idx / (Hv / Hk);
            constexpr int n_per_t = Dk / 32;
            auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
            auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
            auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
            y += b_idx * T * Hv * Dv + hv_idx * Dv;
            auto dk_idx = thread_position_in_threadgroup.x;
            auto dv_idx = thread_position_in_grid.y;
            auto i_state = state_in + (n * Dv + dv_idx) * Dk;
            auto o_state = state_out + (n * Dv + dv_idx) * Dk;
            float state[n_per_t];
            for (int i = 0; i < n_per_t; ++i) {
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = static_cast<float>(i_state[s_idx]);
            }
            auto g_ = g + b_idx * T * Hv;
            auto beta_ = beta + b_idx * T * Hv;
            for (int t = 0; t < T; ++t) {
              float kv_mem = 0.0f;
              for (int i = 0; i < n_per_t; ++i) {
                auto s_idx = n_per_t * dk_idx + i;
                state[i] = state[i] * g_[hv_idx];
                kv_mem += state[i] * k_[s_idx];
              }
              kv_mem = simd_sum(kv_mem);
              auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];
              float out = 0.0f;
              for (int i = 0; i < n_per_t; ++i) {
                auto s_idx = n_per_t * dk_idx + i;
                state[i] = state[i] + k_[s_idx] * delta;
                out += state[i] * q_[s_idx];
              }
              out = simd_sum(out);
              if (thread_index_in_simdgroup == 0) {
                y[dv_idx] = static_cast<InT>(out);
              }
              q_ += Hk * Dk;
              k_ += Hk * Dk;
              v_ += Hv * Dv;
              y += Hv * Dv;
              g_ += Hv;
              beta_ += Hv;
            }
            for (int i = 0; i < n_per_t; ++i) {
              auto s_idx = n_per_t * dk_idx + i;
              o_state[s_idx] = static_cast<StT>(state[i]);
            }
            """)

    /// `gated_delta_kernel` for a scalar gate and no mask: q, k [B, T, Hk, Dk], v [B, T, Hv, Dv], g / beta [B, T, Hv],
    /// state [B, Hv, Dv, Dk].
    static func run(q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray, state: MLXArray)
        -> (MLXArray, MLXArray)
    {
        let B = k.dim(0), T = k.dim(1), Hk = k.dim(2), Dk = k.dim(3), Hv = v.dim(2), Dv = v.dim(3)
        let out = kernel(
            [q, k, v, g, beta, state, MLXArray(Int32(T))],
            template: [("InT", q.dtype), ("StT", state.dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
            grid: (32, Dv, B * Hv), threadGroup: (32, 4, 1),
            outputShapes: [[B, T, Hv, Dv], state.shape], outputDTypes: [q.dtype, state.dtype])
        return (out[0], out[1])
    }
}

/// `normalize_qk`: L2-normalise q and k, with the `Dk^-0.5` readout scale folded into q.
func normalizeQK(_ q: MLXArray, _ k: MLXArray, headDim: Int, eps: Double = 1e-6) -> (MLXArray, MLXArray) {
    let inv = pow(Double(headDim), -0.5)
    let rmsEps = Float(eps * inv * inv)
    let qOnes = MLXArray.ones([q.dim(-1)], dtype: q.dtype), kOnes = MLXArray.ones([k.dim(-1)], dtype: k.dtype)
    return (Float(inv * inv) * MLXFast.rmsNorm(q, weight: qOnes, eps: rmsEps),
            Float(inv) * MLXFast.rmsNorm(k, weight: kOnes, eps: rmsEps))
}

/// `compute_g`
func computeG(aLog: MLXArray, a: MLXArray, dtBias: MLXArray) -> MLXArray {
    exp(-exp(aLog.asType(.float32)) * softplus(a + dtBias))
}

extension NormWeight {
    /// `nn.RMSNorm`
    func callAsFunction(_ x: MLXArray) -> MLXArray { MLXFast.rmsNorm(x, weight: weight, eps: eps) }

    /// `Qwen3NextRMSNormGated` with a gate: `precise_swiglu(x, gate, rms_norm(x))`.
    func gated(_ x: MLXArray, gate: MLXArray) -> MLXArray {
        let normed = MLXFast.rmsNorm(x, weight: weight, eps: eps)
        return (silu(gate.asType(.float32)) * normed.asType(.float32)).asType(x.dtype)
    }
}

extension GatedDeltaNet {
    /// mlx-lm `GatedDeltaNet.__call__` with no mask. `reverse` is not here: the DiT reverses the sequence around the call.
    public func callAsFunction(_ x: MLXArray, cache: LayerCache?) -> MLXArray {
        let B = x.dim(0), S = x.dim(1)
        let c = config
        let keyDim = c.linearKeyHeadDim * c.linearNumKeyHeads
        let valueDim = c.linearValueHeadDim * c.linearNumValueHeads
        let convDim = keyDim * 2 + valueDim
        let qkv = inProjQKV(x)
        let z = inProjZ(x).reshaped(B, S, c.linearNumValueHeads, c.linearValueHeadDim)
        let b = inProjB(x)
        let a = inProjA(x)
        let convState = cache?.conv ?? MLXArray.zeros([B, c.linearConvKernelDim - 1, convDim], dtype: x.dtype)
        let convInput = concatenated([convState, qkv], axis: 1)
        if let cache {
            let keep = c.linearConvKernelDim - 1
            cache.conv = contiguous(convInput[0..., (convInput.dim(1) - keep)...])
        }
        let convOut = silu(conv1d(convInput))
        let parts = split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        var q = parts[0].reshaped(B, S, c.linearNumKeyHeads, c.linearKeyHeadDim)
        var k = parts[1].reshaped(B, S, c.linearNumKeyHeads, c.linearKeyHeadDim)
        let v = parts[2].reshaped(B, S, c.linearNumValueHeads, c.linearValueHeadDim)
        (q, k) = normalizeQK(q, k, headDim: c.linearKeyHeadDim)
        let beta = sigmoid(b)
        let g = computeG(aLog: aLog, a: a, dtBias: dtBias)
        let state = cache?.state
            ?? MLXArray.zeros([B, c.linearNumValueHeads, c.linearValueHeadDim, c.linearKeyHeadDim], dtype: .float32)
        let (out, newState) = GatedDeltaKernel.run(q: q, k: k, v: v, g: g, beta: beta, state: state)
        if let cache {
            cache.state = newState
            cache.advance(S)
        }
        let normed = norm.gated(out, gate: z)
        return outProj(normed.reshaped(B, S, -1))
    }
}

extension GatedAttention {
    /// `Qwen3NextAttention.__call__`. `causal` false is the DiT backbone's bidirectional attention.
    public func callAsFunction(_ x: MLXArray, cache: LayerCache?, causal: Bool = true,
                               mask: MLXArray? = nil) -> MLXArray {
        let B = x.dim(0), L = x.dim(1)
        let c = config
        let qg = qProj(x).reshaped(B, L, c.numAttentionHeads, -1)
        let halves = split(qg, parts: 2, axis: -1)
        var queries = halves[0]
        let gate = halves[1].reshaped(B, L, -1)
        var keys = kProj(x)
        var values = vProj(x)
        queries = qNorm(queries).transposed(0, 2, 1, 3)
        keys = kNorm(keys.reshaped(B, L, c.numKeyValueHeads, -1)).transposed(0, 2, 1, 3)
        values = values.reshaped(B, L, c.numKeyValueHeads, -1).transposed(0, 2, 1, 3)
        let dims = Int(Float(c.headDim) * c.partialRotaryFactor)
        let offset = cache?.offset ?? 0
        queries = MLXFast.RoPE(queries, dimensions: dims, traditional: false, base: c.ropeTheta, scale: 1, offset: offset)
        keys = MLXFast.RoPE(keys, dimensions: dims, traditional: false, base: c.ropeTheta, scale: 1, offset: offset)
        if let cache {
            (keys, values) = cache.updateAndFetch(keys, values)
            cache.advance(L)
        }
        let maskMode: MLXFast.ScaledDotProductAttentionMaskMode
        if let mask { maskMode = .array(mask) } else if causal && L > 1 { maskMode = .causal } else { maskMode = .none }
        let scale = Float(pow(Double(c.headDim), -0.5))
        let output = MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale,
                                                        mask: maskMode)
            .transposed(0, 2, 1, 3).reshaped(B, L, -1)
        return oProj(output * sigmoid(gate))
    }
}

extension SwiGLU {
    public func callAsFunction(_ x: MLXArray) -> MLXArray { downProj(silu(gateProj(x)) * upProj(x)) }
}

extension Qwen35DecoderLayer {
    /// mlx-lm `DecoderLayer.__call__`; the token mixer is given (the DiT wraps it to reverse or mask).
    public func callAsFunction(_ x: MLXArray, cache: LayerCache?, causal: Bool = true) -> MLXArray {
        let h = inputLayernorm(x)
        let r: MLXArray
        if let linearAttn { r = linearAttn(h, cache: cache) } else { r = selfAttn!(h, cache: cache, causal: causal) }
        let hidden = x + r
        return hidden + mlp(postAttentionLayernorm(hidden))
    }
}
