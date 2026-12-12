// Qwen3.5 decoder blocks as the Flash language model and DiT towers hold them: the parameter structure of mlx-lm's
// `qwen3_5` (DecoderLayer, GatedDeltaNet, Attention, MLP), so a checkpoint's keys load into it by name.
// The forward passes are V2 (WIP/ace-music-flash-port/MEASUREMENTS.md).

import Foundation
import MLX
import MLXNN

/// The text-tower configuration (`text_config` of `lm/config.json`, `tower` / `text_tower` of `dit/config.json`).
public struct Qwen35Config: Codable, Sendable {
    public var hiddenSize: Int
    public var intermediateSize: Int
    public var numHiddenLayers: Int
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var headDim: Int
    public var linearNumValueHeads: Int
    public var linearNumKeyHeads: Int
    public var linearKeyHeadDim: Int
    public var linearValueHeadDim: Int
    public var linearConvKernelDim: Int
    public var rmsNormEps: Float
    public var fullAttentionInterval: Int
    public var vocabSize: Int?
    public var tieWordEmbeddings: Bool?
    public var attnOutputGate: Bool?
    public var ropeTheta: Float
    public var partialRotaryFactor: Float

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size", intermediateSize = "intermediate_size", numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads", numKeyValueHeads = "num_key_value_heads", headDim = "head_dim"
        case linearNumValueHeads = "linear_num_value_heads", linearNumKeyHeads = "linear_num_key_heads"
        case linearKeyHeadDim = "linear_key_head_dim", linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim", rmsNormEps = "rms_norm_eps"
        case fullAttentionInterval = "full_attention_interval", vocabSize = "vocab_size"
        case tieWordEmbeddings = "tie_word_embeddings", attnOutputGate = "attn_output_gate"
        case ropeParameters = "rope_parameters"
    }

    enum RopeKeys: String, CodingKey { case ropeTheta = "rope_theta", partialRotaryFactor = "partial_rotary_factor" }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        numHiddenLayers = try c.decode(Int.self, forKey: .numHiddenLayers)
        numAttentionHeads = try c.decode(Int.self, forKey: .numAttentionHeads)
        numKeyValueHeads = try c.decode(Int.self, forKey: .numKeyValueHeads)
        headDim = try c.decode(Int.self, forKey: .headDim)
        linearNumValueHeads = try c.decode(Int.self, forKey: .linearNumValueHeads)
        linearNumKeyHeads = try c.decode(Int.self, forKey: .linearNumKeyHeads)
        linearKeyHeadDim = try c.decode(Int.self, forKey: .linearKeyHeadDim)
        linearValueHeadDim = try c.decode(Int.self, forKey: .linearValueHeadDim)
        linearConvKernelDim = try c.decode(Int.self, forKey: .linearConvKernelDim)
        rmsNormEps = try c.decode(Float.self, forKey: .rmsNormEps)
        // mlx-lm's TextModelArgs default; the DiT backbone's `tower` config omits it.
        fullAttentionInterval = try c.decodeIfPresent(Int.self, forKey: .fullAttentionInterval) ?? 4
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize)
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings)
        attnOutputGate = try c.decodeIfPresent(Bool.self, forKey: .attnOutputGate)
        let rope = try c.nestedContainer(keyedBy: RopeKeys.self, forKey: .ropeParameters)
        ropeTheta = try rope.decode(Float.self, forKey: .ropeTheta)
        partialRotaryFactor = try rope.decode(Float.self, forKey: .partialRotaryFactor)
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(numHiddenLayers, forKey: .numHiddenLayers)
    }

    /// mlx-lm `DecoderLayer.is_linear`: every `full_attention_interval`-th layer is full attention.
    public func isLinear(_ layer: Int) -> Bool { (layer + 1) % fullAttentionInterval != 0 }
}

/// RMSNorm weight holder (mlx-lm `nn.RMSNorm`, `Qwen3NextRMSNormGated`, and the DiT's `OffsetRMSNorm` share it).
public final class NormWeight: Module {
    public let weight: MLXArray
    public let eps: Float
    public init(_ dimensions: Int, eps: Float) {
        self.weight = MLXArray.ones([dimensions])
        self.eps = eps
    }
}

public final class GatedDeltaNet: Module {
    public let config: Qwen35Config
    @ModuleInfo(key: "conv1d") public var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkv") public var inProjQKV: Linear
    @ModuleInfo(key: "in_proj_z") public var inProjZ: Linear
    @ModuleInfo(key: "in_proj_b") public var inProjB: Linear
    @ModuleInfo(key: "in_proj_a") public var inProjA: Linear
    @ParameterInfo(key: "dt_bias") public var dtBias: MLXArray
    @ParameterInfo(key: "A_log") public var aLog: MLXArray
    @ModuleInfo(key: "norm") public var norm: NormWeight
    @ModuleInfo(key: "out_proj") public var outProj: Linear

    public init(_ c: Qwen35Config) {
        config = c
        let keyDim = c.linearKeyHeadDim * c.linearNumKeyHeads
        let valueDim = c.linearValueHeadDim * c.linearNumValueHeads
        let convDim = keyDim * 2 + valueDim
        _conv1d.wrappedValue = Conv1d(
            inputChannels: convDim, outputChannels: convDim, kernelSize: c.linearConvKernelDim,
            padding: 0, groups: convDim, bias: false)
        _inProjQKV.wrappedValue = Linear(c.hiddenSize, convDim, bias: false)
        _inProjZ.wrappedValue = Linear(c.hiddenSize, valueDim, bias: false)
        _inProjB.wrappedValue = Linear(c.hiddenSize, c.linearNumValueHeads, bias: false)
        _inProjA.wrappedValue = Linear(c.hiddenSize, c.linearNumValueHeads, bias: false)
        _dtBias.wrappedValue = MLXArray.ones([c.linearNumValueHeads])
        _aLog.wrappedValue = MLXArray.zeros([c.linearNumValueHeads])
        _norm.wrappedValue = NormWeight(c.linearValueHeadDim, eps: c.rmsNormEps)
        _outProj.wrappedValue = Linear(valueDim, c.hiddenSize, bias: false)
    }
}

public final class GatedAttention: Module {
    public let config: Qwen35Config
    @ModuleInfo(key: "q_proj") public var qProj: Linear
    @ModuleInfo(key: "k_proj") public var kProj: Linear
    @ModuleInfo(key: "v_proj") public var vProj: Linear
    @ModuleInfo(key: "o_proj") public var oProj: Linear
    @ModuleInfo(key: "q_norm") public var qNorm: NormWeight
    @ModuleInfo(key: "k_norm") public var kNorm: NormWeight

    public init(_ c: Qwen35Config) {
        config = c
        // attn_output_gate: q_proj emits the query and its gate.
        _qProj.wrappedValue = Linear(c.hiddenSize, c.numAttentionHeads * c.headDim * 2, bias: false)
        _kProj.wrappedValue = Linear(c.hiddenSize, c.numKeyValueHeads * c.headDim, bias: false)
        _vProj.wrappedValue = Linear(c.hiddenSize, c.numKeyValueHeads * c.headDim, bias: false)
        _oProj.wrappedValue = Linear(c.numAttentionHeads * c.headDim, c.hiddenSize, bias: false)
        _qNorm.wrappedValue = NormWeight(c.headDim, eps: c.rmsNormEps)
        _kNorm.wrappedValue = NormWeight(c.headDim, eps: c.rmsNormEps)
    }
}

public final class SwiGLU: Module {
    @ModuleInfo(key: "gate_proj") public var gateProj: Linear
    @ModuleInfo(key: "up_proj") public var upProj: Linear
    @ModuleInfo(key: "down_proj") public var downProj: Linear
    public init(_ c: Qwen35Config) {
        _gateProj.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: false)
        _upProj.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: false)
        _downProj.wrappedValue = Linear(c.intermediateSize, c.hiddenSize, bias: false)
    }
}

public final class Qwen35DecoderLayer: Module {
    public let index: Int
    public let isLinear: Bool
    @ModuleInfo(key: "linear_attn") public var linearAttn: GatedDeltaNet?
    @ModuleInfo(key: "self_attn") public var selfAttn: GatedAttention?
    @ModuleInfo(key: "mlp") public var mlp: SwiGLU
    @ModuleInfo(key: "input_layernorm") public var inputLayernorm: NormWeight
    @ModuleInfo(key: "post_attention_layernorm") public var postAttentionLayernorm: NormWeight

    public init(_ c: Qwen35Config, index: Int) {
        self.index = index
        isLinear = c.isLinear(index)
        _linearAttn.wrappedValue = isLinear ? GatedDeltaNet(c) : nil
        _selfAttn.wrappedValue = isLinear ? nil : GatedAttention(c)
        _mlp.wrappedValue = SwiGLU(c)
        _inputLayernorm.wrappedValue = NormWeight(c.hiddenSize, eps: c.rmsNormEps)
        _postAttentionLayernorm.wrappedValue = NormWeight(c.hiddenSize, eps: c.rmsNormEps)
    }
}
