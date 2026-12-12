// The Flash language model's weights as upstream's runtime holds them: mlx-lm `qwen3_5` loading of `lm/` (or a
// pre-quantised `lm-mlx-*bit/`), and the loop constants `acemusic/lm/flash_loop.py` builds from `<checkpoint>/loop/`.

import Foundation
import MLX
import MLXNN
import MLXRandom

public enum FlashLoadError: Error, CustomStringConvertible {
    case missing(String)
    case invalid(String)
    public var description: String {
        switch self {
        case .missing(let s): return "missing: \(s)"
        case .invalid(let s): return "invalid: \(s)"
        }
    }
}

/// `language_model.model` of mlx-lm's Qwen3.5: the 24 physical layers, the tied embedding table and the final norm.
public final class FlashTextModel: Module {
    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "layers") public var layers: [Qwen35DecoderLayer]
    @ModuleInfo(key: "norm") public var norm: NormWeight

    public init(_ c: Qwen35Config, vocabulary: Int) {
        _embedTokens.wrappedValue = Embedding(embeddingCount: vocabulary, dimensions: c.hiddenSize)
        _layers.wrappedValue = (0 ..< c.numHiddenLayers).map { Qwen35DecoderLayer(c, index: $0) }
        _norm.wrappedValue = NormWeight(c.hiddenSize, eps: c.rmsNormEps)
    }
}

/// The loop boundary's constants (`_Loop` in flash_loop.py).
public struct FlashLoop {
    public let layout: [Int]          // prelude, core, coda layer counts
    public let depth: Int             // core visits
    public let orthoEps: Float?       // nil: additive injection
    public let projection: MLXArray   // [H, H] bf16
    public let scale: MLXArray        // [H] bf16
    public let decay: MLXArray        // [H] bf16
    public let initial: MLXArray      // [CONTEXT, H] bf16

    public static let context = 24576

    struct Config: Decodable {
        let layout: [Int]?
        let depth: Int?
        let injection: String?
        let orthoEps: Double?
        enum CodingKeys: String, CodingKey { case layout, depth, injection, orthoEps = "ortho_eps" }
    }

    /// `depth` is the serving depth (`ACEMUSIC_LOOP_DEPTH`, default 2), not the config's.
    public static func load(directory: URL, width: Int, depth: Int = 2) throws -> FlashLoop {
        let configURL = directory.appendingPathComponent("config.json")
        let config = try JSONDecoder().decode(Config.self, from: Data(contentsOf: configURL))
        var eps: Float? = nil
        if config.injection == "orthoinj" {
            guard let e = config.orthoEps, e.isFinite, e > 0 else { throw FlashLoadError.invalid("ortho_eps in \(configURL.path)") }
            eps = Float(e)
        }
        let w = try loadArrays(url: directory.appendingPathComponent("weights.safetensors"))
        guard let p = w["projection.weight"], let dt = w["dt_bias"], let la = w["log_a"] else {
            throw FlashLoadError.missing("loop weights in \(directory.path)")
        }
        let projection = p.asType(.bfloat16)
        let step = softplus(dt.asType(.float32))
        let scale = step.asType(.bfloat16)
        let decay = exp(-step * exp(la.asType(.float32))).asType(.bfloat16)
        let initial: MLXArray
        let table = directory.appendingPathComponent("initial_state.safetensors")
        if FileManager.default.fileExists(atPath: table.path) {
            guard let t = try loadArrays(url: table)["initial_state"] else { throw FlashLoadError.missing("initial_state") }
            initial = t
        } else {
            // flash_loop.py: mx.random.normal((CONTEXT, width), dtype=bf16, key=mx.random.key(42)) / math.sqrt(width)
            let n = MLXRandom.normal([context, width], dtype: .bfloat16, key: MLXRandom.key(42))
            initial = n / Float(Double(width).squareRoot())
        }
        eval(projection, scale, decay, initial)
        return FlashLoop(layout: config.layout ?? [8, 8, 8], depth: depth, orthoEps: eps,
                         projection: projection, scale: scale, decay: decay, initial: initial)
    }
}

public final class FlashLanguageModel {
    public let config: Qwen35Config
    public let model: FlashTextModel
    public let loop: FlashLoop
    public let quantization: (groupSize: Int, bits: Int)?
    /// Keys of the checkpoint after mlx-lm's rename, before loading (the S0 contract's right-hand side).
    public let checkpointKeys: [String]

    /// The module's parameter paths under `language_model.model.` (the S0 contract's left-hand side).
    public var modulePaths: [String] {
        model.parameters().flattened().map { "language_model.model." + $0.0 }
    }

    /// The loaded tensors, keyed as the V1 oracle keys them.
    public var loadedTensors: [String: MLXArray] {
        var t: [String: MLXArray] = [:]
        for (k, v) in model.parameters().flattened() { t["language_model.model." + k] = v }
        t["loop.projection"] = loop.projection
        t["loop.scale"] = loop.scale
        t["loop.decay"] = loop.decay
        t["loop.initial"] = loop.initial
        return t
    }

    struct TopConfig: Decodable {
        let textConfig: Qwen35Config
        let vocabSize: Int?
        let quantization: Quant?
        struct Quant: Decodable {
            let groupSize: Int
            let bits: Int
            let mode: String?
            enum CodingKeys: String, CodingKey { case groupSize = "group_size", bits, mode }
        }
        enum CodingKeys: String, CodingKey { case textConfig = "text_config", vocabSize = "vocab_size", quantization }
    }

    static let normSuffixes = [".input_layernorm.weight", ".post_attention_layernorm.weight", "model.norm.weight",
                               ".q_norm.weight", ".k_norm.weight"]

    /// mlx-lm `qwen3_5.Model.sanitize` + `TextModel.sanitize`, for the keys this checkpoint has (no vision tower, no MTP
    /// head in the Flash checkpoints; anything of that kind is dropped as mlx-lm drops it).
    public static func sanitize(_ raw: [String: MLXArray]) -> [String: MLXArray] {
        var renamed: [String: MLXArray] = [:]
        for (key, value) in raw {
            if key.hasPrefix("vision_tower") || key.hasPrefix("model.visual") { continue }
            var k = key
            if k.hasPrefix("model.language_model") {
                k = k.replacingOccurrences(of: "model.language_model", with: "language_model.model")
            } else if !k.hasPrefix("language_model.") {
                k = "language_model." + k
            }
            renamed[k] = value
        }
        renamed = renamed.filter { !$0.key.contains("mtp.") }
        renamed.removeValue(forKey: "language_model.lm_head.weight")   // tied embeddings
        let unsanitizedConv = renamed.contains { $0.key.contains("conv1d.weight") && $0.value.dim(-1) != 1 }
        var out: [String: MLXArray] = [:]
        for (k, v) in renamed {
            var value = v
            if k.contains("conv1d.weight") && v.dim(-1) != 1 { value = v.movedAxis(source: 2, destination: 1) }
            if unsanitizedConv && normSuffixes.contains(where: { k.hasSuffix($0) }) && v.ndim == 1 {
                value = v + 1.0   // in the stored dtype, as `v + 1.0` on an mx.array
            }
            out[k] = value
        }
        return out
    }

    public init(directory: URL, loopDepth: Int = 2) throws {
        let top = try JSONDecoder().decode(TopConfig.self, from: Data(contentsOf: directory.appendingPathComponent("config.json")))
        config = top.textConfig
        let vocabulary = top.textConfig.vocabSize ?? top.vocabSize ?? 0
        let model = FlashTextModel(config, vocabulary: vocabulary)
        let raw = try loadArrays(url: directory.appendingPathComponent("model.safetensors"))
        let weights = Self.sanitize(raw)
        checkpointKeys = weights.keys.sorted()
        let prefix = "language_model.model."
        var local: [String: MLXArray] = [:]
        for (k, v) in weights {
            guard k.hasPrefix(prefix) else { throw FlashLoadError.invalid("unexpected key \(k)") }
            local[String(k.dropFirst(prefix.count))] = v
        }
        if let q = top.quantization {
            // mlx-lm: quantise exactly the layers the checkpoint stores scales for.
            quantize(model: model, groupSize: q.groupSize, bits: q.bits, mode: .affine) { path, _ in
                local["\(path).scales"] != nil
            }
            quantization = (q.groupSize, q.bits)
        } else {
            quantization = nil
        }
        try model.update(parameters: ModuleParameters.unflattened(local), verify: [.all])
        eval(model)
        self.model = model
        loop = try FlashLoop.load(directory: directory.appendingPathComponent("loop"), width: config.hiddenSize, depth: loopDepth)
    }
}
