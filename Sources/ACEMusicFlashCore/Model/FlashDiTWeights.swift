// The Flash DiT's weights as upstream's runtime holds them (`AceMusicFlashDiT.__init__` and `Tower.__init__` in
// acemusic/backend/mlx/dit.py): three Qwen3.5 towers loaded strictly from `layers.N.*` (cast to bf16, conv1d swapped),
// the backbone's six refiner constant sets taken out first, the two embedding tables, the patch-concatenated input
// weight, and every other tensor as stored.

import Foundation
import MLX
import MLXNN

public struct DiTConfig: Decodable {
    public let patchSize: Int
    public let tower: Qwen35Config
    public let textTower: Qwen35Config
    public let sampler: Sampler
    public struct Sampler: Decodable {
        public let numSteps: Int
        public let cfgScale: Float
        public let guidanceMode: String
        public let shift: Float
        public let apgMomentum: Float
        public let apgEta: Float
        public let apgNormThreshold: Float
        public let cfgIntervalStart: Float
        public let cfgIntervalEnd: Float
        enum CodingKeys: String, CodingKey {
            case numSteps = "num_steps", cfgScale = "cfg_scale", guidanceMode = "guidance_mode", shift
            case apgMomentum = "apg_momentum", apgEta = "apg_eta", apgNormThreshold = "apg_norm_threshold"
            case cfgIntervalStart = "cfg_interval_start", cfgIntervalEnd = "cfg_interval_end"
        }
    }
    enum CodingKeys: String, CodingKey { case patchSize = "patch_size", tower, textTower = "text_tower", sampler }
}

/// One tower: its decoder layers (q/k norms are `OffsetRMSNorm`: the same weight, offset at run time) and final norm.
public final class DiTTower: Module {
    public let config: Qwen35Config
    public let bidirectional: Bool
    @ModuleInfo(key: "layers") public var layers: [Qwen35DecoderLayer]
    /// Tensors the tower holds outside its strict-loaded layers. Kept in a plain struct so MLXNN's reflection does not
    /// list them as module parameters (upstream holds them as attributes of `Tower`, not of an nn.Module).
    public struct Held {
        public var norm: MLXArray
        public var refiner: [Int: (key: MLXArray, value: MLXArray, scale: MLXArray)] = [:]
    }
    public private(set) var held: Held
    /// `norm=` of `Tower`: the final norm weight as stored.
    public var norm: MLXArray { held.norm }
    /// layer → (key [heads, 16, dim], value [heads, 16, dim], scale []) for the backbone's layers 18–23.
    public var refiner: [Int: (key: MLXArray, value: MLXArray, scale: MLXArray)] { held.refiner }

    public init(_ c: Qwen35Config, bidirectional: Bool, norm: MLXArray) {
        config = c
        self.bidirectional = bidirectional
        held = Held(norm: norm)
        _layers.wrappedValue = (0 ..< c.numHiddenLayers).map { Qwen35DecoderLayer(c, index: $0) }
    }

    /// The fp32 gate lane: every layer parameter, the final norm and the refiner constants cast (the oracle's
    /// `cast_dit_fp32`, after upstream's own load).
    public func cast(to dtype: DType) {
        update(parameters: parameters().mapValues { $0.asType(dtype) })
        held.norm = held.norm.asType(dtype)
        for (i, r) in held.refiner { held.refiner[i] = (r.key.asType(dtype), r.value.asType(dtype), r.scale.asType(dtype)) }
        eval(self)
        eval([held.norm] + held.refiner.values.flatMap { [$0.key, $0.value, $0.scale] })
    }

    static let refinerFields = ["refiner_key", "refiner_value", "refiner_scale"]

    /// `_refiner_constants` then the strict per-layer load. `weights` holds this tower's keys with its prefix removed.
    func load(_ weights: [String: MLXArray]) throws -> [String] {
        var weights = weights
        var consumedOutside: [String] = []
        let found = Set(weights.keys.filter { Self.refinerFields.contains(String($0.split(separator: ".").last!)) })
        if found.isEmpty {
            if bidirectional { throw FlashLoadError.missing("refiner constants of the DiT backbone") }
        } else {
            let expected = Set((18 ..< 24).flatMap { i in Self.refinerFields.map { "layers.\(i).\($0)" } })
            guard bidirectional, config.numHiddenLayers == 24, config.hiddenSize == 2048, found == expected else {
                throw FlashLoadError.invalid("refiner constants must cover exactly the six final Flash DiT blocks")
            }
            for i in 18 ..< 24 {
                let key = weights.removeValue(forKey: "layers.\(i).refiner_key")!
                let value = weights.removeValue(forKey: "layers.\(i).refiner_value")!
                let scale = weights.removeValue(forKey: "layers.\(i).refiner_scale")!
                guard key.shape == [16, 2048], value.shape == key.shape, scale.shape == [], key.dtype == .bfloat16,
                      value.dtype == .bfloat16, scale.dtype == .float32 else {
                    throw FlashLoadError.invalid("refiner constants of layer \(i)")
                }
                let heads = (i == 19 || i == 23) ? config.numAttentionHeads : config.linearNumKeyHeads
                let dim = 2048 / heads
                let k = key.reshaped(16, heads, dim).transposed(1, 0, 2)
                let v = value.reshaped(16, heads, dim).transposed(1, 0, 2)
                eval(k, v, scale)
                held.refiner[i] = (k, v, scale)
                consumedOutside += Self.refinerFields.map { "layers.\(i).\($0)" }
            }
        }
        for (i, layer) in layers.enumerated() {
            let prefix = "layers.\(i)."
            var loaded: [String: MLXArray] = [:]
            for (key, tensor) in weights where key.hasPrefix(prefix) {
                let name = String(key.dropFirst(prefix.count))
                var value = tensor.asType(.bfloat16)
                if name.hasSuffix("conv1d.weight") { value = value.swappedAxes(1, 2) }
                loaded[name] = value
            }
            try layer.update(parameters: ModuleParameters.unflattened(loaded), verify: [.all])
        }
        eval(layers)
        return consumedOutside
    }
}

public final class FlashDiTWeights {
    public let config: DiTConfig
    public let prompt: DiTTower
    public let lyric: DiTTower
    public let backbone: DiTTower
    /// "prompt" / "lyric" → the embedding table as stored (16-bit text towers; their quantisation is V2b).
    public let embed: [String: MLXArray]
    public let patch: Int
    /// `concatenate([proj_in[..., i] for i in range(patch)], axis=1)`.
    public let inputWeight: MLXArray
    /// Every tensor neither tower nor embedding consumed, as stored.
    public let weights: [String: MLXArray]
    /// S0 accounting: every file key, and how it was consumed.
    public let fileKeys: [String]
    public let consumedByTowers: [String]
    public let consumedOutsideStrictLoad: [String]

    public init(directory: URL) throws {
        config = try JSONDecoder().decode(DiTConfig.self, from: Data(contentsOf: directory.appendingPathComponent("config.json")))
        var all = try loadArrays(url: directory.appendingPathComponent("weights.safetensors"))
        fileKeys = all.keys.sorted()
        func take(_ prefix: String) -> [String: MLXArray] {
            var out: [String: MLXArray] = [:]
            for key in all.keys where key.hasPrefix(prefix) {
                out[String(key.dropFirst(prefix.count))] = all.removeValue(forKey: key)
            }
            return out
        }
        func need(_ key: String) throws -> MLXArray {
            guard let v = all[key] else { throw FlashLoadError.missing(key) }
            return v
        }
        var towerKeys: [String] = []
        var outside: [String] = []
        func build(_ c: Qwen35Config, _ prefix: String, norm: String, bidirectional: Bool) throws -> DiTTower {
            let w = take(prefix)
            let tower = DiTTower(c, bidirectional: bidirectional, norm: try need(norm))
            let refinerKeys = try tower.load(w)
            outside += refinerKeys.map { prefix + $0 }
            towerKeys += w.keys.map { prefix + $0 }.filter { !outside.contains($0) }
            return tower
        }
        prompt = try build(config.textTower, "prompt_encoder.transformer.", norm: "prompt_encoder.norm.weight", bidirectional: false)
        lyric = try build(config.textTower, "lyrics_encoder.transformer.", norm: "lyrics_encoder.norm.weight", bidirectional: false)
        backbone = try build(config.tower, "model.transformer.", norm: "model.final_norm.weight", bidirectional: true)
        var embed: [String: MLXArray] = [:]
        for (name, prefix) in [("prompt", "prompt_encoder"), ("lyric", "lyrics_encoder")] {
            guard let w = all.removeValue(forKey: "\(prefix).embed_tokens.weight") else {
                throw FlashLoadError.missing("\(prefix).embed_tokens.weight")
            }
            embed[name] = w
            outside.append("\(prefix).embed_tokens.weight")
        }
        self.embed = embed
        let pin = try need("model.proj_in.weight")
        patch = pin.dim(-1)
        inputWeight = concatenated((0 ..< patch).map { pin[.ellipsis, $0] }, axis: 1)
        weights = all
        outside += all.keys.sorted()   // read from `self.weights` by name at run time
        consumedByTowers = towerKeys.sorted()
        consumedOutsideStrictLoad = outside.sorted()
        eval(Array(all.values) + [inputWeight] + Array(embed.values))
    }

    /// The loaded tensors, keyed as the V1 oracle keys them.
    public var loadedTensors: [String: MLXArray] {
        var t: [String: MLXArray] = [:]
        for (name, tower) in [("prompt", prompt), ("lyric", lyric), ("backbone", backbone)] {
            for (k, v) in tower.parameters().flattened() { t["\(name).\(k)"] = v }
            t["\(name).norm"] = tower.norm
            for (i, r) in tower.refiner {
                t["\(name).refiner.\(i).key"] = r.key
                t["\(name).refiner.\(i).value"] = r.value
                t["\(name).refiner.\(i).scale"] = r.scale
            }
        }
        for (name, w) in embed { t["embed.\(name).weight"] = w }
        t["input_weight"] = inputWeight
        for (k, v) in weights { t["weights.\(k)"] = v }
        return t
    }
}
