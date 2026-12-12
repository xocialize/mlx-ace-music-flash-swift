// The Flash audio decoder's weights as upstream's runtime holds them (`AceMusicFlashAudioDecoder.__init__`, portable
// path: MLX convolutions): every tensor cast to the decoder dtype (fp16 by default), each transposed convolution split into
// per-phase ordinary convolutions (`_phases`, `_phase_convolutions`), and the shortcut bias folded as the M5 tensor path
// folds it.

import Foundation
import MLX

public struct PhaseConvolution {
    public let weight: MLXArray          // (out · phases, taps_t, taps_f, in) — the phases' kernels concatenated on axis 0
    public let low: (Int, Int)           // (time, frequency) low padding
    public let high: (Int, Int)
    public let timeTaps: [Int: [Int]]    // output phase → tap indices, in correlation order
    public let frequencyTaps: [Int: [Int]]
}

public final class FlashDecoderWeights {
    /// (time stride, frequency stride) of the seven upsampling blocks.
    public static let strides: [(Int, Int)] = [(2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2)]
    public static let blocks: [(String, (Int, Int))] =
        [("pre_split_block", (1, 1))] + strides.enumerated().map { ("decoder_stream.\($0.offset)", $0.element) }

    public struct Config: Decodable {
        public let width: Int
        public let latentChannels: Int
        public let fftSize: Int
        public let hopSize: Int
        public let samplesPerLatent: Int
        public let chunkFrames: Int
        public let chunkOverlap: Int
        enum CodingKeys: String, CodingKey {
            case width, latentChannels = "latent_channels", fftSize = "fft_size", hopSize = "hop_size"
            case samplesPerLatent = "samples_per_latent", chunkFrames = "chunk_frames", chunkOverlap = "chunk_overlap"
        }
    }

    public let config: Config
    public let dtype: DType
    /// What is left after the transposed-convolution weights were split.
    public let weights: [String: MLXArray]
    public let upsample: [String: [PhaseConvolution]]
    /// `projection.bias + transposed_conv.bias`, in the decoder dtype.
    public let foldedBias: [String: MLXArray]
    public let fileKeys: [String]

    /// `_phases(kernel, stride)`: groups of phases sharing a padding, as (taps per phase, low, high), in first-seen order.
    public static func phases(kernel: Int, stride: Int) -> [(taps: [Int: [Int]], low: Int, high: Int)] {
        let padding = (kernel - stride) / 2, count = kernel / stride
        var order: [[Int]] = []
        var groups: [[Int]: [Int: [Int]]] = [:]
        for phase in 0 ..< stride {
            let shift = (phase + padding) / stride, first = (phase + padding) % stride
            let taps = (0 ..< count).map { stride * (count - 1 - $0) + first }
            let key = [count - 1 - shift, shift]
            if groups[key] == nil { order.append(key) ; groups[key] = [:] }
            groups[key]![phase] = taps
        }
        return order.map { (groups[$0]!, $0[0], $0[1]) }
    }

    public init(directory: URL, dtype: DType = .float16) throws {
        config = try JSONDecoder().decode(Config.self, from: Data(contentsOf: directory.appendingPathComponent("config.json")))
        self.dtype = dtype
        let raw = try loadArrays(url: directory.appendingPathComponent("weights.safetensors"))
        fileKeys = raw.keys.sorted()
        var w = raw.mapValues { $0.asType(dtype) }
        eval(Array(w.values))
        var upsample: [String: [PhaseConvolution]] = [:]
        for (name, stride) in Self.blocks {
            guard let weight = w.removeValue(forKey: "\(name).transposed_conv.weight") else {
                throw FlashLoadError.missing("\(name).transposed_conv.weight")
            }
            // weight: (out, kernel_time, kernel_frequency, in)
            var convolutions: [PhaseConvolution] = []
            for (tTaps, tLow, tHigh) in Self.phases(kernel: weight.dim(1), stride: stride.0) {
                for (fTaps, fLow, fHigh) in Self.phases(kernel: weight.dim(2), stride: stride.1) {
                    var kernels: [MLXArray] = []
                    for t in tTaps.keys.sorted() {   // Python's dict order: phases in increasing order
                        for f in fTaps.keys.sorted() {
                            let tIdx = MLXArray(tTaps[t]!.map { Int32($0) })
                            let fIdx = MLXArray(fTaps[f]!.map { Int32($0) })
                            kernels.append(weight.take(tIdx, axis: 1).take(fIdx, axis: 2))
                        }
                    }
                    convolutions.append(PhaseConvolution(
                        weight: concatenated(kernels, axis: 0), low: (tLow, fLow), high: (tHigh, fHigh),
                        timeTaps: tTaps, frequencyTaps: fTaps))
                }
            }
            upsample[name] = convolutions
        }
        var folded: [String: MLXArray] = [:]
        for (name, _) in Self.blocks {
            guard let p = w["\(name).projection.bias"], let t = w["\(name).transposed_conv.bias"] else {
                throw FlashLoadError.missing("\(name) biases")
            }
            folded[name] = p + t
        }
        eval(upsample.values.flatMap { $0.map(\.weight) } + Array(folded.values))
        weights = w
        self.upsample = upsample
        foldedBias = folded
    }

    /// The loaded tensors, keyed as the V1 oracle keys them.
    public var loadedTensors: [String: MLXArray] {
        var t: [String: MLXArray] = [:]
        for (k, v) in weights { t["weights.\(k)"] = v }
        for (name, list) in upsample { for (j, c) in list.enumerated() { t["upsample.\(name).\(j).weight"] = c.weight } }
        for (name, b) in foldedBias { t["folded_bias.\(name)"] = b }
        return t
    }
}
