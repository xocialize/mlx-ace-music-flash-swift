// FlashDecoder.swift — the audio decoder (latents [frames, 128] at 25 Hz → stereo 48 kHz PCM), op for op with upstream's
// portable path in acemusic/backend/mlx/audio_decoder.py and istft.py (ref/acemusic @ bcd16f8, Apache-2.0; the decoder's
// weights are Apache-2.0, Epsilon Acoustic Revolution Lab). V2 lane Q gates it at fp32.
//
// The portable path is MLX convolutions with the per-frequency Snake and the phase interleave as Metal kernels, then the
// inverse STFT (irfft + an overlap-add kernel). Upstream's M5 fp16 `tensor_conv` path is speed work (AB-D-0162), not here.
// Transposed convolutions run as per-phase ordinary convolutions; their asymmetric zero padding is applied to the input
// before an unpadded convolution (the same sums: MLX convolution padding is zero padding).

import Foundation
import MLX
import MLXFast

public final class FlashDecoder {
    public static let fftSize = 4096
    public static let hopSize = 480
    public let parts: FlashDecoderWeights
    public var dtype: DType { parts.dtype }
    var weights: [String: MLXArray] { parts.weights }

    static let snakeKernel = MLXFast.metalKernel(
        name: "flash_snake_per_frequency", inputNames: ["x", "alpha", "inverse_beta"], outputNames: ["y"],
        source: """
            uint index = thread_position_in_grid.x;
            if (index >= SIZE) return;
            uint bin = (index / CHANNELS) % BINS;
            float value = x[index];
            float wave = sin(value * alpha[bin]);
            y[index] = fma(inverse_beta[bin] * wave, wave, value);
            """)

    static let interleaveKernel = MLXFast.metalKernel(
        name: "flash_interleave_frequency_phases", inputNames: ["low", "high", "shortcut"], outputNames: ["y"],
        source: """
            uint index = thread_position_in_grid.x;
            if (index >= SIZE) return;
            uint channel = index % CHANNELS;
            uint position = index / CHANNELS;
            uint phase = position % STRIDE;
            uint cell = position / STRIDE;
            uint group = STRIDE / 2;
            uint source = (cell * group + phase % group) * CHANNELS + channel;
            float value = phase < group ? low[source] : high[source];
            y[index] = value + shortcut[cell * CHANNELS + channel];
            """)

    static let overlapAddKernel = MLXFast.metalKernel(
        name: "flash_decoder_istft_overlap_add", inputNames: ["frames", "window"], outputNames: ["audio"],
        source: """
            uint index = thread_position_in_grid.x;
            if (index >= CHANNELS * SAMPLES) return;
            uint channel = index / SAMPLES;
            int sample = int(index % SAMPLES) + FFT_SIZE / 2;
            int first = max(0, (sample - FFT_SIZE + HOP_SIZE) / HOP_SIZE);
            int last = min(FRAMES - 1, sample / HOP_SIZE);
            float signal = 0.0f;
            float norm = 0.0f;
            for (int frame = first; frame <= last; ++frame) {
                int offset = sample - frame * HOP_SIZE;
                float w = window[offset];
                signal += frames[(channel * FRAMES + frame) * FFT_SIZE + offset] * w;
                norm += w * w;
            }
            audio[index] = signal / norm;
            """)

    public init(directory: URL, dtype: DType = .float16) throws {
        parts = try FlashDecoderWeights(directory: directory, dtype: dtype)
    }

    func w(_ key: String) -> MLXArray { weights[key]! }

    func linear(_ x: MLXArray, _ name: String) -> MLXArray { matmul(x, w("\(name).weight").T) + w("\(name).bias") }

    func snake(_ x: MLXArray, _ name: String) -> MLXArray {
        let alpha = w("\(name).alpha"), inverseBeta = w("\(name).inverse_beta")
        if x.ndim == 3 { return x + inverseBeta * square(sin(x * alpha)) }
        return Self.snakeKernel(
            [x, alpha, inverseBeta],
            template: [("SIZE", x.size), ("CHANNELS", x.dim(-1)), ("BINS", x.dim(-2))],
            grid: (x.size, 1, 1), threadGroup: (256, 1, 1), outputShapes: [x.shape], outputDTypes: [x.dtype])[0]
    }

    /// `mx.conv_general(x, weight, padding=(low, high))` on [B, T, F, C].
    func phaseConv(_ x: MLXArray, _ c: PhaseConvolution) -> MLXArray {
        let p = padded(x, widths: [.init((0, 0)), .init((c.low.0, c.high.0)), .init((c.low.1, c.high.1)), .init((0, 0))])
        return conv2d(p, c.weight, padding: 0)
    }

    /// `_block`: residual upsampling block → [B, T·s_t, F·s_f, C].
    func block(_ input: MLXArray, _ name: String, _ stride: (Int, Int)) -> MLXArray {
        let B = input.dim(0), T = input.dim(1), F = input.dim(2)
        let shortcut = linear(input, "\(name).projection") + w("\(name).transposed_conv.bias")
        var x = snake(input, "\(name).act")
        x = conv2d(x, w("\(name).conv1.weight"), padding: 1) + w("\(name).conv1.bias")
        x = snake(x, "\(name).act")
        let C = x.dim(-1)
        let convolutions = parts.upsample[name]!
        if stride.0 == 1 && stride.1 > 1 {
            precondition(convolutions.count == 2, "two frequency phase groups")
            let low = phaseConv(x, convolutions[0]), high = phaseConv(x, convolutions[1])
            let size = B * T * F * stride.1 * C
            return Self.interleaveKernel(
                [low, high, shortcut], template: [("SIZE", size), ("CHANNELS", C), ("STRIDE", stride.1)],
                grid: (size, 1, 1), threadGroup: (256, 1, 1), outputShapes: [[B, T, F * stride.1, C]],
                outputDTypes: [low.dtype])[0]
        }
        var phases: [[Int]: MLXArray] = [:]
        for c in convolutions {
            let tPhases = c.timeTaps.keys.sorted(), fPhases = c.frequencyTaps.keys.sorted()
            let y = phaseConv(x, c).reshaped(B, T, F, tPhases.count, fPhases.count, C)
            for (ti, tp) in tPhases.enumerated() {
                for (fi, fp) in fPhases.enumerated() { phases[[tp, fp]] = y[0..., 0..., 0..., ti, fi] }
            }
        }
        let rows = (0 ..< stride.0).map { t in stacked((0 ..< stride.1).map { f in phases[[t, f]]! }, axis: 3) }
        let out = stacked(rows, axis: 2) + shortcut.expandedDimensions(axes: [2, 4])
        return out.reshaped(B, T * stride.0, F * stride.1, C)
    }

    /// `_spectrum`: [B, frames, 128] → [B·2, 4·frames, 2048, 2] (left rows first).
    func spectrum(_ latent: MLXArray) -> MLXArray {
        let B = latent.dim(0), frames = latent.dim(1)
        let name = "bottleneck_block"
        var x = linear(snake(latent, "\(name).act"), "\(name).conv1")
        x = linear(snake(x, "\(name).act2"), "\(name).conv2") + linear(latent, "\(name).shortcut")
        x = x.reshaped(B, frames, 8 * parts.config.width, 8).transposed(0, 1, 3, 2)
        x = block(x, "pre_split_block", (1, 1))
        eval(x)
        x = concatenated(split(x, parts: 2, axis: -1), axis: 0)
        for (i, stride) in FlashDecoderWeights.strides.enumerated() {
            x = block(x, "decoder_stream.\(i)", stride)
            eval(x)
        }
        return conv2d(x, w("output_conv.weight"), padding: 3) + w("output_conv.bias")
    }

    static let window: MLXArray = {
        let samples = MLXArray(0 ..< fftSize).asType(.float32)
        return 0.5 - 0.5 * cos(samples * Float(2 * Double.pi / Double(fftSize)))
    }()

    /// `overlap_add`: frames [channels, T, 4096] → [channels, samples].
    static func overlapAdd(_ frames: MLXArray, samples: Int) -> MLXArray {
        let channels = frames.dim(0), time = frames.dim(1)
        return overlapAddKernel(
            [frames, window],
            template: [("CHANNELS", channels), ("SAMPLES", samples), ("FRAMES", time), ("FFT_SIZE", fftSize),
                       ("HOP_SIZE", hopSize)],
            grid: (channels * samples, 1, 1), threadGroup: (min(256, channels * samples), 1, 1),
            outputShapes: [[channels, samples]], outputDTypes: [.float32])[0]
    }

    /// `_decode_chunks`: [n, frames, 128] → [n, 2, frames · samples_per_latent].
    func decodeChunks(_ chunks: MLXArray) -> MLXArray {
        let count = chunks.dim(0), frames = chunks.dim(1)
        let s = spectrum(chunks.asType(dtype)).asType(.float32)
        let bins = padded(s[.ellipsis, 0] + MLXArray(real: 0, imaginary: 1) * s[.ellipsis, 1],
                          widths: [.init((0, 0)), .init((0, 0)), .init((0, 1))])
        let signal = irfft(bins, n: Self.fftSize, axis: -1)
        let audio = Self.overlapAdd(signal, samples: frames * parts.config.samplesPerLatent)
        return audio.reshaped(2, count, -1).swappedAxes(0, 1)
    }

    /// `decode(latent, start_sample)` with chunk_batch 1: 128-frame chunks every 96, the last aligned to the end, each
    /// contributing its samples away from the overlap margins, from `startSample` on. Returns [samples, 2] float32.
    public func decode(_ latentIn: MLXArray, startSample: Int = 0) -> MLXArray {
        let latent = latentIn.asType(.float32)
        let total = latent.dim(0), spl = parts.config.samplesPerLatent
        precondition(startSample >= 0 && startSample <= total * spl, "start_sample outside latent window")
        if startSample == total * spl { return MLXArray.zeros([0, 2], dtype: .float32) }
        let chunk = parts.config.chunkFrames, hop = chunk - parts.config.chunkOverlap
        var starts = Array(stride(from: 0, through: total - chunk, by: hop))
        if starts.isEmpty || starts.last! + chunk != total { starts.append(max(0, total - chunk)) }
        let margin = (parts.config.chunkOverlap / 2) * spl
        var position = startSample
        var pieces: [MLXArray] = []
        for (index, start) in starts.enumerated() {
            let last = index == starts.count - 1
            var groupEnd = min(total, start + chunk) * spl
            if !last { groupEnd -= margin }
            if groupEnd <= position { continue }
            let audio = decodeChunks(latent[start ..< min(total, start + chunk)].expandedDimensions(axis: 0))
            let end = audio.dim(-1) - (last ? 0 : margin)
            let absoluteEnd = start * spl + end
            if absoluteEnd <= position { continue }
            let piece = audio[0, 0..., (position - start * spl) ..< end].T
            eval(piece)
            pieces.append(piece)
            position = absoluteEnd
        }
        return pieces.isEmpty ? MLXArray.zeros([0, 2], dtype: .float32) : concatenated(pieces, axis: 0)
    }
}
