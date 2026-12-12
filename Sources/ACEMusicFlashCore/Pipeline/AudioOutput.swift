// AudioOutput.swift — upstream's listening output, acemusic/audio_output.py (ref/acemusic @ bcd16f8, Apache-2.0):
// one stereo gain to -16 LUFS (BS.1770 K-weighting, 400 ms blocks on a 100 ms hop, the -70 LUFS and relative gates),
// an oversampled exponential soft clip per 4 s block with 70 samples of context, and a 24-bit WAV.
//
// The resamplers are scipy.signal.resample_poly(·, 4, 1) and (·, 1, 4) with upstream's 271-tap Hann-windowed sinc, which
// reduce to centred convolutions: up[j] = Σᵢ 4·h[i]·x↑[j + 135 − i], down[j] = Σᵢ h[i]·x[4j + 135 − i].

import Foundation

public enum AudioOutput {
    public static let rate = 48_000
    static let block = rate * 4
    static let hop = rate / 10
    static let targetLUFS = -16.0
    static let context = 70
    static let kWeight: [[Double]] = [
        [1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241, 0.73248077421585],
        [1, -2, 1, 1, -1.99004745483398, 0.99007225036621],
    ]
    static let fir: [Float] = (-135 ... 135).map { k in
        let phase = Double(k) * (0.95 / 4)
        let sinc = phase == 0 ? 1.0 : sin(Double.pi * phase) / (Double.pi * phase)
        let c = cos(min(max(phase, -32), 32) * Double.pi / 64)
        return Float(sinc * (c * c) * (0.95 / 4))
    }

    /// `track_gain`: interleaved stereo float32 → one gain.
    public static func trackGain(_ audio: [Float]) -> Double {
        let frames = audio.count / 2
        if frames == 0 { return 1 }
        var z = [Double](repeating: 0, count: 8)  // [channel][section][2]
        var energies: [Double] = []
        var start = 0
        while start < frames {
            let n = min(block, frames - start)
            var power = [Double](repeating: 0, count: n)
            for i in 0 ..< n {
                var sum = 0.0
                for ch in 0 ..< 2 {
                    var x = Double(audio[(start + i) * 2 + ch])
                    for s in 0 ..< 2 {
                        let c = kWeight[s], zi = ch * 4 + s * 2
                        let y = c[0] * x + z[zi]
                        z[zi] = c[1] * x - c[4] * y + z[zi + 1]
                        z[zi + 1] = c[2] * x - c[5] * y
                        x = y
                    }
                    sum = ch == 0 ? x * x : sum + x * x
                }
                power[i] = sum
            }
            if frames < 4 * hop { power += [Double](repeating: 0, count: 4 * hop - power.count) }
            let hops = power.count / hop
            for h in 0 ..< hops { energies.append(power[(h * hop) ..< ((h + 1) * hop)].reduce(0, +) / Double(hop)) }
            start += block
        }
        guard energies.count >= 4 else { return 1 }
        let blocks = (0 ... (energies.count - 4)).map { i in
            energies[i + 3] * 0.25 + energies[i + 2] * 0.25 + energies[i + 1] * 0.25 + energies[i] * 0.25
        }
        let audible = blocks.filter { $0 > pow(10, (-70 + 0.691) / 10) }
        if audible.isEmpty { return 1 }
        let mean = audible.reduce(0, +) / Double(audible.count)
        let gated = audible.filter { $0 >= mean * 0.1 }
        let loudness = -0.691 + 10 * log10(gated.reduce(0, +) / Double(gated.count))
        return pow(10, (targetLUFS - loudness) / 20)
    }

    /// `soft_clip` of one channel.
    static func softClip(_ x: [Float]) -> [Float] {
        let n = x.count
        if n == 0 { return x }
        let up4 = fir.map { $0 * 4 }
        var up = [Float](repeating: 0, count: 4 * n)
        for j in 0 ..< 4 * n {
            var acc: Float = 0
            var i = (j + 135) % 4
            while i <= 270 {
                let p = j + 135 - i
                if p >= 0 && p < 4 * n { acc += up4[i] * x[p / 4] }
                i += 4
            }
            up[j] = acc
        }
        let threshold = Float(pow(10.0, -0.01 / 20)), knee = Float(pow(10.0, -2.0 / 20))
        let room = Float(pow(10.0, -0.01 / 20) - pow(10.0, -2.0 / 20))
        for j in 0 ..< up.count {
            let mag = abs(up[j])
            if mag > knee {
                let sign: Float = up[j] > 0 ? 1 : (up[j] < 0 ? -1 : 0)
                up[j] = sign * (threshold - room * exp(-(mag - knee) / room))
            }
        }
        let outCount = n  // resample_poly(·, 1, 4) of 4n samples gives n
        var out = [Float](repeating: 0, count: outCount)
        for j in 0 ..< outCount {
            var acc: Float = 0
            for i in 0 ... 270 {
                let p = 4 * j + 135 - i
                if p >= 0 && p < up.count { acc += fir[i] * up[p] }
            }
            out[j] = min(max(acc, -1), 1)
        }
        return out
    }

    /// `processed_range`: frames [start, end) with both filter tails, interleaved.
    static func processedRange(_ audio: [Float], start: Int, end: Int, gain: Double) -> [Float] {
        let frames = audio.count / 2
        let left = max(0, start - context), right = min(frames, end + context)
        let g = Float(gain)
        var result = [Float](repeating: 0, count: (end - start) * 2)
        for ch in 0 ..< 2 {
            let channel = (left ..< right).map { audio[$0 * 2 + ch] * g }
            let clipped = softClip(channel)
            for i in 0 ..< (end - start) { result[i * 2 + ch] = clipped[start - left + i] }
        }
        return result
    }

    /// `write_wav`: a 24-bit stereo WAV of interleaved float32 PCM; returns the applied gain.
    @discardableResult
    public static func writeWAV(_ audio: [Float], to url: URL) throws -> Double {
        precondition(audio.allSatisfy(\.isFinite), "Non-finite decoder PCM")
        let gain = trackGain(audio)
        let frames = audio.count / 2
        var data = Data()
        func u32(_ v: Int) { var x = UInt32(v).littleEndian; data.append(Data(bytes: &x, count: 4)) }
        func u16(_ v: Int) { var x = UInt16(v).littleEndian; data.append(Data(bytes: &x, count: 2)) }
        let bytes = frames * 6
        data.append(contentsOf: Array("RIFF".utf8)); u32(36 + bytes); data.append(contentsOf: Array("WAVE".utf8))
        data.append(contentsOf: Array("fmt ".utf8)); u32(16); u16(1); u16(2); u32(rate); u32(rate * 6); u16(6); u16(24)
        data.append(contentsOf: Array("data".utf8)); u32(bytes)
        var start = 0
        while start < frames {
            let end = min(start + block, frames)
            for v in processedRange(audio, start: start, end: end, gain: gain) {
                let i = Int32(max(-8_388_608, min(8_388_607, (v * 8_388_608).rounded(.toNearestOrEven))))
                data.append(UInt8(truncatingIfNeeded: i)); data.append(UInt8(truncatingIfNeeded: i >> 8))
                data.append(UInt8(truncatingIfNeeded: i >> 16))
            }
            start = end
        }
        try data.write(to: url, options: .atomic)
        return gain
    }
}
