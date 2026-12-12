// The README's example, compiled (never run: it needs the weights). Keep it in step with README.md.
import Foundation
import MLX
@testable import ACEMusicFlashCore

func readmeExample() throws {
    
    setenv("MLX_ENABLE_TF32", "0", 1); setenv("MLX_CONV_WINOGRAD", "0", 1)   // before the first MLX op, as upstream runs
    MLX.GPU.set(cacheLimit: 2 << 30)                                          // upstream's workers cap the cache at 2 GiB
    let weights = URL(fileURLWithPath: "ace-music-v1-flash")
    
    // 1. The language model writes a plan, an ABC score and 25 Hz music tokens.
    var stages: FlashStages? = try FlashStages(lm: FlashLanguageModel(directory: weights.appendingPathComponent("lm")),
                                               tokenizer: BPETokenizer(directory: weights.appendingPathComponent("lm")))
    let song = try stages!.run(caption: "indie folk, intimate female vocal, fingerpicked acoustic guitar",
                               lyrics: "[verse]\n…", seed: 1004, duration: 120, maxDuration: 120)
    stages = nil; MLX.GPU.clearCache()                                        // release the LM before the audio stage
    
    // 2. The DiT turns tokens into latents window by window; the decoder makes PCM.
    let dit = try FlashDiT(directory: weights.appendingPathComponent("dit"), identifier: LanguageIdentifier.bundled())
    let decoder = try FlashDecoder(directory: weights.appendingPathComponent("decoder"), dtype: .float16)
    let timeline = StreamTimeline(redo: 16)
    var pcm: [Float] = []                                                     // interleaved stereo, 48 kHz
    while let w = timeline.nextWindow(available: song.musicTokens.count, closed: true) {
        let latent = dit.generate(ids: Array(song.musicTokens[w.start ..< w.end]), condition: song.condition,
                                  reference: timeline.reference(w), seed: 1004, redo: w.redo, steps: 15)
        let start = timeline.committed - w.start * StreamTimeline.samplesPerFrame
        pcm += try timeline.accept(w, latent: latent, pcm: decoder.decode(latent, startSample: start),
                                   pcmStart: start, codecTail: 0).piece
    }
    pcm += timeline.finish().piece
    
    // 3. Upstream's output step: −16 LUFS gain, soft clip, 24-bit WAV.
    try AudioOutput.writeWAV(pcm, to: URL(fileURLWithPath: "song.wav"))
}
