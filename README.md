# mlx-ace-music-flash-swift

**Built with [ACE Music](https://acemusic.ai)** (acemusic.ai).

[ACE Music v1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) (TimeDomain, Inc.) in Swift-MLX for Apple
Silicon: a description and lyrics in, a complete song with vocals out, 48 kHz stereo. Translated op for op from upstream's
own Python-MLX runtime ([`ACE-Music/ACE-Music-V1-Flash`](https://github.com/ACE-Music/ACE-Music-V1-Flash) @ `bcd16f8`,
Apache-2.0) and checked against it.

This repository holds code only. It reads the official weights you download, at the revision it was checked against, and
never writes converted weights.

## Licences: read before use

- **The code here is MIT** (`LICENSE`).
- **The weights are not.** They are under the **ACE Music v1 Flash Community License Agreement** (TimeDomain, Inc.), copy
  in `LICENSES/`. Downloading or running them means you accept it. Among its terms:
  - **Attribution:** "ACE Music" linked to https://acemusic.ai, shown wherever your users create or play music. A tool
    with no GUI shows it in its help or version output (§3). `ACEMusicFlash.attribution`, `.attributionURL` and
    `.attributionLine` carry the text for hosts.
  - **Revenue threshold:** a separate licence above USD 500 k of annual revenue, counting affiliates (§4.2).
  - **Music services:** a separate written licence, at any revenue, to offer the model to others as a service built mainly
    for music generation (§4.3).
  - **Your users:** they must be bound to the licence terms, and outputs may not be used to train other models (§5).
  - **Acceptable Use Policy** (Exhibit A): for example, no imitating a real singer's voice without their consent.
- Upstream's cover mode uses SheetSage2 (CC BY-NC 4.0). This package does not implement it.

Full notices: `NOTICE` and `THIRD_PARTY_NOTICES.md`.

## Install

```swift
.package(url: "https://github.com/xocialize/mlx-ace-music-flash-swift", branch: "main")
// product: "ACEMusicFlashCore"
```

macOS 26, Apple Silicon. It depends on the [`xocialize/mlx-swift`](https://github.com/xocialize/mlx-swift) fork (0.33.2).

Weights (about 9.9 GiB for the pieces this package uses; `drafter/` and `lm-mlx-4bit/` are not used yet):

```bash
hf download ACE-Music/ACE-Music-V1-Flash --revision 24af681c6be59f85cca8213a898de2e0b854ea04 --local-dir ace-music-v1-flash
```

## Use

```swift
import ACEMusicFlashCore
import MLX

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
```

## How closely it follows upstream

Every check was written before any Swift output existed. All ran on an M5 Max against upstream's runtime (MLX 0.32.5),
at fp32 unless noted.

| part | result |
|---|---|
| Weights | every tensor upstream loads is loaded with the same dtype, shape and values (language model, 4-bit language model, DiT, decoder) |
| Tokenizers, prompt contract, language ID, sampler | exact |
| Language model | logits within 1.5e-6 (relative L2) |
| DiT | each solver step within 6e-7; whole windows 1.8e-4 to 8.3e-4, inside upstream's own sensitivity (5e-4 to 6.5e-4 when its steps are perturbed by that much) |
| Decoder and timeline | bit-equal to upstream from the same latents |
| End to end, latents to audio | 49.7 dB and 43.4 dB SNR on the two test songs |
| `write_wav` | the same gain to 16 digits; 24-bit samples within 10 LSB |

The same seed does not give upstream's song bit for bit. The token streams follow upstream until a near-tie: two of the
first divergences sit exactly on the top-p 0.9 cutoff, where bf16 rounding in the two runtimes lands on opposite sides.

**A real render** (120 s folk song, the shipped precisions, drafter off): the language model stops on its own end token;
the result is 119 s of finite 48 kHz stereo, made in about 85 to 96 s on an M5 Max. Memory peaked at 11.2 GiB with
MLX's cache capped at 2 GiB: 4.2 GiB with the language model loaded, 7.0 GiB with the DiT and decoder.

**Known gaps:**
- After the language model is released, about 3.7 GiB stays in the process outside MLX.
- The drafter (speculative decoding) and upstream's 4-bit language model are not wired in yet.
- The decoder runs the portable path. Upstream's M5 fp16 `tensor_conv` path is a speed path and is not ported.

`flash-gates` runs these checks. It needs oracle files captured from upstream's runtime, which are not in this repository.
`flash-gates --version` prints the attribution and licence notice.
