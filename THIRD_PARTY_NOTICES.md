# Third-party notices

| component | origin | licence | how it is used |
|---|---|---|---|
| ACE Music v1 Flash weights (language model, loop weights, DiT, audio decoder, drafter) | [`ACE-Music/ACE-Music-V1-Flash`](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) @ `24af681c6be5` | **ACE Music v1 Flash Community License Agreement** (TimeDomain, Inc.), copy in `LICENSES/` | read from your download at run time; **not in this repository and never converted or redistributed by it** |
| Qwen3.5-2B-Base | the base of the weights' language model (the licence's Exhibit B) | Apache-2.0 | reached only through the ACE Music weights above |
| Audio decoder architecture (εar-VAE2) | upstream `acemusic/backend/pytorch/audio_decoder_model.py` | Apache-2.0, Copyright 2026 Epsilon Acoustic Revolution Lab | `FlashDecoder*.swift` translate upstream's MLX version of it (`backend/mlx/audio_decoder.py`, `istft.py`) |
| ACE Music v1 Flash runtime (Python-MLX) | [`ACE-Music/ACE-Music-V1-Flash`](https://github.com/ACE-Music/ACE-Music-V1-Flash) @ `bcd16f8` | Apache-2.0 (`LICENSES/Apache-2.0.txt`) | the reference this package was translated from and checked against: the looped language model and its stages, the sampler, the DiT and its solver, the decoder, the streaming timeline and `write_wav`. New Swift code; no upstream file is included |
| py3langid | 0.3.0, `data/model.plzma` | BSD-3-Clause (`LICENSES/BSD-3-Clause-py3langid.txt`) | its naive-Bayes model, restricted to its training languages, is bundled as `Resources/langid` for the DiT's lyric-language input, as upstream does |
| Qwen3.5 tokenizer and architecture | carried in the ACE Music v1 Flash weights (`lm/`, `dit/`) | under the weights' licences above | `BPETokenizer.swift` reads the files; `Qwen35*.swift` reimplement the blocks |
| mlx-swift | [`xocialize/mlx-swift`](https://github.com/xocialize/mlx-swift) 0.33.2, a fork of `ml-explore/mlx-swift` | MIT | runtime |
