// V1: weights and loading (MEASUREMENTS.md, "Gates: V1").

import ACEMusicFlashCore
import CryptoKit
import Foundation
import MLX
import MLXNN

/// Rule 4: dtype, shape and array_equal for every key, 0 missing, 0 extra.
func compare(_ component: String, swift: [String: MLXArray], oracleFile: URL) throws {
    let oracle = try loadArrays(url: oracleFile)
    let missing = Set(oracle.keys).subtracting(swift.keys).sorted()
    let extra = Set(swift.keys).subtracting(oracle.keys).sorted()
    var mismatches: [String] = []
    for key in oracle.keys.sorted() {
        guard let s = swift[key], let o = oracle[key] else { continue }
        if s.dtype != o.dtype { mismatches.append("\(key): dtype \(s.dtype) vs \(o.dtype)"); continue }
        if s.shape != o.shape { mismatches.append("\(key): shape \(s.shape) vs \(o.shape)"); continue }
        if !arrayEqual(s, o).item(Bool.self) {
            let d = abs(s.asType(.float32) - o.asType(.float32)).max().item(Float.self)
            mismatches.append("\(key): values differ (max |Δ| \(d))")
        }
    }
    let pass = missing.isEmpty && extra.isEmpty && mismatches.isEmpty
    var detail = "\(oracle.count) oracle tensors; missing \(missing.count), extra \(extra.count), mismatched \(mismatches.count)"
    if !missing.isEmpty { detail += "; missing e.g. \(missing.prefix(4))" }
    if !extra.isEmpty { detail += "; extra e.g. \(extra.prefix(4))" }
    if !mismatches.isEmpty { detail += "; e.g. \(mismatches.prefix(4))" }
    record("4 bit-equal", component, pass, detail)
}

func keyContract(_ component: String, module: [String], file: [String]) {
    let m = Set(module), f = Set(file)
    let missing = f.subtracting(m).sorted(), extra = m.subtracting(f).sorted()
    record("3 S0", component, missing.isEmpty && extra.isEmpty,
           "\(f.count) keys; file-not-module \(missing.count)\(missing.isEmpty ? "" : " \(missing.prefix(4))"), module-not-file \(extra.count)\(extra.isEmpty ? "" : " \(extra.prefix(4))")")
}

func runV1() throws {
    guard let weightsPath = arg("--weights"), let oraclePath = arg("--oracle") else {
        print("need --weights and --oracle"); exit(2)
    }
    let weights = URL(fileURLWithPath: weightsPath)
    let oracle = URL(fileURLWithPath: oraclePath)
    let v1 = oracle.appendingPathComponent("v1")
    let started = Date()

    // The files the Swift loaders read, and those the plugin must carry (rule 5).
    let readFiles = [
        "config.json",
        "lm/config.json", "lm/model.safetensors", "lm/loop/config.json", "lm/loop/weights.safetensors",
        "lm-mlx-4bit/config.json", "lm-mlx-4bit/model.safetensors", "lm-mlx-4bit/loop/config.json",
        "lm-mlx-4bit/loop/weights.safetensors",
        "dit/config.json", "dit/weights.safetensors",
        "decoder/config.json", "decoder/weights.safetensors",
    ]
    let carriedFiles = [
        "LICENSE", "LICENSE-APACHE-2.0.txt",
        "lm/tokenizer.json", "lm/tokenizer_config.json", "lm/chat_template.jinja",
        "lm-mlx-4bit/tokenizer.json", "lm-mlx-4bit/tokenizer_config.json",
        "dit/tokenizer/tokenizer.json", "dit/tokenizer/tokenizer_config.json", "dit/tokenizer/vocab.json",
        "dit/tokenizer/merges.txt",
    ]

    // Rule 1 — completeness.
    struct RemoteTree: Decodable {
        let revision: String
        let files: [File]
        struct File: Decodable { let path: String; let size: Int?; let lfs_sha256: String? }
    }
    let tree = try JSONDecoder().decode(RemoteTree.self, from: Data(contentsOf: oracle.appendingPathComponent("remote_tree.json")))
    let remote = Dictionary(uniqueKeysWithValues: tree.files.map { ($0.path, $0) })
    var bad: [String] = []
    var hashed = 0
    for path in readFiles + carriedFiles {
        let url = weights.appendingPathComponent(path)
        guard let r = remote[path] else { bad.append("\(path): not in the remote tree"); continue }
        guard let size = (try? FileManager.default.attributesOfItem(atPath: url.path))?[.size] as? Int else {
            bad.append("\(path): absent locally"); continue
        }
        if size != r.size { bad.append("\(path): size \(size) vs \(r.size ?? -1)") }
        if let lfs = r.lfs_sha256, CommandLine.arguments.contains("--skip-sha") == false {
            let h = try sha256(url)
            hashed += 1
            if h != lfs { bad.append("\(path): sha256 \(h.prefix(12)) vs \(lfs.prefix(12))") }
        }
    }
    record("1 completeness", "files", bad.isEmpty,
           "\(readFiles.count + carriedFiles.count) files at \(tree.revision.prefix(12)); \(hashed) LFS sha256 checked; problems \(bad)")
    record("5 carried", "files", carriedFiles.allSatisfy { FileManager.default.fileExists(atPath: weights.appendingPathComponent($0).path) },
           "LICENSE, LICENSE-APACHE-2.0.txt, LM and DiT tokenizers, configs")

    // Language models.
    for (component, sub) in [("lm", "lm"), ("lm4", "lm-mlx-4bit")] {
        let lm = try FlashLanguageModel(directory: weights.appendingPathComponent(sub))
        keyContract(component, module: lm.modulePaths, file: lm.checkpointKeys)
        try compare(component, swift: lm.loadedTensors, oracleFile: v1.appendingPathComponent("\(component).safetensors"))
        record("4 loop", component, lm.loop.orthoEps == 1e-6 && lm.loop.depth == 2,
               "ortho_eps \(String(describing: lm.loop.orthoEps)), depth \(lm.loop.depth), layout \(lm.loop.layout), initial_state from key 42")
        MLX.GPU.clearCache()
    }

    // DiT.
    do {
        let dit = try FlashDiTWeights(directory: weights.appendingPathComponent("dit"))
        let all = Set(dit.fileKeys)
        let accounted = dit.consumedByTowers + dit.consumedOutsideStrictLoad
        let dup = Dictionary(grouping: accounted, by: { $0 }).filter { $0.value.count > 1 }.keys.sorted()
        let missing = all.subtracting(accounted).sorted(), extra = Set(accounted).subtracting(all).sorted()
        // The towers' module paths against the tower keys they consumed.
        var modulePaths: [String] = []
        for (prefix, tower) in [("prompt_encoder.transformer.", dit.prompt), ("lyrics_encoder.transformer.", dit.lyric),
                                ("model.transformer.", dit.backbone)] {
            modulePaths += tower.parameters().flattened().map { prefix + $0.0 }
        }
        keyContract("dit towers", module: modulePaths, file: dit.consumedByTowers)
        record("3 S0", "dit accounting", missing.isEmpty && extra.isEmpty && dup.isEmpty,
               "\(all.count) file keys = \(dit.consumedByTowers.count) strict tower loads + \(dit.consumedOutsideStrictLoad.count) outside; unaccounted \(missing), double \(dup)")
        print("      outside the strict loads: \(dit.consumedOutsideStrictLoad.filter { !$0.contains(".refiner_") })")
        try compare("dit", swift: dit.loadedTensors, oracleFile: v1.appendingPathComponent("dit.safetensors"))
        MLX.GPU.clearCache()
    }

    // Decoder.
    do {
        let dec = try FlashDecoderWeights(directory: weights.appendingPathComponent("decoder"))
        try compare("decoder", swift: dec.loadedTensors, oracleFile: v1.appendingPathComponent("decoder.safetensors"))
        // The phase bookkeeping (padding and taps) against the oracle's record.
        struct DecJSON: Decodable { let phases: [String: [Phase]]; struct Phase: Decodable { let low: [Int]; let high: [Int] } }
        let dj = try JSONDecoder().decode(DecJSON.self, from: Data(contentsOf: v1.appendingPathComponent("decoder.json")))
        var phaseBad: [String] = []
        for (name, list) in dec.upsample {
            guard let o = dj.phases[name], o.count == list.count else { phaseBad.append("\(name): count"); continue }
            for (j, c) in list.enumerated() where [c.low.0, c.low.1] != o[j].low || [c.high.0, c.high.1] != o[j].high {
                phaseBad.append("\(name).\(j)")
            }
        }
        record("4 phases", "decoder", phaseBad.isEmpty, "\(dec.upsample.values.map(\.count).reduce(0, +)) phase convolutions; padding mismatches \(phaseBad)")
    }

    let pass = checks.allSatisfy(\.pass)
    print("\nV1 \(pass ? "PASSES" : "FAILS"): \(checks.filter(\.pass).count)/\(checks.count) checks in \(String(format: "%.0f", Date().timeIntervalSince(started))) s")
    if let out = arg("--out") {
        struct Receipt: Encodable { let pass: Bool; let checks: [Check]; let date: String; let revision: String }
        let enc = JSONEncoder(); enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(Receipt(pass: pass, checks: checks, date: ISO8601DateFormatter().string(from: Date()), revision: tree.revision))
            .write(to: URL(fileURLWithPath: out))
    }
    exit(pass ? 0 : 1)

}
