// flash-gates — the port's checks against upstream's own runtime (WIP/ace-music-flash-port/MEASUREMENTS.md).
//
//   flash-gates v1 --weights <ACE-Music-V1-Flash dir> --oracle <port>/oracle [--out <receipt.json>] [--skip-sha]
//
// V1 rules (pre-registered 2026-12-12): 1 completeness (size + LFS sha256 vs oracle/remote_tree.json), 3 the key contract
// (S0), 4 loaded tensors bit-equal to upstream's runtime tensors (oracle/v1/*.safetensors), 5 the files the plugin carries.
// Rule 2 (inventory) is oracle/inventory.json, written before the gate.

import ACEMusicFlashCore
import CryptoKit
import Foundation
import MLX
import MLXNN
//   flash-gates text --oracle <port>/oracle/v2 --weights <dir> [--out <receipt.json>]  (V2 lanes T, C, L)
//   flash-gates s  --oracle <port>/oracle/v2 [--out <receipt.json>]          (V2 lane S, the sampler)

import Foundation

let command = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : ""
do {
    switch command {
    case "v1": try runV1()
    case "s": try runS()
    case "text": try runText()
    case "lm": try runLM()
    case "dit": try runDiT()
    case "audio": try runAudio()
    case "rollout": try runRollout()
    case "render": try runRender()
    case "probe-w": try runProbeW()
    default:
        print("usage: flash-gates v1|s ..."); exit(2)
    }
} catch {
    print("error: \(error)"); exit(1)
}
