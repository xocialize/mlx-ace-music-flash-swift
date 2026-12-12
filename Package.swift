// swift-tools-version: 6.2
// mlx-ace-music-flash-swift — ACE Music v1 Flash (TimeDomain, Inc.) ported to Swift-MLX from its own Python-MLX reference
// (ACE-Music/ACE-Music-V1-Flash @ bcd16f8, Apache-2.0). Task AB-T-0757 (E34); V0 AB-R-1270; licence scope AB-D-0321.
//
// Licence. This package's code is MIT. It contains no weights and never writes converted ones: it reads the official files
// from ACE-Music/ACE-Music-V1-Flash at a pinned revision. Those weights are under the ACE Music v1 Flash Community License
// (TimeDomain, Inc.), the audio decoder's included; the decoder's architecture code is Apache-2.0 (Epsilon Acoustic
// Revolution Lab). Operator scope (AB-D-0321): a free
// Gaea plugin, never embedded in a product that is sold. Attribution the licence requires: "ACE Music", linked to
// https://acemusic.ai. The ported code follows upstream's Apache-2.0 code; THIRD_PARTY_NOTICES.md has the grant chain.
//
// Pipeline (ACEMusicFlashCore, 1:1 with upstream):
//   • Language model — Qwen3.5-2B (24 layers, GDN + gated attention 3:1) run as a loop: layers 0–7, the core 8–15 twice,
//                     16–23 (32 visits), with an "orthoinj" boundary in front of each core visit; a tied, restrictable head.
//                     Three stages: plan, ABC score, 25 Hz music tokens.
//   • DiT           — two Qwen3.5 text towers (1024 wide) for the description and lyrics, and a 2048-wide bidirectional
//                     backbone with six refiner layers; ab3 flow solver (15 steps, 16 NFE), APG guidance.
//   • Decoder       — conv stack to a 2048-bin STFT, inverse STFT (4096 / 480) → 48 kHz stereo.
//   • flash-gates   — the V1 and V2 checks against upstream's own runtime (WIP/ace-music-flash-port/MEASUREMENTS.md).
import PackageDescription

let package = Package(
    name: "mlx-ace-music-flash-swift",
    platforms: [.macOS(.v26)],
    products: [
        .library(name: "ACEMusicFlashCore", targets: ["ACEMusicFlashCore"]),
        .executable(name: "flash-gates", targets: ["flash-gates"]),
    ],
    dependencies: [
        // The fleet's mlx-swift fork, as mlx-engine-swift pins it (0.33.2 = upstream 0.33.0 + the M5 SDPA routes off
        // + the pad_gpu fix; AB-D-0264, AB-A-0332).
        .package(url: "https://github.com/xocialize/mlx-swift", from: "0.33.2"),
    ],
    targets: [
        .target(
            name: "ACEMusicFlashCore",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            path: "Sources/ACEMusicFlashCore",
            resources: [.copy("Resources/langid")],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .executableTarget(
            name: "flash-gates",
            dependencies: [
                "ACEMusicFlashCore",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ],
            path: "Sources/flash-gates",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .testTarget(
            name: "ACEMusicFlashCoreTests",
            dependencies: ["ACEMusicFlashCore"],
            path: "Tests/ACEMusicFlashCoreTests"
        ),
    ]
)
