// Timeline.swift — absolute music-token, latent and PCM coordinates of a streamed song: upstream's acemusic/timeline.py
// (ref/acemusic @ bcd16f8, Apache-2.0), the streaming path (no retakes). V2 lane D gates it end to end.
//
// PCM is kept on the CPU as interleaved stereo float32, and the seam crossfade is numpy's float32 arithmetic:
// weight = float32(linspace(0, 1, fade)) computed in float64, then (1 - w)·pending + w·continuation.

import Foundation
import MLX

public struct TimelineWindow: Equatable, Sendable {
    public let start: Int
    public let end: Int
    public let overlap: Int
    public let redo: Int
    public let final: Bool
    public var locked: Int { overlap - redo }
    /// Absolute sample boundary safe to publish before the next window arrives.
    public var stablePCMEnd: Int {
        let stableFrames = final ? end : max(0, end - StreamTimeline.context)
        return stableFrames * StreamTimeline.samplesPerFrame
    }
}

public enum TimelineError: Error, Equatable {
    case staleWindow, invalidRange, nonFinite, lockedPrefixChanged, notCovering
}

public final class StreamTimeline {
    public static let frameRate = 25
    public static let sampleRate = 48_000
    public static let samplesPerFrame = sampleRate / frameRate
    public static let codecTail = 480
    public static let context = 256
    public static let hop = 512
    public static let windowFrames = context + hop

    public let redo: Int
    public private(set) var latent: MLXArray = MLXArray.zeros([0, 128], dtype: .float32)
    public private(set) var committed = 0
    /// Interleaved stereo float32.
    public private(set) var pending: [Float] = []

    public init(redo: Int = 16) {
        precondition([12, 16, 32].contains(redo), "redo must be 12, 16 or 32 frames")
        self.redo = redo
    }

    public var pendingFrames: Int { pending.count / 2 }

    /// `next_window`: wait for the exact window unless the source reached its end.
    public func nextWindow(available: Int, closed: Bool) -> TimelineWindow? {
        let previous = latent.dim(0)
        if available <= previous { return nil }
        let overlap = min(previous, Self.context)
        let target = previous > 0 ? previous + Self.hop : Self.context
        if !closed && available < target { return nil }
        let end = min(available, target)
        return TimelineWindow(start: previous - overlap, end: end, overlap: overlap, redo: min(overlap, redo),
                              final: closed && end == available)
    }

    public func reference(_ w: TimelineWindow) -> MLXArray { latent[w.start ..< (w.start + w.overlap)] }

    /// numpy `linspace(0, 1, n, dtype=float32)`.
    static func linspace01(_ n: Int) -> [Float] {
        guard n > 1 else { return n == 1 ? [0] : [] }
        let step = 1.0 / Double(n - 1)
        var out = (0 ..< n).map { Float(Double($0) * step) }
        out[n - 1] = 1
        return out
    }

    /// `accept`: blend the editable PCM at absolute positions and publish the stable prefix. `pcm` is [n, 2] float32.
    public func accept(_ w: TimelineWindow, latent newLatent: MLXArray, pcm: MLXArray, pcmStart: Int = 0,
                       codecTail: Int = StreamTimeline.codecTail) throws -> (begin: Int, piece: [Float]) {
        guard latent.dim(0) == w.start + w.overlap else { throw TimelineError.staleWindow }
        let length = w.end - w.start
        let expected = length * Self.samplesPerFrame - codecTail
        guard codecTail == 0 || codecTail == Self.codecTail, pcmStart >= 0, pcmStart <= expected,
              newLatent.shape == [length, 128], pcm.shape == [expected - pcmStart, 2] else { throw TimelineError.invalidRange }
        guard all(isFinite(newLatent)).item(Bool.self), all(isFinite(pcm)).item(Bool.self) else { throw TimelineError.nonFinite }
        if w.locked > 0 {
            guard arrayEqual(newLatent[..<w.locked], reference(w)[..<w.locked]).item(Bool.self) else {
                throw TimelineError.lockedPrefixChanged
            }
        }
        let frames = pcm.dim(0)
        let offset = committed - w.start * Self.samplesPerFrame - pcmStart
        guard offset >= 0 && offset <= frames else { throw TimelineError.notCovering }
        let samples = pcm.asType(.float32).asArray(Float.self)
        var continuation = Array(samples[(offset * 2)...])
        let fade = min(pendingFrames, continuation.count / 2)
        if fade > 0 {
            let weight = Self.linspace01(fade)
            for i in 0 ..< fade {
                for ch in 0 ..< 2 {
                    let j = i * 2 + ch
                    let a = (1 - weight[i]) * pending[j]
                    let b = weight[i] * continuation[j]
                    continuation[j] = a + b
                }
            }
        }
        let count = min(continuation.count / 2, max(0, w.stablePCMEnd - committed))
        let begin = committed
        committed += count
        pending = Array(continuation[(count * 2)...])
        latent = concatenated([latent[..<w.start], newLatent.asType(.float32)], axis: 0)
        eval(latent)
        return (begin, Array(continuation[..<(count * 2)]))
    }

    /// `finish`: release the saved tail when the end lands exactly on a rendered window.
    public func finish() -> (begin: Int, piece: [Float]) {
        let begin = committed, piece = pending
        committed += piece.count / 2
        pending = []
        return (begin, piece)
    }
}
