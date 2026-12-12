// LanguageIdentifier.swift — py3langid's naive Bayes language identifier (BSD-3-Clause; Lui & Baldwin's langid.py),
// restricted to the 50 languages the DiT was trained with, as upstream's lm/conditions.dit_language uses it.
//
// The model is a derived resource (`langid.safetensors` + `langid.json`, written by the port's oracle/export step from
// py3langid 0.3.0's data/model.plzma, already restricted by LanguageIdentifier.set_languages in py3langid's own class
// order). It is not ACE Music weights. py3langid's BSD-3 licence travels with it (LICENSE-py3langid.txt).
//
// classify: UTF-8 bytes drive a byte-level automaton (tk_nextmove); every state's outputs (tk_output) are feature
// indices; the counts form the feature vector; the class scores are counts · nb_ptc + nb_pc; norm_probs gives the
// winning class its normalised probability.

import Foundation
import MLX

public final class LanguageIdentifier: @unchecked Sendable {
    public let classes: [String]
    let numFeatures: Int
    let ptc: [Float]  // [numFeatures, classes] row-major
    let pc: [Float]
    let nextMove: [Int32]
    let output: [Int32: [Int32]]

    /// The resource this package carries (py3langid 0.3.0's model restricted to its training languages, BSD-3-Clause).
    public static func bundled() throws -> LanguageIdentifier {
        guard let url = Bundle.module.url(forResource: "langid", withExtension: nil) else { throw FlashLoadError.missing("langid resource") }
        return try LanguageIdentifier(directory: url)
    }

    public init(directory: URL) throws {
        let arrays = try loadArrays(url: directory.appendingPathComponent("langid.safetensors"))
        guard let ptc = arrays["nb_ptc"], let pc = arrays["nb_pc"], let next = arrays["tk_nextmove"] else {
            throw FlashLoadError.missing("langid.safetensors: nb_ptc / nb_pc / tk_nextmove")
        }
        guard let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("langid.json")))
            as? [String: Any], let classes = meta["classes"] as? [String], let n = meta["nb_numfeats"] as? Int,
            let out = meta["tk_output"] as? [String: [Int]] else {
            throw FlashLoadError.invalid("langid.json")
        }
        self.classes = classes
        numFeatures = n
        self.ptc = ptc.asType(.float32).asArray(Float.self)
        self.pc = pc.asType(.float32).asArray(Float.self)
        nextMove = next.asType(.int32).asArray(Int32.self)
        var o: [Int32: [Int32]] = [:]
        for (k, v) in out { o[Int32(k)!] = v.map { Int32($0) } }
        output = o
        guard self.ptc.count == n * classes.count, self.pc.count == classes.count else {
            throw FlashLoadError.invalid("langid: shapes")
        }
    }

    /// The class scores (log probabilities up to a constant) of a text.
    public func scores(_ text: String) -> [Float] {
        var counts: [Int32: Int] = [:]
        var state: Int32 = 0
        for byte in text.utf8 {
            state = nextMove[Int(state) << 8 + Int(byte)]
            if let features = output[state] { for f in features { counts[f, default: 0] += 1 } }
        }
        let c = classes.count
        var acc = [Double](repeating: 0, count: c)
        for (feature, count) in counts {
            let v = Double(UInt16(truncatingIfNeeded: count))  // the feature vector is uint16
            let row = Int(feature) * c
            for j in 0 ..< c { acc[j] += v * Double(ptc[row + j]) }
        }
        return (0 ..< c).map { Float(acc[$0] + Double(pc[$0])) }
    }

    /// `classify(text)` with norm_probs: the language and its normalised probability.
    public func classify(_ text: String) -> (language: String, probability: Double, scores: [Float]) {
        let s = scores(text)
        // norm_probs: pd = 1 / sum_j exp(pd_j - pd_i); argmax of that equals argmax of the scores (first on ties).
        var best = 0
        for j in 1 ..< s.count where s[j] > s[best] { best = j }
        var denom = 0.0
        for j in 0 ..< s.count { denom += exp(Double(s[j]) - Double(s[best])) }
        return (classes[best], 1 / denom, s)
    }
}
