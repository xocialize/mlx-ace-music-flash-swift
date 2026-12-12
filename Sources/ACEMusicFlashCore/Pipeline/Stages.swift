// Stages.swift — the language model's three stages (plan, ABC score, music tokens) as upstream drives them:
// acemusic/lm/stages.py LMStages.run_stages, with backend/mlx/lm.py sample() and the target-only round of
// backend/mlx/batch_round.batch_speculate (draft_tokens = 0) for one request (ref/acemusic @ bcd16f8, Apache-2.0).
//
// The sampling loop, per sample() call:
//   seed the global random state once; prefill prefix + ids; the first token from the last prefill row at full width
//   (penalised by the call's earlier ids when the stage has a window rule); then one token per forward, from the stage's
//   scored rows (music: the allow list's index space) with the window penalty over the last `window` tokens.
//   A row ends on a stop id (eos, <|im_end|>), at its limit, or, for the text stages, once the decoded text holds the
//   stage's end marker (</think>, </abc>).
// No drafter (V2b): with a drafter upstream consumes the random stream differently.

import Foundation
import MLX

public struct StageCall: Sendable {
    public let stage: String
    public let prefix: [Int]
    public let idsBefore: [Int]
    public let seed: Int
    public let limit: Int
    public var generated: [Int]
    public var reason: String
    public var stop: String?
    public var seconds: Double
}

public struct StageResult: Sendable {
    public var plan: String
    public var metadata: [String: PlanValue]
    public var condition: DiTCondition
    public var musicTokens: [Int]
    public var calls: [StageCall]
}

public enum StageError: Error, CustomStringConvertible {
    case planNotClosed, noMusicTokens, scoreUnplayable, planFailed(String)
    public var description: String {
        switch self {
        case .planNotClosed: return "The language model did not close the plan"
        case .noMusicTokens: return "The language model emitted no music tokens"
        case .scoreUnplayable: return "The score has no playable bar"
        case .planFailed(let s): return "plan failed after 5 attempts: \(s)"
        }
    }
}

public final class FlashStages {
    public let lm: FlashLanguageModel
    public let tokenizer: BPETokenizer
    public let musicRange: ClosedRange<Int>
    public let stopIDs: Set<Int>
    public let textLimit: Int
    public let thinkID: Int
    public let context = 24_576
    public var sampling: [String: SamplingSettings] = ["plan": .plan, "abc": .abc, "music": .music]
    /// Called after every committed token: (stage, tokens generated so far in this call).
    public var progress: ((String, Int) -> Void)?

    static let markers = ["plan": "</think>", "abc": "</abc>"]

    public init(lm: FlashLanguageModel, tokenizer: BPETokenizer) throws {
        self.lm = lm
        self.tokenizer = tokenizer
        func id(_ token: String) throws -> Int {
            let ids = tokenizer.encode(token, addSpecialTokens: false)
            guard ids.count == 1 else { throw FlashLoadError.invalid("\(token) is not one token") }
            return ids[0]
        }
        let first = try id("<|00000|>"), last = try id("<|32767|>")
        guard last - first + 1 == Contract.musicTokenVocab else { throw FlashLoadError.invalid("music range") }
        musicRange = first ... last
        // contract.stop_token_ids: eos and <|im_end|> (the tokenizer's eos is <|endoftext|>), which are also the ids
        // mlx-dspark's eos_token_ids collects for Qwen.
        stopIDs = [try id("<|endoftext|>"), try id("<|im_end|>")]
        textLimit = try id("<|endoftext|>")
        thinkID = try id("</think>")
    }

    func encode(_ text: String) -> [Int] { tokenizer.encode(text, addSpecialTokens: false) }
    func decode(_ ids: [Int]) -> String { tokenizer.decode(ids, skipSpecialTokens: false) }

    var musicAllow: [Int] { (Array(musicRange) + stopIDs.sorted()).sorted() }

    func restriction(_ stage: String) -> HeadRestriction {
        FlashLanguageModel.stageRestriction(stage, musicRange: musicRange, textLimit: textLimit, stopIDs: stopIDs.sorted())
    }

    /// `AceMusicFlashLoopLM.sample` for one request without a drafter. `ids` holds the call's earlier tokens (the
    /// state's ids) and is extended with what is generated. Returns (reason, stop).
    public func sample(stage: String, prefix: [Int], ids: inout [Int], seed: Int, limit: Int) -> (String, String?) {
        let marker = Self.markers[stage]
        if let lastID = ids.last {
            if stage == "music" && stopIDs.contains(lastID) { return ("stop", String(lastID)) }
            if let marker, decode(ids).contains(marker) { return ("stop", stage == "plan" ? String(thinkID) : marker) }
        }
        let context = prefix + ids
        let remaining = min(limit - ids.count, self.context - context.count)
        if remaining <= 0 { return ("length", nil) }
        let settings = sampling[stage]!
        let rule = settings.rule
        let head = restriction(stage)
        let allow = stage == "music" ? musicAllow : []
        var indexOf: [Int: Int] = [:]
        for (i, t) in allow.enumerated() { indexOf[t] = i }

        MLXRandom.seed(UInt64(seed))
        let caches = lm.makeCaches()
        // Prefill; the first token from the last row at full width.
        let h = lm.hidden(MLXArray(context.map { Int32($0) }).reshaped([1, -1]), caches: caches)
        let firstLogits = lm.head(h[0..., (h.dim(1) - 1)...], restriction: head).logits.reshaped([1, -1])
        let prior = rule.map { Array(ids.suffix($0.window)) }
        let firstToken = Sampler.draw(Sampler.distribution(firstLogits, window: prior, settings: settings)).item(Int.self)

        var outIDs = [firstToken]
        var history = rule.map { Array((ids + [firstToken]).suffix($0.window)) } ?? []
        var stopped = false
        // StageStream.update: the stage's ids grow by the committed tokens; a text stage stops at its marker.
        func commit(_ token: Int) {
            ids.append(token)
            if let marker, decode(ids).contains(marker) { stopped = true }
        }
        func finished() -> Bool { stopIDs.contains(outIDs.last!) || outIDs.count >= remaining || stopped }
        commit(firstToken)
        progress?(stage, outIDs.count)
        while !finished() {
            let step = lm.hidden(MLXArray([Int32(outIDs.last!)]).reshaped([1, 1]), caches: caches)
            let out = lm.head(step, restriction: head)
            let scores = (stage == "music" ? out.scored! : out.logits).reshaped([1, -1])
            let window = rule.map { _ in stage == "music" ? history.map { indexOf[$0]! } : history }
            let index = Sampler.draw(Sampler.distribution(scores, window: window, settings: settings)).item(Int.self)
            let token = stage == "music" ? allow[index] : index
            outIDs.append(token)
            if let rule { history = Array((history + [token]).suffix(rule.window)) }
            commit(token)
            progress?(stage, outIDs.count)
        }
        if marker != nil && stopped { return ("stop", stage == "plan" ? String(thinkID) : marker) }
        return (stopIDs.contains(outIDs.last!) || stopped ? "stop" : "length", nil)
    }

    /// `LMStages.run_stages` for a streamed song with no score given and no fixed bpm, key or metre: plan (retried up
    /// to 5 times), the ABC score when `useABC`, then the music tokens.
    public func run(caption: String, lyrics: String, seed: Int, duration: Double?, maxDuration: Double? = nil,
                    useABC: Bool = true) throws -> StageResult {
        let chatText = try Contract.stageChat(caption: caption, lyrics: lyrics, useABC: useABC)
        let maximum = maxDuration ?? Contract.maxDurationSeconds
        let musicLimit = try Contract.codeGenerationBudget(duration ?? maximum)
        var given: [String: String] = [:]
        if let duration { given["duration"] = Contract.g15(min(duration, maximum)) }

        var calls: [StageCall] = []
        func call(_ stage: String, _ prefix: [Int], _ ids: inout [Int], seed: Int, limit: Int) -> (String, String?) {
            let before = ids, t0 = Date()
            let (reason, stop) = sample(stage: stage, prefix: prefix, ids: &ids, seed: seed, limit: limit)
            calls.append(StageCall(stage: stage, prefix: prefix, idsBefore: before, seed: seed, limit: limit,
                                   generated: Array(ids[before.count...]), reason: reason, stop: stop,
                                   seconds: Date().timeIntervalSince(t0)))
            MLX.GPU.clearCache()
            return (reason, stop)
        }

        // ---- plan
        let planPrefix = encode(chatText)
        var ids: [Int] = []
        var attempt = 0
        var plan = "", meta: [String: PlanValue] = [:], resolved = 0.0
        planLoop: while true {
            let (_, stop) = call("plan", planPrefix, &ids, seed: Contract.cotRetrySeed(seed, attempt), limit: 1024)
            if stop == String(thinkID) && ids.last != thinkID { ids.append(thinkID) }
            do {
                let (text, complete) = Contract.extractCot(decode(ids))
                if !complete { throw StageError.planNotClosed }
                if let forced = Contract.givenPlanPrefix(text, given: given) {
                    ids = encode(forced)
                    continue planLoop
                }
                meta = try Contract.parseCotMetadata(text)
                if given["duration"] != nil {
                    resolved = try Contract.inferredDurationSeconds(meta, unitsPerSecond: 1)
                } else {
                    resolved = try Contract.automaticCodeGenerationBudget(meta, unitsPerSecond: 1).1
                }
                plan = text
                break planLoop
            } catch {
                attempt += 1
                if attempt >= 5 { throw StageError.planFailed("\(error)") }
                ids = []
            }
        }
        resolved = min(resolved, maximum)
        if resolved != (try Contract.inferredDurationSeconds(meta, unitsPerSecond: 1)) {
            plan = try Contract.replaceCotDuration(plan, duration: resolved, unitsPerSecond: 1)
            meta = try Contract.parseCotMetadata(plan)
        }
        let caption2 = Contract.usableCaption(meta["caption"] ?? .null)
        let condition = DiTCondition(
            caption: caption2 ?? caption, lyrics: lyrics, durationSeconds: resolved,
            bpm: meta["bpm"] ?? .null, timesignature: meta["timesignature"] ?? .null, keyscale: meta["keyscale"] ?? .null,
            vocalLanguage: meta["language"] ?? .null, captionSource: caption2 != nil ? "cot" : "user_input")

        // ---- score
        var musicPrefix = encode(Self.musicPrefixText(chat: chatText, plan: plan, score: nil))
        if useABC {
            var abcIDs: [Int] = []
            let (_, stop) = call("abc", encode(Self.abcPrefixText(chat: chatText, plan: plan)), &abcIDs, seed: seed, limit: 8192)
            if let score = closedScore(abcIDs, stop: stop) {
                musicPrefix = encode(Self.musicPrefixText(chat: chatText, plan: plan, score: score))
            } else {
                let without = try Contract.stageChat(caption: caption, lyrics: lyrics, useABC: false)
                musicPrefix = encode(Self.musicPrefixText(chat: without, plan: plan, score: nil))
            }
        }

        // ---- music
        var musicIDs: [Int] = []
        _ = call("music", musicPrefix, &musicIDs, seed: seed + 1, limit: musicLimit)
        let tokens = Contract.rawMusicTokens(musicIDs, offset: musicRange.lowerBound, max: musicRange.upperBound)
        if tokens.isEmpty { throw StageError.noMusicTokens }
        return StageResult(plan: plan, metadata: meta, condition: condition, musicTokens: tokens, calls: calls)
    }

    // MARK: stage hand-offs (run_stages), public so the rollout lane checks them against the reference prefixes

    public static func abcPrefixText(chat: String, plan: String) -> String { chat + plan + "\n<abc>\n" }

    /// The music stage's prompt: after the closed score, or straight after the plan when there is none.
    public static func musicPrefixText(chat: String, plan: String, score: String?) -> String {
        score.map { chat + plan + "\n<abc>\n" + $0 + "\n\n" } ?? chat + plan + "\n\n"
    }

    /// The score as the music stage reads it, ending in </abc>: cut at the marker, or its completed bars when it was not
    /// closed; nil when it has no playable bar.
    public func closedScore(_ abcIDs: [Int], stop: String?) -> String? {
        var score = decode(abcIDs)
        if stop == "</abc>", let r = score.range(of: "</abc>"), !score.hasSuffix("</abc>") {
            score = String(score[..<r.upperBound])
        }
        if stop != "</abc>" || !score.hasSuffix("</abc>") {
            let complete = Contract.completedABCPrefix(score)
            return complete.isEmpty ? nil : complete + "\n</abc>"
        }
        return score
    }

    /// The plan text `run` hands on, from a plan call's ids and stop.
    public func planText(_ planIDs: [Int], stop: String?) -> String? {
        var ids = planIDs
        if stop == String(thinkID) && ids.last != thinkID { ids.append(thinkID) }
        let (text, complete) = Contract.extractCot(decode(ids))
        return complete ? text : nil
    }
}

// MARK: - diagnostic replay (V2's rollout R, reported)

public struct ReplayStep: Sendable {
    public let step: Int
    public let reference: Int
    public let chosen: Int
    /// The draw's uniform and Swift's cumulative interval for the chosen token (MLX's `categorical` draws one uniform per
    /// row and takes the token whose cumulative-probability interval holds it).
    public let u: Double
    public let interval: (Double, Double)
    /// Distance from u to the nearer edge of that interval: a flip at a tiny distance is a near-tie.
    public var edgeDistance: Double { min(u - interval.0, interval.1 - u) }
    public let pChosen: Double
    public let pReference: Double
    /// Before top-k / top-p truncation (softmax of the penalised, tempered logits).
    public let rawChosen: Double
    public let rawReference: Double
    public let cdfMatchesDraw: Bool
}

extension FlashStages {
    /// Teacher-forced replay of a reference call: the same seeded stream, tokens fed from `reference`, and at each step
    /// the uniform behind Swift's own draw, read with the key `categorical` takes. Returns the steps up to and including
    /// the first disagreement (or `maxSteps`). Diagnostic only: it shows whether a free run's divergence is a near-tie.
    public func replay(stage: String, prefix: [Int], idsBefore: [Int], seed: Int, reference: [Int], maxSteps: Int) -> [ReplayStep] {
        let settings = sampling[stage]!
        let rule = settings.rule
        let head = restriction(stage)
        let allow = stage == "music" ? musicAllow : []
        var indexOf: [Int: Int] = [:]
        for (i, t) in allow.enumerated() { indexOf[t] = i }
        MLXRandom.seed(UInt64(seed))
        let caches = lm.makeCaches()
        let context = prefix + idsBefore
        var h = lm.hidden(MLXArray(context.map { Int32($0) }).reshaped([1, -1]), caches: caches)
        h = h[0..., (h.dim(1) - 1)...]
        var history = rule.map { Array(idsBefore.suffix($0.window)) } ?? []
        var out: [ReplayStep] = []
        for step in 0 ..< min(maxSteps, reference.count) {
            let o = lm.head(h, restriction: head)
            let full = step == 0 || stage != "music"
            let scores = (full ? o.logits : o.scored!).reshaped([1, -1])
            let window: [Int]? = rule.map { _ in (stage == "music" && !full) ? history.map { indexOf[$0]! } : history }
            let p = Sampler.distribution(scores, window: window, settings: settings)
            var penalised = scores
            if let rule, let window { penalised = Sampler.penalize(scores, history: window, penalty: rule.penalty, window: rule.window) }
            let raw = softmax(penalised.asType(.float32) * Float(1.0 / settings.temperature), axis: -1)
            let lp = log(p + Float(1e-20))
            let key = MLXRandom.globalState.next()
            let drawn = MLXRandom.categorical(lp, key: key).item(Int.self)
            let u = Double(MLXRandom.uniform(0 ..< 1, [1], key: key).item(Float.self))
            let probs = softmax(lp, axis: -1).asArray(Float.self).map(Double.init)
            var cdf = 0.0, lo = 0.0, hi = 0.0, cdfIndex = probs.count - 1
            for (i, q) in probs.enumerated() {
                if u < cdf + q { cdfIndex = i; lo = cdf; hi = cdf + q; break }
                cdf += q
            }
            let refToken = reference[step]
            let refIndex = full ? refToken : (indexOf[refToken] ?? -1)
            let chosen = full ? drawn : allow[drawn]
            out.append(ReplayStep(step: step, reference: refToken, chosen: chosen, u: u, interval: (lo, hi),
                                  pChosen: probs[drawn], pReference: refIndex >= 0 ? probs[refIndex] : 0,
                                  rawChosen: Double(raw[0, drawn].item(Float.self)),
                                  rawReference: refIndex >= 0 ? Double(raw[0, refIndex].item(Float.self)) : 0,
                                  cdfMatchesDraw: cdfIndex == drawn))
            if chosen != refToken { break }
            if let rule { history = Array((history + [refToken]).suffix(rule.window)) }
            h = lm.hidden(MLXArray([Int32(refToken)]).reshaped([1, 1]), caches: caches)
        }
        return out
    }
}
