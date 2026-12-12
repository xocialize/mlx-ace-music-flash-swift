import Testing
@testable import ACEMusicFlashCore

@Test func phasesMatchUpstreamSmallCases() {
    // _phases(4, 2) in upstream: padding 1, count 2 → groups {(1,0): {0:[3,1]}, (0,1): {1:[2,0]}}
    let p = FlashDecoderWeights.phases(kernel: 4, stride: 2)
    #expect(p.count == 2)
    #expect(p[0].low == 1 && p[0].high == 0 && p[0].taps == [0: [3, 1]])
    #expect(p[1].low == 0 && p[1].high == 1 && p[1].taps == [1: [2, 0]])
    // stride 1, kernel 3: a plain convolution, flipped taps
    let q = FlashDecoderWeights.phases(kernel: 3, stride: 1)
    #expect(q.count == 1 && q[0].low == 1 && q[0].high == 1 && q[0].taps == [0: [2, 1, 0]])
}

@Test func bundledLanguageIdentifierLoads() throws {
    let lid = try LanguageIdentifier.bundled()
    #expect(lid.classify("Morning light on the kitchen floor, coffee steam and an open door").language == "en")
}
