// What a host must carry for the ACE Music v1 Flash weights (ACE Music v1 Flash Community License, §3), and the weights
// this code was checked against.

public enum ACEMusicFlash {
    /// The text the licence requires, linked to `attributionURL`, wherever users create or play music (§3).
    public static let attribution = "ACE Music"
    public static let attributionURL = "https://acemusic.ai"
    /// For help and version output, and wherever links are not supported (§3.3, §3.4).
    public static let attributionLine = "ACE Music (acemusic.ai)"
    /// The NOTICE text §3 asks for when the weights are distributed.
    public static let licenseNotice = "ACE Music v1 Flash is licensed under the ACE Music v1 Flash Community License Agreement, "
        + "Copyright © 2026 TimeDomain, Inc. All Rights Reserved."
    /// The official weights, at the revision every check in this package ran against. This package never writes converted ones.
    public static let weightsRepository = "ACE-Music/ACE-Music-V1-Flash"
    public static let weightsRevision = "24af681c6be59f85cca8213a898de2e0b854ea04"
}
