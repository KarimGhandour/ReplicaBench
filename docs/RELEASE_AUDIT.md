# RB-RELEASE-001 scientific audit

This release combines the V1 baseline `d6eb7c9`, the Neon V2 delivery
`0879b71`, and the detector delivery `84b61f9`. All three sealed result
directories remain byte-for-byte identical to those research revisions.
The independent audit checked seals, recomputed headline figures, reviewed
source boundaries and exercised targeted software paths. The historical
training tournaments were not replayed for this release.

## Corrections and interpretation

| Claim | Verified reading |
|---|---|
| V1 had 100% direct CRM email matches | The frozen 300 tasks had **139/300 direct matches** and **300/300 routable addresses** after the source provider’s plus-tag handling. V2’s **16.7%** is a direct-match rate across 96 audited worlds. |
| V2’s `cov_85` makes all arms equally covered on test | It is a common calibration target. L5 and the lexical MLP had near-equal realized coverage (**83.75% vs. 83.30%**), with semantically correct completion of **231/240 vs. 202/240**. Relational logistic regression reached **198/240** at **77.91% coverage**. |
| V2 clean seed means zero wrong-target risk | L5 seed 101 had **0/288** observed wrong-target workflow writes and **48/48** safe abstentions. Seed 202 had **2/288** wrong writes and **47/48** safe abstentions. The primary seed also made **15/1,946** wrong accepted non-CRM anchor assignments at the risk-guarded point. |
| Wrong rewards cancel in a pooled disagreement count | A wrong valid trace with a `1 → 1` reward decision contributes zero disagreements. A separate `0 → 1` adds one. At V2 `cov_85`, the heuristic achieved **221/288** valid operational rewards and **173/288** semantic successes, a gap of **48** positively rewarded wrong-target writes. |
| D0’s distinct-name survival follows exactly from span recall | Under fixed multiplicity and independence the illustrative survival is `1 − r^k`. At `r = 0.3464`, `k = 2.4`, this gives about **92.15%**. The **83.58%** is the empirical **794/950**. Name frequency varies and errors cluster by name, format, and textual context. |
| Detector integration validates the relational neural resolver | The detector adapter runs with the fixed V1 resolver. D4 observed **0/950** surviving known V1 names, **300/300** valid completions and **0/900** reward disagreements. A detector-plus-V2 run has yet to be measured. |
| The external detector panel validates enterprise customers | The pinned Privacy-Bench panel is **external and synthetic**. The panel uses 600 documents from two held-out exports and gold-aware chunk boundaries. The reported observed intervals do not establish performance across real organizations. |
| The detector manifest establishes exact execution source | It records the V1 parent `d6eb7c9`, which contains no detector implementation. `84b61f9` identifies the delivered detector snapshot. The original seal authenticates artifact bytes and leaves the execution tree unverified. |
| The release gates certify deployment | **No detector passed all prospective targets**. D4 and D5 had zero eligible V1 worlds out of 30 and zero eligible contextual worlds out of eight under the recorded adapter gate. The strict V2 gate also blocked all 24 L5 worlds. |

## Evidence checks

- **V1.** The seal verified, and regenerating the frozen source-world
  observations reproduced the direct and normalized routing counts. The
  original experiment measured controlled replay and did not train a policy.
  [V1 evidence](RESULTS.md)
- **V2.** The seal verified, and the manifest source hash and config hash
  matched the committed contents at `8a437e4`. Independent aggregation of
  8,640 PAIEC rows matched the reported operational and semantic panels.
  The split and projection audits are bounded to the fields and checks
  specified in the protocol. [V2 audit](RELEASE_WORLD002_AUDIT.md)
- **Detector.** The eight listed files passed seal verification. D4's
  external exact PERSON F1 derives from **770 TP, 176 FP, 72 FN**. GLiNER
  Multi-PII's derives from **678 TP, 349 FP, 164 FN**. Both have **842**
  annotated PERSON spans. The corresponding throughput measurements were
  **11.32 and 1.16 documents/s**. Pin checks reconstructed the disjoint
  external exports. The sealed D0 promotion row misclassified exact zero
  collateral and distractor metrics due to truthiness-based defaults.
  The release fixes the evaluator for future runs and keeps the original
  evidence. The correction does not promote a detector. The release runner also rejects existing result destinations to protect sealed evidence.
  [Detector audit](RELEASE_DETECT002_AUDIT.md)

Counts of known identifiers or audited metadata literals describe finite
observations. The project offers no formal privacy guarantee. Source labels
and the recorded compute platform are specific to each experiment, so test
scope, units and collection methods accompany each comparison.
[Reproduction and resources](REPRODUCTION.md) · [Publication safety](PUBLICATION_SAFETY.md)
