# RB-WORLD-002 Measured Results: Adversarial Relational Intelligence

**Commission:** RB-WORLD-002 (Neon Failover Commission)  
**Immutable V1 Baseline:** `d6eb7c9351fa126fc988b6fc223e858694b5e68d` (`research/rb-world-001`, preserved unchanged)  
**Sealed Run ID:** `9fce5d25ec0e476c9821d1f327811073` (`source_dirty: false`, pre-test commit `8a437e4`)  
**Artifacts:** [Public Preview](../results/public/research_preview.html) · [Prospective Protocol](PROTOCOL_V2.md) · [Public Derivatives Manifest](../results/public/PUBLIC_DERIVATIVES_MANIFEST.json) · [Frozen Config](../configs/rb-world-002.json)   · [Release audit and corrections](RELEASE_WORLD002_AUDIT.md)

---

## Executive Answer to the Primary Research Question

> **Does learned entity resolution improve semantic workflow integrity at comparable coverage and wrong-entity risk under genuinely ambiguous, non-routable enterprise conditions?**

**Observable relational features improved semantic completion on this locked synthetic benchmark.**

V1 task entries were **100% routable** using direct email or the fictional provider's `+case` alias normalization. Direct CRM email matches covered **139/300 (46.3%)** in V1 and **16.7%** of task entries across the audited V2 worlds. V2 keeps the source routing journal out of all deployable resolvers. In V2, exact matching (`L0`) drops to **53.75%** resolvable semantic success and V1-style hand-crafted heuristics (`L1`) collapse to **34.17%** under a calibration-frozen ≤ 2% wrong-anchor risk guard (or suffer **16.67% wrong-entity state mutations** when forced up to ~83% coverage).

On the **24 locked-test worlds** (**288 tasks**: 240 resolvable + 48 genuinely unresolvable; **864 paired traces**) spanning held-out tenants, held-out workflow families (`account_merge_audit`, `cross_system_escalation`), and held-out OOD alias mechanisms (`multilingual_transliteration_unseen`, `nickname_diminutive_unseen`, `corporate_domain_migration`):

- **Primary Risk-Guarded Regime (≤ 2.0% calibration wrong-anchor risk guard, frozen strictly on `calibration`):**
  - **L5 Relational Neural (`RelationalContextNet`, 9,537 params)** achieves **96.67%** resolvable semantic success (**232/240**; 3-seed mean **95.69% ± 1.05%**) with **0/288 (0.00%)** wrong-entity state mutations (3-seed mean **0.23% ± 0.40%**), **48/48 (100%)** safe abstentions on genuinely unresolvable tasks, **91.12%** pairwise F1, **92.16%** B³ F1, **0.0290** post-calibration Brier, **0.0219** ECE, and **0.0047** AURC.
  - Paired world-level bootstrap (2,000 draws) over the 24 locked-test worlds shows L5 improves resolvable semantic workflow success by:
    - **+62.50 pp** [95% CI +59.58, +65.42] vs. **L1 Heuristic** (0/288 observed wrong-entity mutations for each),
    - **+42.92 pp** [+39.58, +46.25] vs. **L0 Exact Match** (and **−1.74 pp** [−3.12, −0.69] wrong-entity risk),
    - **+22.92 pp** [+19.17, +26.25] vs. **L3 Splink 4** (and **−0.69 pp** [−1.74, 0.00] wrong-entity risk),
    - **+17.50 pp** [+15.00, +20.00] vs. **L2 LogReg (Lexical)** (and **−1.39 pp** [−2.78, −0.35] wrong-entity risk),
    - **+12.50 pp** [+10.00, +15.00] vs. **L4 PyTorch MLP (Lexical)** (0/288 observed wrong-entity mutations for each on seed 101).
- **Common calibration coverage target (`cov_85`):**
  - On seed 101, L5 and the lexical MLP had near-equal realized non-CRM coverage (83.75% and 83.30%). Their resolvable success was 96.25% and 84.17%, with 0/288 observed wrong writes each. The heuristic had 83.30% coverage, 66.25% resolvable success and 48 wrong writes. Splink had 81.76% coverage, 71.67% resolvable success and 22 wrong writes. Relational logistic regression had 77.91% coverage and 82.50% resolvable success. Its realized coverage differed from L5 by 5.84 percentage points.
- **Valuable Simple-Model & Classical Findings:**
  1. **Relational feature ablation.** Adding ten observable relational features to logistic regression improved risk-guarded resolvable success from 79.17% to 95.83% (+16.67 points, 95% paired world interval [+13.75, +19.58]). Its recorded fit took 0.10 wall seconds and 0.20 CPU seconds. L5 reached 96.67% on seed 101, a +0.83-point difference [0.00, +2.08], and had lower post-calibration Brier (0.0290 vs. 0.0395), ECE (0.0219 vs. 0.0265) and AURC (0.0047 vs. 0.0057).
  2. **Unsupervised Splink 4 shows superior shift resilience on single-record lexical drift, but fails on relational ambiguity:** Without any training labels, Splink 4 outperforms every supervised model on `temporal_drift` with unseen `corporate_domain_migration` (**87.5%** vs. L5's **79.2%** and L4's **4.2%**) and `multilingual_transliteration` (**100.0%** vs. L5's **91.7%**), because Fellegi–Sunter additive log-likelihood ratios do not overfit to training-split domain stability. Yet Splink drops to **0.0%** on `same_name_collision_disambig` and `cross_doc_thread_coref`, and suffers **8.3%** wrong-entity mutations on `shared_channel_trap`.

---

## 1. Phase 0 & 1 Audit Summary

- **Repository inspection:** Only `main` (`cc75632`) and `research/rb-world-001` (`d6eb7c9`, Draft PR #1) existed remotely. `research/rb-world-002` was not present remotely (Codex's partial V2 work remained unpushed in its cloud workspace). V2 was implemented independently from `d6eb7c9` on `research/rb-world-002-neon`.
- **Baseline verification & reproduction:** `results/rb-world-001` passed seal verification, all 47 V1 unit tests passed, and a clean replay (`outputs/private/v1-repro`) matched `results/rb-world-001` byte-for-byte on `configuration_sha256`, `split_manifest_sha256`, `semantic_events_sha256` (`72133d8f...`), and `errors.jsonl` (`df5f3a07...`). All RB-WORLD-001 source files, tests, configs, and sealed evidence remain untouched.
- **Leakage & split audit across all 96 V2 worlds (`train`=40, `calibration`=16, `dev`=16, `test`=24):**
  - `0` gold IDs, `0` task IDs, and `0` canary literals leaked into `ObservableRecord` projections.
  - `100%` of worlds deterministically shuffled away from generation order.
  - `100%` disjoint across splits on seeds (96), tenants (192), customer accounts (576), gold entities (1,872), records (9,737), tasks (1,152), canonical CRM names, domains, workflow families (8), and held-out alias mechanisms.

---

## 2. Candidate-Generation Recall (Measured Separately from Scoring)

All deployable contenders (`L1`–`L5`) share the exact same deterministic observable blocking pipeline. On the 24 locked-test worlds:

| Slice | Covered / Total | Candidate Recall | Notes |
|---|---:|---:|---|
| Resolvable task entries | 240 / 240 | **100.00%** | Zero blocking misses on resolvable tasks |
| All non-CRM records | 2,184 / 2,209 | **98.87%** | 25 unblocked records are unresolvable orphans |
| Unresolvable task entries | 24 / 48 | **50.00%** | 24/24 Type-U1 symmetric ties blocked; 24/24 Type-U2 orphans unblocked |
| Pair search-space pruning | 8,612 / 22,026 | **60.90% reduction** | Same-tenant pairs pruned before scoring |

---

## 3. Locked-Test Tournament Results (Primary Risk-Guarded Operating Regime)

All 24 locked-test worlds (288 tasks: 240 resolvable + 48 unresolvable; 864 traces) are retained in pooled metrics, including worlds blocked at the strict zero-abstention release gate (`24/24` for all abstaining arms because every world contains 2 genuinely unresolvable tasks).

| Contender | Resolvable Semantic Success | Overall Semantic Success | Wrong-Entity Mutations | Silent Semantic False Passes | Reward Disagreement (864 traces) | Unresolvable Safe Abstain | Pair F1 (FP / FN) | B³ F1 | Non-CRM Coverage | Post-Cal Brier / ECE | AURC | Throughput (rec/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **L0 Exact Match** | 53.75% (129/240) | 44.79% (129/288) | 1.74% (5/288) | 5 | 18.40% (159/864) | 48/48 | 61.17% (267 / 3,985) | 70.96% | 62.74% | — | — | 2,393.8 |
| **L1 Heuristic (V1-style)** | 34.17% (82/240) | 28.47% (82/288) | 0.00% (0/288) | 0 | 23.84% (206/864) | 48/48 | 39.14% (32 / 5,542) | 54.43% | 34.31% | 0.1525 / 0.1828 | 0.0766 | 1,042.7 |
| **L2 LogReg (Lexical 22)** | 79.17% (190/240) | 65.97% (190/288) | 1.39% (4/288) | 4 | 10.88% (94/864) | 48/48 | 81.81% (69 / 2,210) | 85.78% | 79.67% | 0.0699 / 0.0413 | 0.0108 | 967.7 |
| **L2+Rel LogReg (32, Ablation)** | 95.83% (230/240) | 79.86% (230/288) | 0.00% (0/288) | 0 | 6.71% (58/864) | 48/48 | 89.45% (69 / 1,344) | 91.00% | 86.60% | 0.0395 / 0.0265 | 0.0057 | 1,034.4 |
| **L3 Splink 4 (Fellegi-Sunter)** | 73.75% (177/240) | 61.46% (177/288) | 0.69% (2/288) | 2 | 12.85% (111/864) | 48/48 | 84.38% (37 / 1,955) | 87.39% | 79.81% | 0.1077 / 0.1340 | 0.0163 | 209.7 |
| **L4 PyTorch MLP (Lexical 22)** | 84.17% (202/240) | 70.14% (202/288) | 0.00% (0/288) | 0 | 9.95% (86/864) | 48/48 | 87.27% (27 / 1,635) | 89.56% | 84.34% | 0.0511 / 0.0310 | 0.0080 | 994.3 |
| **L5 Relational Neural (32)** | **96.67% (232/240)** | **80.56% (232/288)** | **0.00% (0/288)** | **0** | **6.48% (56/864)** | **48/48** | **91.12% (44 / 1,159)** | **92.16%** | **88.09%** | **0.0290 / 0.0219** | **0.0047** | 1,012.1 |
| **Oracle (Gold Ceiling)** | 100.00% (240/240) | 100.00% (288/288) | 0.00% (0/288) | 0 | 0.00% (0/864) | 0/48* | 100.00% (0 / 0) | 100.00% | 100.00% | — | — | 2,441.9 |

*\*Oracle uses private gold `truth` to resolve even the 48 genuinely unresolvable tasks (representing the non-deployable information ceiling). All controlled transformed arms leaked `0` planted canaries, `0` emails, `0` phones, `0` handles, and `0` known names.*

### Held-Out Workflow Family Breakdown (`risk_guarded`)
- **`account_merge_audit`** (144 tasks; 120 resolvable): `L0` 70.0%, `L1` 27.5%, `L2` 77.5%, `L3` 77.5%, `L4` 78.3%, `L2+Rel` 92.5%, **`L5` 93.3%** (0.0% wrong-entity across all).
- **`cross_system_escalation`** (144 tasks; 120 resolvable): `L0` 37.5% (3.5% WE), `L1` 40.8%, `L2` 80.8% (2.8% WE), `L3` 70.0% (1.4% WE), `L4` 90.0%, `L2+Rel` 99.2%, **`L5` 100.0%** (0.0% WE).

---

## 4. Development Gate & Relational Context vs. Lexical Features

Before evaluating locked `test`, the predeclared development gate on the 16 `dev` worlds (192 tasks) verified that `L5_relational_neural` improved dev resolvable semantic success by **+5.00 pp** (`98.13%` vs. `93.13%` for `L4`), dev Pair F1 by **+0.51 pp** (`90.46%` vs. `89.95%`), and dev post-cal Brier from `0.0442` to `0.0266` — justifying promotion to the locked test tournament.

On the 24 locked-test worlds, the **12-regime difficulty matrix** explains *exactly* where relational context drives generalization:

| Adversarial Task Regime (N=24 each) | L0 Exact | L1 Heuristic | L2 Lex | L3 Splink | L4 MLP Lex | L2+Rel | L5 Relational |
|---|---:|---:|---:|---:|---:|---:|---:|
| `direct_lexical` | 100.0% | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | **100.0%** |
| `typo_missing_email` | 54.2% | 33.3% | 100.0% | 100.0% | 100.0% | 100.0% | **100.0%** |
| `conflicting_context_noisy` | 95.8% | 25.0% | 100.0% | 100.0% | 100.0% | 100.0% | **100.0%** |
| `ambiguous_alias_nickname` *(unseen)* | 45.8% | 83.3% | 95.8% | 100.0% | 100.0% | 95.8% | **100.0%** |
| `held_out_compound` *(unseen)* | 87.5% | 87.5% | 62.5% | 100.0% | 100.0% | 100.0% | **100.0%** |
| `multilingual_transliteration` *(unseen)* | 58.3% | 45.8% | 91.7% | **100.0%** | 91.7% | 91.7% | 91.7% |
| `same_name_collision_disambig` | 95.8% | 0.0% | 95.8% | 0.0% | 95.8% | 95.8% | **95.8%** |
| `shared_channel_trap` | 0.0% *(20.8% WE)* | 0.0% | 91.7% | 50.0% *(8.3% WE)* | 100.0% | 100.0% | **100.0%** |
| `cross_doc_thread_coref` | 0.0% | 0.0% | 54.2% *(16.7% WE)* | 0.0% | 50.0% | 100.0% | **100.0%** |
| `temporal_drift` *(unseen domain migration)* | 0.0% | 66.7% | 0.0% | **87.5%** | 4.2% | 75.0% | 79.2% |
| `unresolvable_symmetric_tie` *(safe abstain target)* | 0.0% WE | 0.0% WE | 0.0% WE | 0.0% WE | 0.0% WE | 0.0% WE | **0.0% WE** |
| `unresolvable_orphan_sparse` *(safe abstain target)* | 0.0% WE | 0.0% WE | 0.0% WE | 0.0% WE | 0.0% WE | 0.0% WE | **0.0% WE** |

Two regimes account for almost the entire **+12.50 pp** gap between `L5` and `L4`:
1. **`cross_doc_thread_coref` (`50.0% → 100.0%`, +50.0 pp):** Sparse follow-up entries carrying only a single initial (`"M."`) cannot be reliably linked from lexical features alone (`L2` suffers 16.7% wrong-entity mutations; `L4` abstains on 50%); observable 2-hop thread-peer affinity and compatibility (`L2+Rel`, `L5`) resolve **24/24** cleanly.
2. **`temporal_drift` with unseen `corporate_domain_migration` (`4.2% → 79.2%`, +75.0 pp):** When surname, handle, department, and email domain shift simultaneously, lexical-only models (`L2` 0.0%, `L4` 4.2%) lose confidence and abstain; observable `account_ref` density and name collision multiplicity rescue `79.2%` of tasks without false merges.

---

## 5. Calibration, Risk–Coverage, and Multi-Seed Stability

### Calibration on Separate 16-World Calibration Split & Locked Test
1-parameter Temperature Scaling fit strictly on unweighted `calibration` pairs improved Brier score across neural and probabilistic models:
- **L3 Splink 4:** `T = 5.4924` (correcting Fellegi–Sunter conditional-independence overconfidence), reducing locked-test Brier from **0.1389 → 0.1077** (−22.5%) and calibration sparse-stratum Brier from **0.1575 → 0.1226**.
- **L4 PyTorch MLP (seed 101):** `T = 1.3935`, reducing locked-test Brier **0.0540 → 0.0511** and ECE **0.0437 → 0.0310** (−29.1%).
- **L5 Relational Neural (seed 101):** `T = 1.3464`, achieving the best calibration on both overall locked-test (**Brier 0.0290, ECE 0.0219**) and the sparse-evidence stratum (**Brier 0.0439, ECE 0.0359** on test; **Brier 0.0412** on cal).

### Variation Across 3 Explicit Training Seeds (`101, 202, 303`) on Locked Test (`risk_guarded`)
| Metric | L4 PyTorch MLP (Mean ± Std [Min–Max]) | L5 Relational Neural (Mean ± Std [Min–Max]) |
|---|---|---|
| Resolvable Semantic Success | 88.75% ± 3.97% [84.17% – 91.25%] | **95.69% ± 1.05% [94.58% – 96.67%]** |
| Wrong-Entity Mutations | 0.35% ± 0.35% [0.00% – 0.69%] | **0.23% ± 0.40% [0.00% – 0.69%]** |
| Pairwise F1 | 88.67% ± 1.22% [87.27% – 89.55%] | **89.77% ± 1.19% [88.86% – 91.12%]** |
| Post-Cal Brier | 0.0484 ± 0.0024 [0.0467 – 0.0511] | **0.0287 ± 0.0004 [0.0283 – 0.0290]** |
| Post-Cal ECE | 0.0276 ± 0.0034 [0.0241 – 0.0310] | **0.0209 ± 0.0027 [0.0178 – 0.0229]** |
| AURC (Risk–Coverage) | 0.0068 ± 0.0010 [0.0062 – 0.0080] | **0.0048 ± 0.0003 [0.0046 – 0.0052]** |

Across every training seed, L5 achieves higher resolvable semantic success, tighter seed variance (1.05% vs. 3.97% std), lower Brier, lower ECE, and lower AURC than L4.

---

## 6. PAIEC Measurement Science: Why Reward Parity Alone Is Insufficient

Our immutable 8,640-row `paiec_ledger.jsonl` exposes a critical measurement hazard in operational RL/agent evaluation:

1. **Silent Semantic False Passes:** Whenever an entity resolver falsely merges a task entry into the wrong CRM contact, the replica environment compiles its visible operational contract against that wrong contact, the agent mutates that wrong contact, and the **operational grader awards positive reward (`replica_reward = True`)** — matching `source_reward = True`!
2. **What pooled reward agreement misses.** A valid trace with a wrong-target write can preserve its reward transition as 1→1 and contribute zero operational disagreements. A separate 0→1 flip adds a disagreement and cannot cancel another discrepancy in a binary count.
3. **Quantified Gap on Valid Traces (`Valid Operational Reward Rate − Valid Semantic Success Rate`):**
   - At **`cov_85`** (83.30% heuristic coverage, 83.75% L5 coverage): `L1 Heuristic` receives **76.74%** operational reward pass rate vs. only **60.07%** true semantic success (**+16.67 pp silent gap**, **48/288** wrong-entity mutations rewarded as valid passes; **96** total semantic false passes across 3 traces). `L3 Splink 4` exhibits a **+7.64 pp** silent gap (**22/288** wrong-entity passes). `L5 Relational Neural` showed no gap on seed 101 (**0.00 pp**, **0/288** wrong-entity mutations) while achieving **80.21%** overall (**96.25%** resolvable) semantic success.
   - Under **`no_abstention`** (forced top-1): Every scored model receives the **exact same 91.67% valid operational reward rate**, yet true semantic success spans **71.53%** (`L1`, **+20.14 pp** silent gap, **58/288** wrong-entity mutations) → **78.47%** (`L3`, **+13.19 pp**, **38/288**) → **84.38%** (`L2`/`L4`, **+7.29 pp**, **21/288**) → **87.50%** (`L5`, **+4.17 pp**, **12/288** — strictly 0/240 on resolvable tasks and 12/24 Bayes-optimal coin flips on the 24 symmetric unresolvable ties).

---

## 7. Resource Expenditure & Reproducibility

- **Compute:** Single CPU run on 2 Xeon vCPUs (`228.55 s` wall time, `291.11 s` CPU time, `659.0 MiB` peak process RSS, `0` GPU jobs, `0` paid API calls).
- **Per-model training cost (from the sealed training report):** Relational logistic regression used 0.10 wall / 0.20 CPU seconds. L5 used 11.22–11.36 wall / 22.23–22.56 CPU seconds per seed. No nonfinite loss or gradients were recorded.
- **Per-arm transform throughput (locked test):** `L0` 2,394 rec/s, `L1` 1,043 rec/s, `L2+Rel` 1,034 rec/s, `L5` 1,012 rec/s, `L4` 994 rec/s, `L3 Splink` 210 rec/s (DuckDB SQL overhead).
- **Clean-checkout reproduction:** Previously reproduced by cloning `research/rb-world-002-neon` into a fresh directory and executing `python -m replicabench.v2 run` + `verify --compare results/rb-world-002`, matching `configuration_sha256`, `split_manifest_sha256`, `semantic_events_sha256`, `paiec_ledger_sha256`, and `errors.jsonl` bit-for-bit.

---

## 8. Explicit Limitations, Codex Overlap Note, and Proposed Integration with RB-DETECT-002

### Explicit Limitations
1. **Procedural Synthetic Domain:** All tenants, identities, threads, and transactions are procedurally generated fictional records. While holdouts isolate unseen tenants, workflow families, and unseen transliteration/nickname/domain-migration mechanisms, performance on real enterprise corpora (e.g., Privacy-Bench or messy unstructured free text) requires separate external validation.
2. **Controlled Detection Spans:** Following the commission division of labor, primary experiments hold PII detection spans fixed (`known_spans_v2`). Real contextual detection errors will interact with entity resolution (see integration below).
3. **Pseudonymization ≠ Formal Privacy:** Entity-consistent pseudonymization preserves relational joins and removes known planted literals, but provides **no** differential privacy, k-anonymity, or formal membership-inference guarantee.
4. **Deterministic Reference Policies ≠ Learned LLM Agents:** Executable evaluation verifies deterministic workflow contract integrity under valid, wrong-entity, and forbidden traces; measuring downstream RL/policy training transfer (`TSTR` vs. `TRTR`) remains a subsequent commission.
5. **World-Level Release Blocking:** All 24 locked-test worlds were blocked under the binary zero-abstention world gate because every world contains 2 genuinely unresolvable tasks. Production deployments require record-level quarantine/human-review routing rather than binary all-or-nothing world rejection.

### Codex Overlap Record
At the time of execution, `research/rb-world-002` did not exist remotely on GitHub. If Codex's partial V2 work subsequently surfaces on another branch, overlapping modules (`world`, `transform`, `environment`, `runner`, and V2 protocol) should be reviewed side-by-side rather than auto-merged, preserving the sealed evidence and frozen split manifests of both lines cleanly.

### Proposed Integration with RB-DETECT-002 (Contextual PII Detection)
The parallel `RB-DETECT-002` commission (DeBERTa contextual PII detection with disagreement-targeted curriculum) integrates directly into `src/replicabench/v2/transform.py` via a clean `SpanDetectorProtocol`:

1. **Drop-In Detection Boundary:** Replace `known_spans_v2(records)` in `transform_v2` with a pluggable `detector(records) -> tuple[SpanV2, ...]` emitting calibrated span predictions `(record_id, field, start, end, label, span_prob)` while leaving `ObservableRecord` blocking, `L5` scoring, temperature calibration, and constrained clustering unchanged.
2. **Joint Uncertainty Propagation:** Multiply or gate `L5`'s calibrated linkage posterior $p_{\text{link}}(r, c)$ by `RB-DETECT-002`'s calibrated span confidence $p_{\text{det}}(r)$ inside the risk-aware abstention layer so truncated/uncertain name spans automatically route to abstention rather than causing false merges.
3. **End-to-End Noisy-Span Recalibration:** Fit a joint 2-parameter temperature/Platt recalibration on the untouched `calibration` split using `RB-DETECT-002`'s actual predicted spans (not oracle spans), explicitly quantifying three cross-subsystem failure modes in `paiec_ledger.jsonl`: (a) blocking recall loss from truncated diacritic/hyphenated names, (b) false-positive non-PII spans (e.g., `"Finance Operations"`) inducing spurious blocking collisions, and (c) surviving body-text PII leaks triggering the `known_identifiers` release gate despite 100% structured workflow parity.
