# Prospective Protocol: RB-WORLD-002 (Adversarial Relational Intelligence)

**Status:** Frozen prior to locked-test evaluation  
**Commission:** RB-WORLD-002 — Neon Failover Commission  
**Immutable V1 Baseline:** `d6eb7c9351fa126fc988b6fc223e858694b5e68d` (`research/rb-world-001`)  
**Research Branch:** `research/rb-world-002-neon`  
**Frozen Config:** [`configs/rb-world-002.json`](../configs/rb-world-002.json)  

---

## 1. Recovery Audit and Baseline Verification

Before designing V2, the repository (`KarimGhandour/replicabench-worlds`) was audited across all remote branches, Git refs, tags, forks, issues, and pull requests:

- Remote branches present: `main` (`cc75632`) and `research/rb-world-001` (`d6eb7c9`, Draft PR #1).
- `research/rb-world-002` does not exist remotely; Codex's subsequent V2 work remained in its isolated cloud workspace and is not recoverable from GitHub.
- Therefore, V2 is implemented independently from `d6eb7c9` on `research/rb-world-002-neon` while preserving `RB-WORLD-001` (`src/replicabench/*.py`, `configs/rb-world-001.json`, `results/rb-world-001/`, `results/review/`, and all 47 V1 tests) completely unchanged.
- Existing seal verification (`python -m replicabench verify --run results/rb-world-001`) and clean deterministic replay (`verify --compare results/rb-world-001`) both passed with identical `configuration_sha256`, `split_manifest_sha256`, `semantic_events_sha256` (`72133d8f...`), and `errors.jsonl` digest (`df5f3a07...`).

---

## 2. Scientific Diagnosis of V1 and Primary Research Question

### Why V1's headline result relied on a shortcut
In RB-WORLD-001, every `task_entry` artifact was guaranteed to carry either the CRM anchor's exact email or a provider-defined `+case{k}` alias (`if not task_entry` guarded all weak/relay emails), and both `environment._address_key` and `transform.normalized_email(collapse_tags=True)` hardcoded the exact `+case` stripping rule. Consequently, V1's heuristic resolver achieved 300/300 valid semantic success and 0/900 reward disagreements on task entries without solving genuinely ambiguous entity resolution.

### Primary Research Question
> **Does learned entity resolution improve semantic workflow integrity at comparable coverage and wrong-entity risk under genuinely ambiguous, non-routable enterprise conditions?**

### Secondary Hypotheses
1. **H1 (Shortcut Elimination):** When the source routing journal is withheld and task entries undergo realistic enterprise noise (aliases, transliterations, typos, shared channels, missing attributes, temporal drift, conflicting context, same-name collisions), exact-string matching (`L0`) and V1-style hand-crafted heuristics (`L1`) suffer severe semantic degradation and/or high wrong-entity mutation rates.
2. **H2 (Relational Context vs. Lexical Alone):** Adding observable relational/graph context (customer account affiliation, tenant-level shared-channel collision frequencies, and 2-hop cross-document thread neighborhood evidence) improves entity resolution and downstream semantic workflow integrity over lexical/attribute features alone (`L5` vs. `L4`, and diagnostic `L2+rel` vs. `L2`). **Decision gate:** `L5` is promoted to the locked test evaluation only if it improves development-set pairwise F1 or semantic success at matched wrong-entity risk over `L4`.
3. **H3 (Calibration & Risk-Aware Abstention):** Post-hoc 1-parameter temperature scaling fit on an untouched `calibration` split reduces Brier score and ECE compared with raw model scores, and risk-aware abstention `(p_1 >= tau_p, p_1 - p_2 >= tau_m)` frozen strictly on `calibration` substantially reduces wrong-entity mutations on genuinely unresolvable tasks while preserving coverage on resolvable tasks.
4. **H4 (Reward Parity vs. Semantic Correctness):** Operational reward parity (`source_reward == replica_reward`) substantially underestimates semantic harm whenever a false entity merge causes an agent to mutate the wrong CRM contact while satisfying the corrupted replica contract (`semantic_false_reward_pass`).

Simple models outperforming complex models and negative findings on any hypothesis are explicitly acceptable scientific outcomes.

---

## 3. Adversarial World Design & Strict Leakage Boundaries

### Enterprise Schema
Each fictional world contains 2 independent tenants, 3 customer accounts per tenant (6 accounts/world), and 3–4 CRM contacts per account (18–24 contacts/world), generating multi-modal artifacts across:
- `account` (CSV) — enterprise customer account records (shared across multiple contacts at that customer).
- `crm` (CSV) — master contact records (one anchor per contact).
- `transaction` (CSV) — billing/payment records.
- `ticket` (JSONL) — support/operations tickets.
- `chat` (JSONL) — internal/customer chat messages.
- `email` (EML) — email messages.
- `world.sqlite` — unified relational mirror with `PRAGMA foreign_keys = ON`.

### Adversarial Ambiguity Phenomena
Every world systematically injects all 11 required failure modes directly into **both** background artifacts and **task-entry** artifacts:
1. **Same-name collisions:** At least two distinct contacts per tenant share an identical canonical full name (and often overlapping customer account/department).
2. **Ambiguous aliases:** Initial + surname (`M. Kovac`), reversed (`Kovac, Mira`), partial names, and informal nicknames/diminutives.
3. **Multilingual names & transliteration:** Unicode diacritics, Nordic/Slavic/Turkish/Germanic/Arabic transliteration variants (e.g., `Kováč`/`Kovac`, `Müller`/`Mueller`, `Łukasz`/`Lukasz`, `Şahin`/`Sahin`, `Al-Mansūr`/`Al Mansour`).
4. **Typographical variation:** Adjacent transpositions, dropped/substituted characters in names, email local-parts, and handles.
5. **Shared contact information:** Shared team mailboxes (e.g. `billing@org.invalid`, `ops@org.invalid`) and shared office desk phones assigned to multiple contacts within an account—acting as high-degree false-merge traps for lexical-only linkers.
6. **Missing attributes:** Partial or completely absent emails, phones, handles, departments, or regions (controlled by profile: `standard`, `dense`, `noisy`, `sparse`).
7. **Conflicting contextual evidence:** Stale or contradictory department/region hints on noisy records.
8. **Temporal changes:** Contacts undergo recorded enterprise transitions at `change_day` (surname change, department transfer, handle update, or domain migration); artifact timestamps (`day` in `1..180`) interact with drift.
9. **Cross-document coreference:** Multi-artifact `thread_id` chains where a sparse follow-up record (e.g. chat with only `"M."` and no email/phone) shares a thread with an earlier richer message; threads occasionally also include a colleague from the same account so thread co-occurrence is informative rather than deterministic.
10. **Highly similar distractors:** Near-identical names (1–2 edit distance) and same-account colleagues sharing department/region/company domain.
11. **Genuinely unresolvable cases:** Every world includes 2 tasks (`resolvable=False`) whose entry records present strictly symmetric/indistinguishable evidence between same-name/shared-channel contacts (or missing all linking signals), making confident identification information-theoretically impossible without private routing logs.

### Strict Separation: Observable Inputs vs. Private Evaluator Metadata
Deployable resolvers receive **only** a `ShuffledObservableWorld` containing `tuple[ObservableRecord, ...]` in deterministic per-world cryptographically-seeded random order, stripping all private metadata.

Deployable resolvers **never** receive:
- Gold entity identifiers (`truth: dict[str, str]`),
- Expected task contracts or targets (`tasks: tuple[TaskV2, ...]`),
- The private source routing journal (`source_routing: dict[str, str]`),
- Generator difficulty/alias-mechanism labels (`record_metadata`),
- World seed, split name, profile name, or seed-derived identity tokens,
- Privileged filenames or row-order cues,
- Protected workflow foreign keys (`parent_id`) or planted canaries (`canary`).

Automated leakage-detection tests verify schema purity, input-permutation invariance, absence of private/seed/gold tokens in observable records and extracted feature vectors, and strict isolation of `calibration`, `dev`, and `test` partitions from training and hard-negative mining.

---

## 4. Disjoint Splits and Holdouts

| Partition | Worlds | Tasks (Resolvable / Unresolvable) | Held-Out Tenants & Names | Workflow Families | Held-Out Alias Mechanisms | Role |
|---|---:|---:|---|---|---|---|
| `train` | 40 | 480 (400 / 80) | Disjoint pool A | `renewal`, `refund`, `ticket_routing`, `access_provisioning` | None (base mechanisms only) | Model parameter fitting, feature scaler fit, hard-negative mining |
| `calibration` | 16 | 192 (160 / 32) | Disjoint pool B | `billing_dispute` | `phone_extension_shift` | Untouched by training; temperature scaling fit & risk-coverage threshold freezing |
| `dev` | 16 | 192 (160 / 32) | Disjoint pool C | `invoice_reconciliation` | `hyphenated_compound_middle_initial`, `phone_extension_shift` | Early checkpoint selection, L4 vs. L5 decision gate, ablations |
| `test` (Locked) | 24 | 288 (240 / 48) | Disjoint pool D | `account_merge_audit`, `cross_system_escalation` | `multilingual_transliteration_unseen`, `nickname_diminutive_unseen`, `corporate_domain_migration` | Single locked evaluation after protocol, models, and thresholds are frozen |

All 96 world seeds (`1009..4177`) are strictly disjoint from each other and from RB-WORLD-001 (`17..587`). Surface name vocabularies, company domains, tenant IDs, account IDs, entity IDs, and nickname tables are disjoint across partitions.

---

## 5. Entity-Resolution Tournament & Shared Pipeline

All deployable contenders (`L1`–`L5`) share:
1. **Controlled detection spans** (primary experiment; contextual PII detection is owned by the parallel `RB-DETECT-002` commission).
2. **Identical deterministic candidate generation (blocking)** per tenant using observable attributes only (normalized email, email local-part, normalized phone / last-7 digits, handle, transliterated surname, 3-char name prefix/initial+surname, shared `account_ref`, and shared `thread_id` peer anchors). Candidate-generation recall is measured and reported separately from pair-scoring recall.
3. **Identical constrained clustering & risk-aware abstention interface:**
   - Cross-tenant `cannot-link`.
   - Distinct-CRM-anchor `cannot-link` (no two distinct CRM records may collapse into one cluster).
   - Risk-aware abstention: assign record `r` to highest-scoring candidate CRM anchor `c_1` iff `p_1 >= tau_p` and `(p_1 - p_2) >= tau_m`; otherwise abstain (`abstain/{r.id}`).

### Contenders
- **L0 (`L0_exact`):** Global exact normalized-string replacement (no fuzzy/probabilistic/learned linkage).
- **L1 (`L1_heuristic`):** V1-style hand-crafted heuristic scorer adapted to V2 attributes without any `+case` or routing-journal shortcut.
- **L2 (`L2_logreg`):** Standardized L2-regularized Logistic Regression on the 22 base lexical/attribute/temporal features (`BASE_FEATURES`).
- **L2+rel (`L2_logreg_rel`, diagnostic ablation):** Identical L2-regularized Logistic Regression on `BASE_FEATURES + RELATIONAL_FEATURES` (32 features) to disentangle relational feature gains from neural nonlinearity.
- **L3 (`L3_splink`):** Splink 4 (`DuckDBAPI`) probabilistic Fellegi–Sunter record linkage model fitted via random-sampling `u` estimation and EM `m` estimation strictly on `train` observable records.
- **L4 (`L4_mlp_lexical`):** Custom PyTorch MLP trained ONLY on `BASE_FEATURES` (22 lexical/attribute/temporal features) across 3 explicit seeds (`101, 202, 303`).
- **L5 (`L5_relational_neural`):** Custom PyTorch gated dual-branch relational/graph-context neural scorer trained on `BASE_FEATURES` (22) + `RELATIONAL_FEATURES` (10 observable account/thread-neighborhood/collision-frequency features) across 3 explicit seeds (`101, 202, 303`). Promoted to locked test only if dev evidence justifies it over `L4`.
- **Oracle (`Oracle`):** Non-deployable gold-information upper bound (`truth`).

### Custom PyTorch Training Specification (`L4`, `L5`)
- Weighted binary cross-entropy (`BCEWithLogitsLoss(pos_weight=...)`) with exact class counts logged.
- Training-only hard-negative mining starting at epoch 3 (35% highest-risk training negatives + 65% uniform training negatives, strictly inside `train`).
- Explicit finite checks (`torch.isfinite`) on batch inputs, logits, loss, weights, and gradients at every step.
- Gradient L2-norm and max-abs monitoring with gradient clipping (`max_norm=2.0`).
- Early checkpoint selection by `dev` PR-AUC / validation loss with patience 10.
- 3 explicit training seeds (`101, 202, 303`) with deterministic batch ordering and reproducible weight serialization (`*.weights.json` + SHA-256).
- Full CPU/wall-time/peak-RSS resource accounting.

---

## 6. Calibration, Threshold Freezing & Evaluation Plan

### Calibration and Operating Regimes (Strictly on `calibration` Split)
1. Fit 1-parameter Temperature Scaling `p_cal = sigmoid(logit / T)` minimizing NLL on unweighted, naturally blocked `calibration` candidate pairs (for `L1`, `L2`, `L2+rel`, `L3`, `L4`, `L5`). Record pre/post Brier score, ECE (10 bins with denominators), and sparse-evidence stratum calibration.
2. Compute full risk–coverage curves on `calibration`.
3. Freeze three predeclared operating regimes from `calibration` **before** locked-test evaluation:
   - **Risk-guarded primary operating point:** highest calibration coverage achieving calibration wrong-anchor risk ≤ 2.0%.
   - **Coverage-matched operating points:** calibration thresholds matched to `75%` and `85%` resolved coverage (plus L1-matched coverage) so methods are compared at identical coverage.
   - **Unabstained stress diagnostic (`no_abstention`):** forces top-1 candidate assignment to expose raw wrong-entity mutation risk.

### Locked-Test Evaluation Metrics (All 13 Required Dimensions)
1. Pairwise and B-cubed cluster precision, recall, and F1.
2. Candidate-generation recall (reported separately).
3. False merges and false splits (pair counts and record-level wrong-anchor assignments).
4. Brier score and Expected Calibration Error (pre- and post-calibration, plus sparse stratum).
5. 10-bin reliability diagrams with bin counts.
6. Risk–coverage curves (Area Under Risk–Coverage curve, AURC, plus discrete operating points).
7. Release eligibility (blocked worlds vs. releasable worlds, retaining **all** 24 locked-test worlds in pooled analysis).
8. Semantic workflow success (overall, resolvable subset, unresolvable subset, and workflow-family macro/micro).
9. Wrong-entity state mutations (`valid_wrong_entity_action`).
10. Operational reward disagreement (across valid, wrong-entity, and forbidden traces: 864 traces on locked test).
11. Semantic false passes (`replica_reward=True & semantic_success=False`) and semantic false failures (`replica_reward=False & semantic_success=True`).
12. Unsolvable tasks (broken joins / safe abstentions on resolvable vs. genuinely unresolvable tasks).
13. Runtime, throughput (records/sec), CPU time, wall time, and peak RSS.

### Statistical Inference & PAIEC Measurement Science
- **Paired world-level bootstrap:** 2,000 draws over the 24 locked-test worlds (retaining task and trace dependence within each world), reporting 95% percentile intervals for key paired contrasts (`L5 − L4`, `L5 − L1`, `L4 − L1`, `L5 − L2`, `L5 − L3`, `L5 − L0`, `L5 − Oracle`).
- **Seed variation:** Report mean, min–max, and standard deviation across the 3 training seeds (`101, 202, 303`) for `L4` and `L5`.
- **PAIEC Immutable Ledger:** Record- and task-level immutable JSONL ledger (`paiec_ledger.jsonl`) linking observable evidence digest → candidate set & pair predictions → calibrated confidence & margin → cluster assignment & abstention decision → transformation decision → agent action trace hash → operational reward → independent semantic judgment → failure attribution.
- **Error Atlas & Dashboard:** Quantify subsystem attribution (blocking miss, pair-scoring false merge/split, abstention over-caution/under-caution, shared-channel trap, temporal drift, unseen transliteration/nickname, operational-grader semantic false pass) and explicitly measure the gap between **operational reward parity** and **semantic correctness**.

---

## 7. Explicit Non-Claims & Scope Boundaries

- All data are procedurally generated fictional enterprise records.
- Pseudonymization and entity-consistent replacement do **not** provide formal differential privacy or anonymization guarantees.
- Reference-policy execution measures deterministic executable contract integrity, not learned LLM agent generalization.
- Contextual PII detection spans are controlled in the primary experiment; end-to-end integration with the parallel `RB-DETECT-002` DeBERTa detector is documented as a concrete integration interface without interfering with that agent's work.
