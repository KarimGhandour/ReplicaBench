# Prospective Experimental Protocol: RB-DETECT-002 (Contextual Privacy Intelligence)

Frozen against immutable baseline `d6eb7c9351fa126fc988b6fc223e858694b5e68d` on branch `research/rb-detect-002` prior to locked test evaluation.

## 1. Research Questions

1. **Root-cause decomposition:** Why did RB-WORLD-001's end-to-end detector (`D0`) leave 794 of 950 distinct original name strings in transformed text despite 3,094 true-positive name spans, and how does span-level recall map to distinct-original-value survival and document-level leakage?
2. **Contextual generalization:** Can a compact, permissively licensed fine-tuned contextual encoder (`D4`) outperform regex rules (`D0`, `D1`), Presidio+spaCy (`D2`), and pretrained zero-shot/NER models (`D3`) across unseen personas, unseen enterprise document formats, ambiguous common-word names, multilingual names, and external human-annotated workspace exports (`TonicAI/Privacy-Bench` v2.5)?
3. **Disagreement-targeted curriculum (`D5` vs `D4`):** Does a training-only hard-example curriculum inspired by PAIEC error auditing and MDKD disagreement-targeted learning (explicitly **not** exact autoregressive Maximum Divergence Knowledge Distillation) improve privacy protection or calibration over ordinary uniform fine-tuning (`D4`) at **matched training tokens/steps** and when **mining/rescoring compute is explicitly accounted for**?
4. **Downstream utility & calibration:** When bridged through a documented adapter into the fixed RB-WORLD-001 `entity_aware` resolver, do contextual detectors eliminate residual name leakage while maintaining **zero reward disagreement** and well-calibrated selective-abstention risk–coverage curves?

## 2. Disjoint Datasets & Zero-Leakage Splits

All training, validation/calibration, and locked test splits are frozen in [`configs/rb-detect-002.json`](../configs/rb-detect-002.json):

| Suite | Train | Dev / Calibration | Locked Test | Disjointness Guarantee |
|---|---|---|---|---|
| **RB-DETECT-002 Contextual Enterprise Worlds** | 18 worlds (seeds 1009–1109) | 6 worlds (seeds 1301–1327) | 8 worlds (seeds 1409–1451) | **Disjoint personas, disjoint orgs, disjoint ambiguous-word sets, and 6 completely unseen test document formats** (`executive_minutes`, `hr_legal_review`, `audit_log_entry`, `forwarded_thread`, `signature_block_email`, `slack_mention_thread`). |
| **Exhaustive Fictional Challenge Suite** | None | None | 120 exhaustively annotated items | 100% locked test; 12 items per failure-taxonomy category including pure hard-negative contrasts with zero PII. |
| **Tonic Privacy-Bench v2.5 (CC BY 4.0, `a558605e`)** | 3 exports (3,421 docs/chunks) | 1 export (1,208 docs/chunks) | 2 exports (2,509 docs/chunks; 600-doc matched panel) | **Connected-component persona split** audited to have **zero full-name and zero email overlap** across splits; retains person-vs-organization name ambiguity in locked test. |
| **RB-WORLD-001 Regression Panel** | **Excluded from D4/D5 training** | — | All 30 pinned worlds (2,298 records, 300 tasks, 900 traces) | 100% out-of-sample for D4 and D5; fixed `entity_aware` resolver used identically for all detectors. |
| **Incomplete-Annotation Diagnostic** | — | — | 1 generated-GT diagnostic export (200 messages, ~88.5% recall) | Evaluates recall on annotated gold while treating unannotated predictions as `unknown_unannotated` rather than automatically negative. |

## 3. Model Tournament (D0–D5) & Frozen Training Controls

- **D0 (`LegacyReplicaBenchDetector`):** Exact RB-WORLD-001 `detect_spans` baseline.
- **D1 (`ImprovedRuleDetector`):** Expanded schema-aware regexes (honorifics, greetings, headers, inverted/initial patterns, RFC emails, `@handles`, canaries) + curated negative org/month denylist.
- **D2 (`PresidioDetector`):** Pinned `presidio-analyzer==2.2.366` + `spacy==3.8.18` (`en_core_web_sm==3.8.0`, MIT) + domain canary/handle/`.invalid` recognizers.
- **D3 (`PretrainedNeuralDetector`):** Selected empirically on `dev` from Apache-2.0 / MIT pretrained comparators (`dslim/bert-base-NER`, `knowledgator/gliner-pii-edge-v1.0`, `urchade/gliner_multi_pii-v1`).
- **D4 (`FineTunedContextualEncoder`):** Compact cased encoder selected empirically on `dev` (comparing `distilbert/distilbert-base-cased` vs `microsoft/deberta-v3-xsmall` on quality, throughput, RAM, and licensing) trained via a custom PyTorch loop (`src/replicabench/detection/ml/trainer.py`) with uniform sampling for **180 gradient steps** (`batch_size=16`, 2,880 example draws).
- **D5 (`DisagreementCurriculumEncoder`):** Identical architecture, seed, optimizer, loss, and **matched 180 total gradient steps** (45 warmup steps + 135 curriculum steps using training-only mining over FN, FP, inter-detector disagreement, warmup student top-5 token entropy, and ambiguous contextual cues). We separately record exact mining + rescoring CPU/wall seconds and additionally evaluate a **compute-matched ordinary baseline (`D4_compute_matched`)** when mining overhead is non-negligible.

## 4. Calibration, Threshold Freezing & Prospective Promotion Criteria

1. Post-hoc 1-parameter temperature scaling $T > 0$ is fit strictly on `dev` span observations minimizing negative log-likelihood.
2. Operating threshold $\tau^*$ is chosen strictly on `dev` maximizing `PERSON` exact $F_5$ subject to `PERSON` precision $\ge 0.85$ and non-PII token mask rate $\le 0.02$. Both calibrated operating points and **matched-precision / matched-recall** points are reported on locked test.
3. **Frozen Prospective Engineering Targets (not adjusted on test):**
   - Contextual test `PERSON` exact recall $\ge 95\%$ and exact precision $\ge 90\%$
   - Anti-overmasking collateral guard: non-PII token mask rate $\le 1.5\%$ and planted distractor FP rate $\le 5\%$
   - RB-WORLD-001 distinct-original-name survival $\le 5\%$ (down from D0's 83.6%)
   - Downstream workflow integrity (fixed `entity_aware` resolver): **0** reward disagreements on RB-WORLD-001 (0/900) and Contextual test
   - Post-calibration span ECE $\le 0.08$

## 5. Non-Claims & Compute Boundaries

- Lower observed identifier survival or higher span recall is **not** a formal differential-privacy guarantee, compliance certification, or proof of anonymity.
- Google Colab required interactive Google Account sign-in (`AUTH_REQUIRED`), which is unavailable in this remote sandbox; per compute policy, GPU expenditure is **0.00 accelerator-hours (\$0.00)** and all actual experiments run reproducibly on CPU, accompanied by a self-contained Colab GPU/CPU notebook (`notebooks/rb_detect_002_colab.ipynb`).

## 6. Execution Amendment (Pre-Test Compute Adaptation)

Prior to full training and before any locked test evaluation, CPU hardware profiling on the 2-core Intel Xeon sandbox established two efficiency optimizations that were frozen in [`configs/rb-detect-002.json`](../configs/rb-detect-002.json) and recorded identically in the private sealed detector configuration (see [`configs/rb-detect-002.json`](../configs/rb-detect-002.json)):

1. **Frozen static embeddings + length-bucketed batching (`batch_size=8`, `max_length=160`, `doc_stride=40`):** Freezing the 128k SentencePiece token embedding matrix while training all 12 transformer blocks (`21.3M` trainable parameters) and the token-classification head (`5x` head LR multiplier) reduced CPU step latency ~4x and caused `microsoft/deberta-v3-xsmall` (MIT) to outperform `distilbert/distilbert-base-cased` (Apache-2.0) on both speed and dev quality.
2. **Matched-step and compute-matched budgets:** `D4_finetuned_encoder` ran **240 uniform gradient steps** (`1,920` example draws, `129,876` tokens); `D5_disagreement_curriculum` ran **60 uniform warmup steps + 180 curriculum-weighted steps = 240 matched gradient steps** (`1,920` draws, `135,831` tokens); and `D4_compute_matched` continued ordinary uniform training for **+180 additional steps (420 total steps, `229,858` tokens)** to match `D5`'s total CPU time including `722.6s` of training-only mining and rescoring overhead.
3. **Matched external evaluation panel:** Because `D3_gliner_multi_pii` runs at `1.2 docs/s` on CPU (~35 minutes for 2,509 docs), all eight detectors were evaluated identically on a deterministic 600-doc stratified Privacy-Bench locked test panel (`privacy_bench_test_panel`, 300 docs per held-out export), while all seven CPU-viable detectors (`D0`, `D1`, `D2`, `D3_gliner_pii_edge`, `D4`, `D5`, `D4_compute_matched`) were additionally evaluated across the entire 2,509-doc locked test corpus (`privacy_bench_test_full`).

