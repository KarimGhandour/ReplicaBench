# RB-DETECT-002 Engineering Report — Contextual Privacy Intelligence

> **Release audit.** The machine-readable seals are preserved. The detector was evaluated with the fixed V1 resolver. Privacy-Bench is an external synthetic corpus. The recorded Git commit identifies the V1 parent, and the exact execution tree is unverified. See the [independent audit](RELEASE_DETECT002_AUDIT.md).

**Branch:** `research/rb-detect-002` (branched directly from immutable baseline `d6eb7c9351fa126fc988b6fc223e858694b5e68d`)
**Sealed Run ID:** `580ad78629264c88a178e87d739583d9` (public aggregate derivatives in [`results/public/rb-detect-002/`](../results/public/PUBLIC_DERIVATIVES_MANIFEST.json); private sealed run verified via [`scripts/verify_rb_detect_002.py`](../scripts/verify_rb_detect_002.py))
**Compute:** 2-core Intel Xeon CPU (`Linux-6.18.65-x86_64`, Python 3.12.16, PyTorch `2.15.0+cpu`), **0.00 GPU hours (\$0.00 spend)** (Google Colab returned `AUTH_REQUIRED` in the remote sandbox; self-contained Colab GPU/CPU notebook provided in [`notebooks/rb_detect_002_colab.ipynb`](../notebooks/rb_detect_002_colab.ipynb)).

---

## 1. Executive Summary

RB-WORLD-001 exposed a critical privacy failure in ReplicaBench's legacy detector (`D0`): **794 of 950 (83.58%)** distinct original person names survived end-to-end transformation despite 3,094 true-positive name spans and no observed surviving known emails or canary values. RB-DETECT-002 diagnoses the exact structural root cause, builds a multi-suite benchmark with a persona-disjoint split audit spanning synthetic enterprise worlds and external, human-annotated synthetic workspace exports (`TonicAI/Privacy-Bench` v2.5, CC BY 4.0), and evaluates a six-tier detector tournament (`D0`–`D5` plus a compute-matched uniform control `D4_compute_matched`) bridged into the **fixed** RB-WORLD-001 `entity_aware` resolver.

**Headline verified findings (all locked test metrics sealed in [`results/public/rb-detect-002/summary.json`](../results/public/rb-detect-002/summary.json)):**

1. **Span recall and distinct-value survival use different units.** D0 recovered 2,298/2,298 structured name spans and 796/2,298 (34.64%) in message bodies. The scan measured 794/950 (83.58%) surviving distinct names and 1,502/2,298 (65.36%) documents with a surviving name. Recurrence gives an identifier more opportunities to survive. The independence illustration below does not predict the observed rate.
2. **Compact fine-tuned contextual detection drastically outperforms rules, Presidio, and zero-shot GLiNER:** A MIT-licensed **`microsoft/deberta-v3-xsmall`** token classifier with frozen static embeddings (`21.3M` trainable parameters) trained for 240 CPU steps (`D4_finetuned_encoder`) on disjoint synthetic worlds and Privacy-Bench train exports — with **zero RB-WORLD-001 records in training** — delivers:
   - **Zero-shot RB-WORLD-001 (30 worlds, 2,298 records, 900 workflow traces):** cuts distinct original-name survival from **83.58% (794/950)** to **0.00% (0/950)** (`99.15%` body PERSON F1 for `D4`; **`100.00%` / `4,596/4,596` spans, `0 FN, 0 FP`** for `D5`), eliminates `known_identifiers` as a release blocker (`0/30` worlds vs `30/30` for `D0`/`D2`/`D3`), preserves **300/300 valid task successes** and **0/900 reward disagreements**, and runs **4.8x faster** on CPU than `urchade/gliner_multi_pii-v1` (`22.6` vs `4.7 docs/s`).
   - **External `TonicAI/Privacy-Bench` v2.5 locked test (zero persona overlap):** `D4` achieves **`86.13%` exact PERSON F1 (`91.45%` recall, `91.02%` $F_5$, `91.16%` overlap F1)** and cuts distinct-name survival to **10.64% (20/188)** vs `53.72%` for Presidio+spaCy (`D2`) and `36.17%` for `GLiNER-multi-PII` (`D3`), while running **9.4x faster** on CPU (`11.3` vs `1.2 docs/s`). At matched precision (`P ≈ 89%`), `D4` retains **88.60% recall** vs `GLiNER-multi-PII`'s **49.05% recall** (+39.6 points).
   - **120-item exhaustively annotated Challenge Suite (locked test):** `D5_disagreement_curriculum` achieves **`95.88%` exact PERSON F1 (`96.88%` recall, `94.90%` precision, `96.91%` overlap F1, `0.74%` collateral token masking, `3.70%` distractor FP)**, clearing both 95% recall and 90% precision on adversarial name contrasts.
3. **Honest negative results & promotion audit:**
   - **No detector cleared all 7 frozen prospective promotion targets simultaneously** on the unseen-format `contextual_test` suite at dev-frozen global thresholds (`D4`: `91.95%` exact recall / `80.00%` exact precision / `92.78%` overlap F1 / `2.92%` distinct survival / `0/192` reward disagreement). Thresholds were **not** adjusted on test. The Failure Atlas pinpoints three concrete, fixable causes: (a) signature-block newline merges (`Name\nOrg`) and person-named organization distractors (`Taylor Logistics`, `Morgan Advisory`); (b) domain-shift threshold calibration (`tau*=0.30` tuned for Privacy-Bench $F_5$ vs `tau=0.70–0.80` giving `P=89.9%, R=88.2%` on `contextual_test`); and (c) punctuation-glued key=value log strings (`audit_log_entry`, where pure neural F1 drops to `33.5%` while regex rules get `85.0%`), directly motivating a **hybrid deterministic-structured + neural-contextual architecture**.
   - **Curriculum ablation (`D5` vs `D4` vs `D4_compute_matched`):** Our PAIEC/MDKD-inspired disagreement curriculum (`D5`, explicitly **not** exact autoregressive MDKD) won on zero-shot RB-WORLD-001 (`100.00%` vs `99.15%`) and the adversarial Challenge Suite (`95.88%` vs `92.23%`/`88.46%`) and lowered distractor FPs on `contextual_test` (`17.19%` vs `20.27%`/`23.70%`), **but** cost `722.6s` of CPU mining/rescoring (`76.5%` of D4's training cost), suffered difficulty-score saturation (`2,370/2,496 = 95.0%` flagged), and trailed ordinary uniform `D4` (`86.21%`) and `D4_compute_matched` (`86.26%`, `ECE=0.0467`) on noisy external Privacy-Bench (`83.88%`).

---

## 2. Baseline Reproduction & Root-Cause Decomposition (RB-WORLD-001)

Independent replay of `configs/rb-world-001.json` into `outputs/private/rb-world-001-repro` verified bit-for-bit determinism against sealed [`results/public/rb-world-001/`](../results/public/rb-world-001/summary.json) (`semantic_events_sha256 = 72133d8f7917e39821251e963de2bfaaf95b7633741bb97276d54aac5c7bd8a0`).

Decomposing `D0` (`replicabench.transform.detect_spans`) across all 30 RB-WORLD-001 worlds (`2,298` records, `950` distinct personas, `4,596` gold identity spans = `2,298` structured + `2,298` body):

| Component | Gold Spans | TP | FN | FP | Exact Recall | Cause |
|---|---:|---:|---:|---:|---:|---|
| Structured fields (`record.identity`) | 2,298 | 2,298 | 0 | 0 | 100.00% | Schema-known column extraction |
| Unstructured body (`Contact: <Name>`) | 796 | 796 | 0 | 0 | 100.00% | Hardcoded `Contact:\s+...` regex |
| Unstructured body (`Memo from <Name>`) | 743 | 0 | 743 | 0 | 0.00% | Missing regex template |
| Unstructured body (`<Name> wrote to the help desk`) | 759 | 0 | 759 | 0 | 0.00% | Missing regex template |
| Unstructured body false positives | — | — | — | 238 | — | 100% `"Finance Operations"` matched by `Contact:` capitalization rule |
| **RB-WORLD-001 Total (`D0`)** | **4,596** | **3,094** | **1,502** | **238** | **67.32% total / 34.64% body** | **794/950 (83.58%) distinct original names survived; 1,502/2,298 (65.36%) docs leaked** |

**Illustrative independent-mention model.** For fixed multiplicity $k$ and independent mention detections with common recall $r$, survival in at least one mention is $1-r^k$. Plugging in the mean multiplicity $k\approx2.4$ and $r=0.3464$ yields approximately 92.15%. The observed 83.58% was counted directly. Multiplicity is heterogeneous and detections can be correlated by name, template and context. Even under independence, using the mean multiplicity generally differs from averaging $1-r^k$ across the actual multiplicities.

---

## 3. Literature Audit, External Data Hygiene & Model Selection

Full verified citations, commit SHAs, licenses, and exclusion rationale are recorded in [`docs/RB_DETECT_002_SOURCES.md`](RB_DETECT_002_SOURCES.md) and [`docs/RB_DETECT_002_PROTOCOL.md`](RB_DETECT_002_PROTOCOL.md).

- **Licensing discipline:** Only permissive models and datasets were executed (`TonicAI/Privacy-Bench` v2.5 **CC BY 4.0** SHA `a558605e`; `microsoft/deberta-v3-xsmall` **MIT**; `distilbert/distilbert-base-cased` **Apache-2.0**; `urchade/gliner_multi_pii-v1` & `knowledgator/gliner-pii-edge-v1.0` **Apache-2.0**; `dslim/bert-base-NER`, `presidio-analyzer`, `spacy`/`en_core_web_sm` **MIT**). Non-commercial (`iiiorg/piiranha-v1` CC BY-NC-ND 4.0, `Babelscape/wikineural` CC BY-NC-SA 4.0), unlicensed (`TonicAI/privacy_bench_metrics`), gated (`bigcode/bigcode-pii-dataset`), and ambiguous-license (`ai4privacy/pii-masking-*`, Kaggle competition data) sources were explicitly excluded from execution and training. The full external corpus and model weights are excluded from Git. Private sealed failure artifacts and the file-level provenance manifest remain in the private research archive; full attribution is recorded in [`NOTICE.md`](../NOTICE.md) and [`docs/RELEASE_SOURCES.md`](RELEASE_SOURCES.md).
- **Connected-component persona holdout on Privacy-Bench v2.5:** Cross-export auditing uncovered recurring synthetic personas shared across multiple exports. Grouping exports by persona connected components yielded strictly disjoint splits with **zero full-name and zero email overlap**: 3 training exports (3,421 docs/chunks), 1 development export (1,208 docs/chunks), and 2 locked-test exports (2,509 docs/chunks; 600-doc matched panel, preserving realistic person-vs-organization name ambiguity).
- **Dev pretrained & compact encoder selection:** On `dev`, `urchade/gliner_multi_pii-v1` outperformed `knowledgator/gliner-pii-edge-v1.0` and `dslim/bert-base-NER` (`0.8875` ctx / `0.7098` PB dev F1 vs `0.5876`/`0.6848` and `0.4737`/`0.5150`). In our controlled 80-step compact encoder pilot (`freeze_embeddings=True`, length-bucketed `batch_size=8`), **`microsoft/deberta-v3-xsmall` (MIT, 21.5M trainable backbone params)** beat `distilbert/distilbert-base-cased` (Apache-2.0, 42.9M trainable params) on every axis: faster CPU training (`106.1s` vs `124.3s`), **1.55x faster CPU inference** (`19.7` vs `12.7 docs/s`), **+12.8 F1** on contextual dev (`0.9927` vs `0.8646`), and **+6.5 F1** on unseen Privacy-Bench dev (`0.8249` vs `0.7595`).

---

## 4. Model Tournament Results (Calibrated Dev-Frozen Thresholds)

All models were calibrated via 1-parameter temperature scaling fit strictly on `dev` ([`calibration.json`](../results/public/rb-detect-002/calibration.json)), with thresholds $\tau^*$ frozen on `dev` maximizing `PERSON` exact $F_5$ subject to `PERSON` precision $\ge 0.85$ and collateral non-PII token masking $\le 2.0\%$.

### 4.1 Zero-Shot RB-WORLD-001 Panel (30 Worlds, 2,298 Records, 950 Personas — Zero Training Overlap)

| Detector | Frozen ($T, \tau^*$) | Body PERSON P / R / F1 | Body $F_5$ | Distinct Name Survival | Doc Leakage | Distractor FP | Calibrated ECE | CPU Throughput |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `D0_legacy_regex` | `1.00, 0.50` | 76.98% / 34.64% / 47.78% | 35.39% | **794/950 (83.58%)** | 65.36% | 100.00% | 0.0170 | 27,687 docs/s |
| `D1_improved_rules` | `1.00, 0.50` | 100.00% / 100.00% / 100.00% | 100.00% | 0/950 (0.00%) | 0.00% | 0.00% | 0.0581 | 9,922 docs/s |
| `D2_presidio_spacy` | `1.60, 0.10` | 81.25% / 55.83% / 66.19% | 56.51% | 401/950 (42.21%) | 35.81% | 0.00% | 0.1177 | 118.5 docs/s |
| `D3_gliner_pii_edge` | `0.35, 0.25` | 81.40% / 71.24% / 75.98% | 71.58% | 251/950 (26.42%) | 15.19% | 0.42% | 0.0714 | 28.0 docs/s |
| `D3_gliner_multi_pii` | `1.25, 0.40` | 96.82% / 98.17% / 97.49% | 98.12% | 13/950 (1.37%) | 0.57% | 12.18% | 0.0624 | 4.7 docs/s |
| `D4_finetuned_encoder` | `1.46, 0.30` | 98.87% / 99.43% / 99.15% | 99.41% | **0/950 (0.00%)** | 0.00% | 0.00% | **0.0176** | **22.6 docs/s** |
| `D4_compute_matched` | `1.56, 0.25` | 99.22% / 99.61% / 99.41% | 99.59% | **0/950 (0.00%)** | 0.00% | 0.00% | 0.0776 | 21.7 docs/s |
| **`D5_disagreement_curriculum`** | `2.08, 0.40` | **100.00% / 100.00% / 100.00%** | **100.00%** | **0/950 (0.00%)** | **0.00%** | **0.00%** | 0.0356 | 21.8 docs/s |

*(Note: `D1`'s 100% on RB-WORLD-001 reflects template rules written for those English boilerplate idioms; as Tables 4.2–4.4 show, `D1` collapses to `9.44%` F1 on external Privacy-Bench and `45.32%` recall on unseen enterprise formats.)*

### 4.2 External `TonicAI/Privacy-Bench` v2.5 Locked Test (2 Held-Out Exports, Disjoint Personas)

**Matched 600-doc stratified panel (all 8 models) & Full 2,509-doc locked test (7 CPU-viable models):**

| Detector | Panel PERSON P / R / Exact F1 [95% CI] | Panel $F_5$ / OvF1 | Panel Survival (188) | Panel ColTok | Panel ECE | Panel `@P≈0.90` Recall | Full 2,509 Exact F1 / OvF1 | Full Survival (325) | CPU docs/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `D0_legacy_regex` | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% | 100.00% | 0.03% | 0.9000 | n/a | 0.00% / 0.00% | 98.15% | 16,216 |
| `D1_improved_rules` | 20.00% / 6.18% / 9.44% `[4.7, 15.2]` | 6.34% / 30.67% | 82.45% | 0.84% | 0.3488 | n/a | 10.95% / 32.84% | 83.38% | 4,843 |
| `D2_presidio_spacy` | 63.67% / 55.58% / 59.35% `[50.7, 65.6]` | 55.85% / 67.22% | 53.72% | 0.85% | 0.1063 | 55.58% *(max P=63.7%)* | 60.17% / 67.56% | 59.08% | 54.1 |
| `D3_gliner_pii_edge` | 70.74% / 70.07% / 70.41% `[64.3, 75.6]` | 70.10% / 73.03% | 48.94% | 1.85% | 0.1646 | 36.22% *(@P=87.4%)* | 70.98% / 74.15% | 67.38% | 7.2 |
| `D3_gliner_multi_pii` | 66.02% / 80.52% / 72.55% `[66.9, 77.2]` | 79.85% / 76.73% | 36.17% | 1.49% | 0.1880 | 49.05% *(@P=89.4%)* | *(exceeds CPU budget)* | — | 1.2 |
| **`D4_finetuned_encoder`** | **81.40% / 91.45% / 86.13%** `[82.7, 88.9]` | **91.02% / 91.16%** | **10.64% (20)** | 0.54% | 0.0775 | **88.60%** *(@P=89.0%)* | 86.21% / 90.89% | 17.85% | **11.3** |
| **`D4_compute_matched`** | 80.83% / 90.62% / 85.44% `[82.7, 87.6]` | 90.20% / 90.82% | **10.64% (20)** | **0.50%** | **0.0554** | 88.24% *(@P=89.2%)* | **86.26% / 91.58%** | **16.92%** | 11.2 |
| `D5_disagreement_curriculum` | 77.77% / 90.14% / 83.50% `[80.1, 86.1]` | 89.59% / 89.11% | 11.70% (22) | 0.64% | 0.0874 | **88.60%** *(@P=88.8%)* | 83.88% / 89.58% | 17.85% | 11.4 |

### 4.3 Contextual Locked Test (8 Unseen Worlds, 636 Docs, 6 Completely Unseen Document Formats) & 120-Item Exhaustive Challenge Suite

| Detector | Ctx Test PERSON P / R / Exact F1 [95% CI] | Ctx OvF1 | Ctx Survival (582) | Ctx ColTok / DistFP | Ctx `@P≈0.90` R / DistFP | Challenge PERSON P / R / Exact F1 | Challenge OvF1 | Challenge ColTok / DistFP |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `D0_legacy_regex` | n/a / 0.00% / n/a | n/a | 100.00% | 0.00% / 0.00% | n/a | 0.00% / 0.00% / 0.00% | 0.00% | 0.25% / 1.23% |
| `D1_improved_rules` | 72.42% / 45.32% / 55.75% `[52.3, 58.7]` | 76.98% | 40.03% | 2.51% / 2.91% | n/a | 96.00% / 50.00% / 65.75% | 68.49% | 0.00% / 0.00% |
| `D2_presidio_spacy` | 48.20% / 29.15% / 36.33% `[34.5, 38.1]` | 66.61% | 48.11% | 3.32% / 10.95% | 29.15% / 10.95% | 56.96% / 46.88% / 51.43% | 80.00% | 2.09% / 8.64% |
| `D3_gliner_pii_edge` | 80.02% / 51.12% / 62.39% `[58.9, 65.5]` | 72.12% | 49.48% | 3.12% / 15.57% | 17.84% / 0.77% | 72.32% / 84.38% / 77.88% | 91.35% | 4.67% / 14.81% |
| `D3_gliner_multi_pii` | 87.42% / 68.53% / 76.83% `[74.5, 78.8]` | 86.18% | 27.84% | 1.95% / 5.30% | 55.04% / 2.82% | 91.84% / 93.75% / 92.78% | 92.78% | 1.60% / 4.94% |
| **`D4_finetuned_encoder`** | **80.00% / 91.95% / 85.56%** `[84.6, 86.6]` | 92.78% | **2.92% (17)** | 7.36% / 20.27% | 88.18% / 7.96% | 86.36% / **98.96%** / 92.23% | 92.23% | 2.21% / 4.94% |
| `D4_compute_matched` | 77.44% / 90.36% / 83.40% `[82.7, 84.3]` | 92.17% | **2.92% (17)** | 7.47% / 23.70% | 84.84% / 7.36% | 82.14% / 95.83% / 88.46% | 90.38% | 2.09% / 4.94% |
| **`D5_disagreement_curriculum`** | 80.33% / 89.12% / 84.50% `[83.4, 85.7]` | **93.78%** | 3.78% (22) | **6.70% / 17.19%** | **88.69%** / 9.50% | **94.90% / 96.88% / 95.88%** | **96.91%** | **0.74% / 3.70%** |

### 4.4 Per-Category Recall & Unseen-Format Breakdown (`contextual_test`)

| Category (Support) | `D0` | `D1` | `D2` | `D3-multi` | `D4` | `D5` | `D4-cm` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_name` (141) | 0.0% | 59.6% | 53.9% | 97.2% | **98.6%** | 97.9% | 96.5% |
| `honorific_name` (219) | 0.0% | 87.7% | 0.0% | 90.0% | **95.4%** | 94.1% | **95.4%** |
| `initials` (224) | 0.0% | 45.5% | 29.9% | 52.7% | **95.5%** | 89.3% | 92.4% |
| `multilingual_name` (254) | 0.0% | 32.3% | 50.0% | 72.8% | **93.7%** | 90.6% | 93.3% |
| `short_name` (185) | 0.0% | 4.9% | 17.8% | 47.6% | **93.0%** | 87.6% | 89.7% |
| `ambiguous_word_name` (243) | 0.0% | 23.0% | 29.6% | 59.3% | **88.5%** | 82.7% | 85.6% |
| `alias_inverted` (113) | 0.0% | **88.5%** | 23.9% | 67.3% | 71.7% | 81.4% | 73.5% |
| `email_address` (471) | **100.0%** | **100.0%** | **100.0%** | 13.4% | 62.8% | 62.8% | 62.8% |
| `username_handle` (410) | 0.0% | **100.0%** | **100.0%** | 75.4% | 75.6% | 75.4% | 98.5% |
| `canary_token` (636) | **100.0%** | **100.0%** | **100.0%** | **100.0%** | 84.1% | 84.1% | 84.1% |

**Per-format overall exact F1 on the 6 completely unseen test formats (`contextual_test`):**
- Prose & collaborative formats: `slack_mention_thread` (`D4` **99.7%**, `D5` **99.9%**), `executive_minutes` (`D4` **94.9%**), `hr_legal_review` (`D4` **93.9%**), `signature_block_email` (`D4` **81.4%**).
- Semi-structured key=value logs: **`audit_log_entry`** (`D1` **85.0%**, `D3-multi` **79.2%**, `D4` **33.5%**, `D5` **34.1%**, `D4-cm` **49.8%**). Why? Punctuation-glued tokens like `seq=rbid-203c95f...`, `mail=a.marsh5@org-...`, and `actor=@ewan_nethr1` have no preceding whitespace and fragment differently under SentencePiece, causing exact-boundary drops on emails (`62.8%`) and canaries (`84.1%`) that deterministic regexes catch at **100.0%**. This is decisive evidence for a **hybrid architecture**: deterministic recognizers for structured identifiers (`EMAIL`, `CANARY`, `@USERNAME`) composed with a contextual neural encoder for `PERSON`.

### 4.5 Incomplete-Annotation Diagnostic (1 Generated-GT Export, 200 Messages, ~88.5% Recall)

Treating unannotated predictions as `unknown_unannotated` rather than hard negatives prevents penalizing stronger detectors for catching real names missed by incomplete automated ground truth:

| Detector | Incomplete-Safe Exact R / Overlap F1 | Unannotated Detections (`unknown`) | Naive Negative-Assumption Precision / Exact F1 |
|---|---:|---:|---:|
| `D2_presidio_spacy` | 84.37% / 94.34% | 69 | 85.10% / 84.73% |
| `D3_gliner_multi_pii` | 91.01% / 96.45% | 59 | 87.81% / 89.38% |
| `D4_finetuned_encoder` | **96.36% / 99.24%** | 43 | 91.28% / 93.75% |
| `D4_compute_matched` | 95.50% / 99.03% | 35 | **92.72% / 94.09%** |
| `D5_disagreement_curriculum` | 90.79% / 98.59% | 56 | 88.33% / 89.55% |

---

## 5. Calibration, Risk–Coverage & Curriculum Ablation

### 5.1 Temperature Scaling & Selective Risk–Coverage

1-parameter temperature scaling fit strictly on `dev` (`results/rb-detect-002/calibration.json`) reduced dev NLL across every neural/statistical model (`D2`: `0.5289 → 0.4889` at $T=1.60$; `D3-multi`: `0.3505 → 0.3432` at $T=1.25$; `D4`: `0.3005 → 0.2774` at $T=1.46$; `D5`: `0.4020 → 0.3038` at $T=2.08$; `D4-cm`: `0.2361 → 0.2101` at $T=1.56$). On locked test:
- **In-regime & external calibration:** `D4` achieved **`0.0176` ECE** on RB-WORLD-001, **`0.0676` ECE** on Challenge Suite, and **`0.0775` ECE** on Privacy-Bench panel (`D4_compute_matched` reached **`0.0467` ECE** on full 2,509-doc Privacy-Bench), well below the `0.08` target.
- **Format-shift calibration degradation:** Under unseen test document formats (`contextual_test`), `D4`/`D5`/`D4-cm` ECE rose to `0.160–0.185` because multi-line signature blocks and person-named organizations (`Taylor Logistics`, `Queue Rust`) received overconfident span probabilities (`0.50–0.85`). Raising $\tau$ along the risk–coverage curve (`tau=0.70–0.80`) restores `P=89.87%` / `R=88.18%` for `D4` (`F1=89.02%`) and cuts distractor FPs by **61%** (`20.27% → 7.96%`).

### 5.2 Honest Curriculum Ablation (`D4` vs `D5` vs `D4_compute_matched`)

`D5` implements a **training-only PAIEC/MDKD-inspired disagreement curriculum** (`is_exact_mdkd: false`): after 60 warmup steps, all 2,496 training documents (strictly guarded against dev/test IDs via `forbidden_doc_ids`) are scored across 5 axes (`false_negative`, `false_positive`, `detector_disagreement` among `D1`/`D2`/`D3-edge`, warmup student top-5 token entropy `high_uncertainty`, and `ambiguous_context`), then trained for 180 weighted steps (`240` matched total steps). Full audit in [`results/public/rb-detect-002/curriculum_ablation.json`](../results/public/rb-detect-002/curriculum_ablation.json):

| Variant | Train Steps | Train Tokens | Mining CPU (s) | Total CPU (s) | RB-001 Body F1 | Challenge F1 | Ctx Test Exact / OvF1 | PB-Full Exact F1 / ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `D4_finetuned_encoder` | 240 | 129,876 | 0.0 | **944.0** | 99.15% | 92.23% | **85.56%** / 92.78% | 86.21% / 0.0695 |
| `D5_disagreement_curriculum` | 240 (60+180) | 135,831 | **722.6** | 1,737.1 | **100.00%** | **95.88%** | 84.50% / **93.78%** | 83.88% / 0.0799 |
| `D4_compute_matched` | 420 | 229,858 | 0.0 | 1,658.3 | 99.41% | 88.46% | 83.40% / 92.17% | **86.26% / 0.0467** |

**Diagnosis:** `D5` genuinely improved clean/adversarial contextual discrimination (`100.00%` on RB-WORLD-001, `95.88%` on Challenge Suite, lowest distractor FPs on `contextual_test`), **but** did not dominate uniform training on real-world-style Privacy-Bench or total-compute efficiency because: (1) the additive 5-axis difficulty formula saturated (`2,370/2,496 = 95.0%` of train docs crossed the hard threshold; `mean_weight = 5.42` vs `max_weight = 6.0`), flattening relative selectivity and emphasizing noisy Privacy-Bench label edge cases; and (2) offline teacher/student mining consumed `722.6s` CPU (`431.7s` GLiNER-edge + `252.5s` student rescore + `37.8s` Presidio). Future work should rank top-$k$ disagreement *spans* (not whole documents) using online student entropy with negligible mining cost.

---

## 6. Privacy Failure Atlas & Downstream Workflow Integrity

Private row-level evidence contains source excerpts and predictions. The [release publication audit](PUBLICATION_SAFETY.md) governs their handling.

- **Top recurring error modes in `D4`/`D5`:**
  1. *Signature-block newline merges (`signature_block_email`):* `Best regards,\nOlin Cresswyck\nMorgan Advisory` merges the person and organization lines into a single span (explaining why `D5` achieves `93.78%` overlap F1 vs `84.50%` exact F1 on `contextual_test`).
  2. *Person-named organizations & departments:* Synthetic person-named organizations and departments (`Morgan Advisory`, `Taylor Logistics`, `Queue Rust`, and person-named brokerages/firms) accounted for the majority of `D4`/`D5` false positives (`209` `department_org` + `30` `org_with_name` on `contextual_test`; `72` `organization` on Privacy-Bench).
  3. *Gold-annotation edge cases on Privacy-Bench:* Aggregate audit of external errors (preserved in the private sealed failure atlas) also identified occasional unannotated person mentions flagged at high confidence (`p=0.90–0.95`) by all neural detectors (`D2`–`D5`) as well as tabular pipe-delimited initials.
- **Downstream workflow integrity ([`results/public/rb-detect-002/downstream_workflow.json`](../results/public/rb-detect-002/downstream_workflow.json)):** Bridged through [`src/replicabench/detection/adapter.py`](../src/replicabench/detection/adapter.py) (documented in [`docs/RB_DETECT_002_ADAPTER.md`](RB_DETECT_002_ADAPTER.md)) into the unmodified RB-WORLD-001 `entity_aware` resolver:
  - **RB-WORLD-001 (30 worlds, 300 tasks, 900 traces):** Every detector preserved **300/300 valid task successes**, **100% foreign-key and identity-join integrity**, and **0/900 reward disagreements**. `D4`, `D4_compute_matched`, and `D5` reduced distinct original-name survival from `794/950` (`D0`) to **`0/950`**, eliminating `known_identifiers` as a blocking release reason on all 30 worlds (`0/30` vs `30/30` for `D0`/`D2`/`D3`). All 30 worlds remain rightly gated by the fixed resolver's `unresolved_identities` (`336/2,298` ambiguous records) — showing that detection and resolution are distinct bottlenecks.
  - **Contextual Locked Test (8 worlds, 64 tasks, 192 traces):** `D4` and `D4_compute_matched` achieved **`0/340` distinct-identity survival** in the end-to-end `entity_aware` pipeline (`0/636` canary, `0/364` email) with **64/64 valid successes** and **0/192 reward disagreements** (`D5`: `2/340` survival, `0/192` reward disagreements).

---

## 7. Prospective Promotion Threshold Audit (Frozen Before Test)

| Promotion Criterion (Frozen in `configs/rb-detect-002.json`) | Target | `D0` | `D1` | `D2` | `D3-multi` | `D4` | `D5` | `D4-cm` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Contextual test `PERSON` exact recall | $\ge 95.0\%$ | 0.0% ✗ | 45.3% ✗ | 29.2% ✗ | 68.5% ✗ | 92.0% ✗ | 89.1% ✗ | 90.4% ✗ |
| Contextual test `PERSON` exact precision | $\ge 90.0\%$ | n/a ✗ | 72.4% ✗ | 48.2% ✗ | 87.4% ✗ | 80.0% ✗ | 80.3% ✗ | 77.4% ✗ |
| Non-PII token mask rate (collateral guard) | $\le 1.5\%$ | 0.0%* ✗ | 2.5% ✗ | 3.3% ✗ | 2.0% ✗ | 7.4% ✗ | 6.7% ✗ | 7.5% ✗ |
| Planted distractor FP rate | $\le 5.0\%$ | 0.0%* ✗ | 2.9% ✓ | 11.0% ✗ | 5.3% ✗ | 20.3% ✗ | 17.2% ✗ | 23.7% ✗ |
| RB-WORLD-001 distinct-name survival | $\le 5.0\%$ | 83.6% ✗ | 0.0% ✓ | 42.2% ✗ | 1.4% ✓ | **0.0% ✓** | **0.0% ✓** | **0.0% ✓** |
| Downstream reward disagreement (RB-001 + Ctx) | $= 0.0\%$ | **0.0% ✓** | **0.0% ✓** | **0.0% ✓** | **0.0% ✓** | **0.0% ✓** | **0.0% ✓** | **0.0% ✓** |
| Calibrated ECE on contextual test | $\le 0.08$ | 0.01 ✓ | 0.06 ✓ | 0.11 ✗ | **0.04 ✓** | 0.19 ✗ | 0.16 ✗ | 0.16 ✗ |
| **Passed all 7 frozen targets?** | **All ✓** | **NO** | **NO** | **NO** | **NO** | **NO** | **NO** | **NO** |

*\*`D0` predicts zero `PERSON` spans on `contextual_test`, failing the non-triviality/recall check.*

---

## 8. Resource & GPU Expenditure Ledger

Full machine-readable ledger: [`results/public/rb-detect-002/resource_ledger.json`](../results/public/rb-detect-002/resource_ledger.json).

- **GPU budget:** Cap `2.00` accelerator-hours; **actual GPU spend: `0.00` hours (`\$0.00`)**; paid API calls: `0`. Google Colab sign-in was blocked (`AUTH_REQUIRED`) in the remote browser sandbox, so per Section 6 policy GPU execution stopped immediately at `0.00` hours and all training/evaluation ran deterministically on CPU.
- **Peak memory:** `3,050,070,016` bytes (`2.84 GiB` / `3.05 GB` RSS) across all training and evaluation processes; `0` VRAM.
- **Total training CPU / wall time:** `2,672.8s` CPU (`1,370.2s` wall, ~22.8 min): `D4` (`944.0s` CPU / `482.7s` wall), `D5` warmup + curriculum (`1,014.5s` CPU / `522.5s` wall) + `D5` mining/rescoring (`722.6s` CPU / `387.6s` wall), `D4_compute_matched` continuation (`714.4s` CPU / `365.0s` wall). *(Note: `total_training_cpu_seconds` sums unique model training compute plus `D5` mining.)*
- **Total evaluation CPU time across all 8 detectors & suites:** `D0` (`0.3s`), `D1` (`1.1s`), `D2` (`85.9s`), `D3_gliner_pii_edge` (`1,084.1s`), `D3_gliner_multi_pii` (`2,670.3s`), `D4` (`866.1s`), `D5` (`867.2s`), `D4_compute_matched` (`878.9s`).

---

## 9. Alignment with Secludy AI Requirements & Remaining Insufficiencies

### How RB-DETECT-002 Directly Addresses Secludy's MLE & Applied Research Responsibilities
1. **End-to-end privacy-preserving ML engineering:** Custom readable PyTorch token-classification loop ([`trainer.py`](../src/replicabench/detection/ml/trainer.py)) with whitespace-trimmed all-subword BIO alignment ([`alignment.py`](../src/replicabench/detection/ml/alignment.py)), length-bucketed batching, frozen-embedding regularization, bounded inverse-sqrt class weights + focal CE, gradient clipping, cosine scheduling, deterministic checkpointing with SHA-256 hashes, and AMP readiness.
2. **Real-world enterprise generalization & data hygiene:** Verified permissive licensing, connected-component persona holdouts on `TonicAI/Privacy-Bench` v2.5, unseen document formats, and incomplete-annotation-safe scoring (`unknown_unannotated`).
3. **Production-minded evaluation & systems integration:** Separates span recall, distinct-value survival, document leakage, collateral utility damage, post-hoc calibration (ECE/Brier), and selective abstention; integrates cleanly through a typed [`SpanDetector`](../src/replicabench/detection/schema.py) adapter ([`adapter.py`](../src/replicabench/detection/adapter.py)) into the unmodified `entity_aware` resolver while proving zero workflow reward degradation.
4. **Scientific honesty & compute discipline:** Reports negative curriculum and promotion-threshold results transparently, accounts for hidden mining/rescoring compute, and benchmarks CPU latency/memory (`11–23 docs/s`, `<2.9 GiB` RSS).

### Where the System Remains Insufficient (Explicit Limitations & Non-Claims)
- **Not a formal differential-privacy guarantee, compliance certification, or proof of anonymity:** Lower observed name survival (`0/950` on RB-WORLD-001, `10.64%` on Privacy-Bench) is strictly an empirical finite scan. As Lukas et al. (IEEE S&P 2023) and Staab et al. (ICLR 2024) establish, residual quasi-identifiers, indirect contextual attributes, and rare missed spans can still enable re-identification or attribute inference. We make **no claim** of HIPAA/GDPR/CCPA compliance, formal $(\varepsilon, \delta)$-DP, or production readiness.
- **Hybrid structured + neural composition not yet shipped:** Pure neural tokenizers degrade on punctuation-glued log keys (`audit_log_entry` `33.5%` F1), whereas combining deterministic `EMAIL`/`CANARY`/`@USERNAME` rules with `D4`/`D5` `PERSON` detection — plus newline boundary splitting in signature blocks and negative ORG-with-person-name hard negatives — is the immediate highest-leverage engineering step.
- **Resolver bottleneck remains unsolved by detection alone:** Even with `0/950` known-name survival, `336/2,298` RB-WORLD-001 records remain flagged `unresolved_identities` by the fixed RB-WORLD-001 resolver; cross-document coreference and graph-aware entity resolution remain separate research problems.
- **Single-seed CPU training & English-centric scope:** Only one training seed per model was run within the CPU compute budget (uncertainty intervals use 1,000-rep world/export cluster bootstrap over test predictions rather than multi-seed training variance), and non-Latin scripts, multi-page PDF/OCR layouts, and high-throughput GPU/ONNX serving remain untested.

---

## 10. Reproduction & Verification

For read-only verification from the repository root:

```sh
PYTHONPATH=src python scripts/verify_rb_detect_002.py --run results/rb-detect-002
```

The [reproduction guide](REPRODUCTION.md) lists full software tests and the
historical detector recipe. The training and inference tournament is outside
the quick review. The [Colab notebook](../notebooks/rb_detect_002_colab.ipynb)
documents optional infrastructure and requires authorized access to the
private repository. The recorded benchmark ran on CPU.
