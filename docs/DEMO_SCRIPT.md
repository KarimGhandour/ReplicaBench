# Three-minute technical demonstration

From a checkout of `KarimGhandour/ReplicaBench`, run the walkthrough with Python 3.10 or later.

```sh
PYTHONPATH=src python3 scripts/demo_walkthrough.py
```

The walkthrough verifies the SHA-256 checksums of the public aggregate derivatives under `results/public/`, runs the live `replicabench.demo` fixture, and displays recorded metrics across all three commissions. It needs no external packages, models, dataset downloads, or network access. Open the standalone [public research preview](../results/public/research_preview.html) in a local browser tab. [Verification and reproduction instructions](REPRODUCTION.md)

## 0:00–0:40 · A passing reward can conceal the wrong action

Point to the V1 merge-fault rows. **300/300** valid traces received reward, while **272/300** made the semantically correct update. The independent audit found **28/300** wrong-entity mutations. Separately, **5/600** traces that failed on the source received reward after transformation. Those are different denominators. [V1 public aggregate summary](../results/public/rb-world-001/summary.json)

> "If the transformation rebinds an entity and the verifier follows that binding, a passing reward can certify an update to the wrong CRM record. That's a data quality problem for agent evaluation and a label quality problem for reinforcement learning. We independently audit the target and the final state."

## 0:40–1:40 · Relational context and abstention

Point to the shared inbox case. Exact matching and Splink both received reward for a wrong-entity update. L5 resolved that case to the intended entity. V1 source routing could normalize plus-addressed emails. The V2 audit found **16.7% direct CRM addresses** among task entries across its splits. Direct equality is a narrower condition than source routability. Private sealed PAIEC ledger (archived privately) · [Resolver input audit](../results/public/rb-world-002/leakage_audit.json)

> "On 240 resolvable held-out tasks, L5 achieved 96.67% at the risk-guarded operating point on the primary seed, while relational logistic regression achieved 95.83%. Across three training seeds, L5 averaged 95.69% with a sample standard deviation of 1.05 percentage points. On the primary seed, L5 safely abstained on all 48 deliberately unresolvable tasks. We observed zero wrong-entity valid mutations among 288 tasks on that seed and two on another."

In the dashboard, show L5's lower Brier score (**0.0290** vs **0.0395**) and lower area under the risk–coverage curve (**0.0047** vs **0.0057**) compared with relational logistic regression. At `cov_85`, L5 and the lexical MLP achieved **96.25%** and **84.17%** resolvable success at similar realized non-CRM test coverage (**83.75%** and **83.30%**). Relational logistic regression achieved **82.50%** resolvable success at **77.91%** realized coverage under the same calibration target. [V2 public aggregate summary](../results/public/rb-world-002/summary.json) · [Calibration report](../results/public/rb-world-002/calibration_report.json)

## 1:40–2:35 · Contextual detection and the original workflow bridge

Show the **600-document** Tonic Privacy-Bench synthetic panel. D4 achieved **86.13%** exact PERSON F1 at **11.3 documents/s** on the measured CPU configuration. GLiNER Multi-PII achieved **72.55%** at **1.2 documents/s** on the same panel and configuration. [Detector public aggregate summary](../results/public/rb-detect-002/summary.json)

> "We also tested the detector with the original V1 resolver. Known fictional names surviving transformation dropped from 794/950 to 0/950, with 300/300 valid workflows and 0/900 reward disagreements. The unresolved-identity gate still blocked all 30 worlds, and no detector met every prospective target. The neural V2 resolver was evaluated separately."

The name count is an observed result of a finite scan. Formal privacy guarantees and customer-workspace performance are outside the measured scope. [Detector workflow bridge](../results/public/rb-detect-002/downstream_workflow.json) · [Detector report](RB_DETECT_002_REPORT.md)

## 2:35–3:00 · Evidence and the review boundary

Show the public derivative SHA-256 verification lines and cross-referenced private sealed manifest digests. Explain that `results/public/` contains public aggregate derivatives distinct from the private sealed runs. [Public derivatives manifest](../results/public/PUBLIC_DERIVATIVES_MANIFEST.json) · [Public preview](../results/public/research_preview.html) · [Reproduction](REPRODUCTION.md)
