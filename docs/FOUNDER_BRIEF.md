# ReplicaBench Worlds · Founder and CTO brief

**Can an enterprise replica preserve what an agent should do and what its
grader should reward?** A wrong customer can look valid to an operational
grader when the replica itself mislinks the task. In RB-WORLD-001, 28 valid
reference traces changed the wrong account and still received reward after
an injected merge. This is the kind of failure an aggregate reward metric can
miss when used to accept a benchmark or supervise a policy.
[Reward-integrity results](RESULTS.md)

## What the preview measures

- **Executable workflow integrity.** In V1, controlled consistent replacement
  retained 300/300 valid workflows, and per-file pseudonymization retained
  0/300. Exact CRM emails appeared on 139/300 task entries. Source-provider
  alias normalization made all 300 routable. This exposed a shortcut that
  V2 was designed to challenge. [V1 and V2 audit](RELEASE_WORLD002_AUDIT.md)
- **Relational identity and selective risk.** On V2's held-out 24 worlds,
  L5 succeeded on 232/240 resolvable workflows (**96.67%**) on the primary
  seed and averaged **95.69% ± 1.05 percentage points** across three training
  seeds. Relational logistic regression reached **95.83%** under the
  risk-guarded operating point. L5 showed lower candidate Brier error
  (**0.0290 vs. 0.0395**), and against the lexical MLP it reached **96.25%
  vs. 84.17%** success at near-equal held-out coverage (**83.75% vs. 83.30%**).
  The primary seed abstained on **48/48** unresolvable tasks and recorded
  **0/288** wrong-entity writes. Another seed recorded two wrong writes.
  The strict all-or-nothing gate blocked all 24 L5 worlds.
  [Relational study and audit](RESULTS_V2.md)
- **Contextual sensitive-entity detection.** D4 reached **86.13%** exact
  PERSON F1 on a held-out 600-document panel from the synthetic
  Privacy-Bench dataset, versus **72.55%** for GLiNER Multi-PII. Measured
  throughput in that comparison was **11.3 vs. 1.2 docs/s**. With V1's
  resolver held fixed, D4 reduced known fictional name survival from
  **794/950 to 0/950** while retaining **300/300** valid completions and
  **0/900** reward disagreements. The external panel still had **20/188**
  surviving known names, and no detector met every prospective target.
  [Detector study and audit](RELEASE_DETECT002_AUDIT.md)

## What an engineering reviewer can inspect

This public release contains executable environments, public aggregate derivatives (`results/public/`),, independent semantic
grading, calibration and error ledgers, CPU resource records, and separate
checksums for each completed run. The demo verifies existing evidence and
shows the difference between a rewarded action and a correct one.
[Three-minute demo](DEMO_SCRIPT.md) · [Verification and reproduction](REPRODUCTION.md)

The evidence supports controlled review of benchmark integrity. A joint
detector-plus-V2 test, training transfer to learned policies, formal privacy
guarantees, and validation in customer environments remain unmeasured.
External aggregate previews are also provided in [`results/public/research_preview.html`](../results/public/research_preview.html).
[Publication safety](PUBLICATION_SAFETY.md) · [Attribution & notices](../NOTICE.md)

Independent project by Karim Ghandour, developed with AI-assisted engineering
using OpenAI Codex and Gemini / Antigravity. No affiliation with Secludy AI.
