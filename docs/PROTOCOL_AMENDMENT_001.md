# RB-WORLD-001 execution amendment

The [starter protocol](PROTOCOL.md) remains pinned to bundle commit
`cc75632d866f9ad0dd39a09fb6956f4f041f04dc`. This execution amendment fixes the
choices needed for the CPU study. The configuration and this amendment precede
the measured run. All identities, documents, transactions and tasks are generated.

## Population and comparisons

The [execution config](../configs/rb-world-001.json) contains 30 explicit world
seeds. Each world contributes 10 tasks. Tenants and workflow families are
split before generation with 18 training, six development and six test
worlds. The labels identify partitions for future experiments. This pilot fits
no model. Within each split, generator profiles cycle in the listed order
through ordinary, denser, noisier and sparser evidence. The primary endpoint
is paired reward disagreement across valid, wrong-entity and forbidden-action
traces for A4 versus A2. A4 versus A3 and A5 diagnoses relative error.
Report family estimates and pooled estimates with their denominators. Resample
whole worlds with replacement for 2,000 fixed-seed bootstrap replicates.

The controlled comparison uses evaluator-known identity spans across all six
arms. A separate end-to-end panel uses schema and regex detection. A4 ablations
disable fuzzy scoring, cluster constraints or abstention one at a time. Split
and merge stress variants perturb A4 at a configured 10% assignment intensity.
These variants diagnose system sensitivity. Counts measure the defects that
actually materialize. The A4 resolver uses hand-set scores. Reliability bins,
Brier score and expected calibration error describe these scores over candidate
pairs. The study has no learned calibration step.

## Outcome interpretation

The environment applies each trace to a reset state. The semantic evaluator uses
the source task specification and protected records. The operational grader
uses the replica contract. Source-to-replica transitions use the source reward
as the reference. An independent checker audits the deployed grader against the same operating
contract. This distinguishes grader defects from replica contracts that bind to
the wrong entity or state. Explicit injected grader and contract
faults are exercised in tests. Ledger categories may co-occur.

Known-canary survival measures planted fictional literals in active artifacts.
The release gate flags worlds with surviving canaries or abstentions. The
runner evaluates all generated worlds so that abstention cannot improve pooled
scores by omitting hard examples. Source serves as the reference and A5 serves
as the clean oracle check. Pseudonymization results establish neither a formal
privacy guarantee nor utility for a trained policy.

The initial pilot uses the source-like simulator for all families. It excludes
external corpora, deployment, learned policy transfer, intervention against real
data, and formal DP. Resource measurements cover this pilot execution.
