# RB-WORLD-001 measured results

The pilot used 30 independently seeded fictional worlds, 2,298 artifacts,
300 tasks and six workflow families. The runner recorded 510 world-arm
evaluations across seven variants. Each task ran a valid, wrong-entity and
forbidden-action trace. All arms shared the same source executions.

| Controlled arm | Valid semantic success | Reward disagreement | False failures among source passes |
|---|---:|---:|---:|
| A0 Original | 300/300 | 0/900 | 0/300 |
| A1 Mask | 0/300 | 300/900 | 300/300 |
| A2 Per file | 0/300 | 300/900 | 300/300 |
| A3 Exact global | 139/300 | 161/900 | 161/300 |
| A4 Entity aware | 300/300 | 0/900 | 0/300 |
| A5 Gold oracle | 300/300 | 0/900 | 0/300 |

The primary paired reward-disagreement contrast, A4 minus A2, was
−33.3 percentage points, with a 95% world-bootstrap interval of
[−33.3, −33.3]. A4 minus A3 was −17.9 points [−19.3, −16.3].
A4 and A5 tied at zero disagreements. The A4–A2 interval was a point
because all sampled worlds had the same contrast under the fixed trace mix.
Each interval uses 2,000 draws over worlds, with tasks and traces retained
within each sampled world. A point interval describes the sampled generator
outcomes and gives no bound on error in an unseen environment.

## Linkage, release coverage and detector errors

Controlled A4 recovered 4,077 of 5,538 true same-entity record pairs and
observed zero false merges under that pair definition. It abstained on
336 of 2,298 records, blocking all 30 worlds at the predeclared gate,
while all 300 valid workflow traces remained executable. Each scanned
controlled transformation removed all 2,298 planted token values, all
1,326 known email values and all 950 known name strings. The counts are
distinct observed values within worlds, pooled across worlds. The gate
also allows controlled masking through on identifier criteria, even
though masking eliminated correct routing for every task.

The end-to-end detector left 794 of 950 known name strings in A4 text.
It detected 3,094 name spans, missed 1,502 and falsely labeled 238.
The benchmark observed no surviving known email or token values in that
panel. End-to-end A4 still had 0/900 reward disagreements because the
task tools read the structured routing fields.

A4's candidate scores had Brier score 0.126 and expected calibration error
0.245 across 7,863 blocked candidate pairs. These are diagnostics for
hand-set scores on the candidate distribution. Exact bootstrap metrics,
linkage counts, coverage and calibration bins appear in the [dashboard](../results/public/research_preview.html).

## Faults and ablations

- Splitting 155 of 1,548 eligible assignments introduced 39 false reward
  failures among 300 source passes.
- Merging 155 of 1,548 eligible assignments preserved 895 of 900 paired
  reward decisions, yet the independent audit found 33 semantic false
  passes in 628 semantically unsuccessful executions. In particular, 28
  valid traces wrote to the wrong entity and still received reward.
- Disabling abstention raised resolved coverage from 1,962 to 2,255
  records out of 2,298. It introduced 639 false merged pairs while valid
  replay stayed at 300/300.
- Disabling fuzzy scoring reduced valid success to 198/300. Disabling
  constraints reduced it to 273/300.
- All 1,884 protected foreign-key edges and all 300 protected witness
  paths survived in each clean controlled arm. Masking and per-file
  substitution lost all 300 identity routing joins. The ledger
  distinguishes these cases from grader implementation defects.
  Explicit grader faults were exercised in automated tests.

The private sealed error atlas (archived privately) indexes failures by
world, task family, trace, and attribution where applicable.

## Scientific limitations

Task-entry addresses were generated to be routable on the source, using
an exact address or a simulator-defined plus alias. A4 directly encodes
that provider behavior. Harder ambiguous cases mainly occur outside task
entry records. The result supports preservation of this particular
routing interface and leaves general entity resolution open. The family
holdout measures replay on distinct templates, with six test worlds, and
does not measure learned generalization. Protected fields were deliberately
excluded from mutation in clean arms. Detector testing covers generated
text templates and known value survival. No external data, trained-policy
transfer, formal privacy mechanism or attack-based privacy assessment was
part of this pilot.

## Engineering and resource limits

The simulator runs resettable tools in memory and exports agent-facing CSV,
JSONL, EML and SQLite. It does not serve network tools or reproduce enterprise
access controls. Reports summarize file-level experiment evidence. Storage is
append-only by application convention with atomic publication and hash seals,
anchored by the committed Git tree. It is not externally authenticated WORM
storage. Production performance and scale were outside the executed pilot.

The recorded run used 9.97 seconds wall time, 9.95 CPU seconds and 50.8 MiB
peak process RSS on the default Cloud CPU instance. The timed scope includes
world generation, evaluations, summary construction and evidence writes,
ending before the final seal verification. Verification, report rendering,
dependency downloads, Docker builds, public-source research and test runs
were outside that measurement. The run used the Python standard library,
zero GPU jobs and zero paid API calls.

The [public derivatives manifest](../results/public/PUBLIC_DERIVATIVES_MANIFEST.json) records the exact
source commit, configuration and artifact hashes. The [README](../README.md)
contains reproduction and verification commands. An independent run on
Python 3.10.22 reproduced the generated worlds, non-timing evaluation events,
and error cases from the Python 3.12.14 pilot. The [V2 protocol](PROTOCOL_V2.md)
proposes a CPU experiment that withholds routable aliases from the matcher
while keeping source execution auditable.
