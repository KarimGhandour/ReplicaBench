> **Public Release Status (`KarimGhandour/ReplicaBench`):** Following the private
> audit recorded below (commit `2965a487d097eb91e8c7611810cfe0d0e9a3cfd6`), the
> project owner explicitly authorized creating this fresh, history-free, explicitly
> allowlisted public repository. Every external dataset excerpt (`failure_examples.jsonl`,
> `privacy_failure_atlas.md`), external dataset path manifest, row-level private ledger,
> checkpoint weight file, and historical Git object identified below has been excluded.
> Public aggregate derivatives live under [`results/public/`](../results/public/PUBLIC_DERIVATIVES_MANIFEST.json)
> and are distinct from the private sealed archive. No project-wide open-source license
> has been selected yet; see [`NOTICE.md`](../NOTICE.md).

# Publication safety and founder handoff

**Decision. Keep the GitHub repository and all research history private.** A
separate aggregate-only preview can be prepared locally for owner review. The
owner decides whether to share it. This audit performed no external publication,
access grant, repository visibility change or founder contact.

## Scope and checks

The 2026-12-08 audit used an isolated bare fetch of all six accessible remote
branch heads, including the archival checkpoint, and the advertised head and
test-merge refs for draft PRs 1–3. At the start of the audit the remote showcase
was at `822647a240847c46c4186c266f10d981f25b5160`. The fetched refs reached
19 commits, 173 distinct blobs and 140 tracked paths. The detector result
review used `84b61f9d75bfeef3846f2d12720a8e9f68f4a782`. Reachable historical
objects are in scope. Unavailable deleted refs, repository-hosted Actions
artifacts and workspace secrets are outside the Git-object scan.

- Gitleaks 8.30.1, with default rules and complete redaction, scanned Git
  history including merge diffs and independently scanned the full content of
  all 173 reachable blobs. It reported zero rule matches in both scans. This
  result covers the tool's rules and the described scope. No credential-shaped
  filenames or committed dataset archives were found. [Gitleaks release](https://github.com/gitleaks/gitleaks/releases/tag/v8.30.1)
- The search for address-form text separately found non-reserved address-shaped
  strings in two detector evidence files and two test fixtures. Historical Git
  author and committer metadata also contains two addresses outside the
  noreply and reserved-domain categories. This report records no address
  values. The history-free preview avoids the Git metadata entirely.
- The only committed notebook in the scanned history had no saved output
  cells. V2 includes nine learned resolver checkpoints as JSON weight arrays.
  There is no evidence that the detector release contains a trained detector
  checkpoint or an external dataset archive. The preview ships no notebook,
  weights, code, caches, or tool logs.

## What blocks a public mirror

| Item | Observed exposure | Disposition |
| --- | --- | --- |
| Detector failure examples | `results/rb-detect-002/failure_examples.jsonl` contains 551 rows, of which 154 identify an external Privacy-Bench suite and cover 30 distinct external document IDs. The schema includes source snippets, document identifiers, gold span text and predicted span text. | Preserve the sealed file in private research history. Exclude the entire file from the public preview. |
| Detector failure atlas | `results/rb-detect-002/privacy_failure_atlas.md` retains 37 distinct full external snippets at least 20 characters long from the external rows, based on literal comparison. It also contains shorter annotation and prediction values. | Exclude the atlas and derivatives that can surface row-level failure text. Use aggregate counts or newly constructed fictional examples if an external reviewer asks about error modes. |
| Data provenance and audit notes | The detector dataset manifest identifies public benchmark source paths and persona groups. The technical source registry discusses overlap checks using named synthetic examples. The external dataset is described by its publisher as synthetic and ungated. | Attribute the dataset and revision without reproducing source paths, annotation rows, examples or persona names in the preview. |
| History and Git use | The detector artifacts already exist on a research branch and in PR history. Deleting them from a later tree would leave the reachable objects in the repository. Git commits also retain author and committer metadata. | Preserve the private repository and all history. Use a standalone artifact or a fresh repository with a separately reviewed initial tree when the owner authorizes external access. |
| Repository copyright | No repository-wide LICENSE or NOTICE was observed in the scanned history. Upstream components have separate terms. | A presentation artifact conveys the research findings. Obtain explicit owner sign-off and appropriate project license and notices before distributing source code or checkpoints. |

Privacy-Bench's pinned dataset revision declares CC BY 4.0. The excerpt
exclusion is a deliberately scoped release decision. An open dataset license
does not eliminate the need to credit the source and accurately describe what
is shown. The pinned upstream DeBERTa-v3-xsmall model declares MIT and the
pinned GLiNER Multi-PII and GLiNER-PII Edge models declare Apache-2.0. Those terms
apply to their respective artifacts. The original Privacy-Bench metrics
repository states that its license is to be confirmed, and its code did not
enter the project. [Privacy-Bench dataset](https://huggingface.co/datasets/TonicAI/Privacy-Bench/tree/a558605ebae33fa8251661cbdec01f27984f3bfc) ·
[DeBERTa model](https://huggingface.co/microsoft/deberta-v3-xsmall/tree/4b419818330868dff6a60ad3e6b1c730f8b8c0c6) ·
[GLiNER Multi-PII model](https://huggingface.co/urchade/gliner_multi_pii-v1/tree/1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d) ·
[GLiNER PII Edge model](https://huggingface.co/knowledgator/gliner-pii-edge-v1.0/tree/9b7f39b0a2da971a5beea78d35f1539d4009c891) ·
[Metric source terms](https://github.com/TonicAI/privacy_bench_metrics/tree/2a882312d40838a27b6abb87f84096a4e30d4433)

## Scientific wording for external use

Use the exact tested population and operating point. Report held-out synthetic
Privacy-Bench results separately from fictional-world workflow results. The
detector workflow replay used the V1 resolver. No detector plus V2-resolver
workflow result was measured. Use “observed known-name survival” or a named
metadata-audit check, with denominators. Controlled zero counts do not bound
general privacy or mutation risk. Report safe abstentions and release
eligibility together. No detector cleared every prospective target and the
preview carries no production, regulatory, formal-privacy, or enterprise
customer validation claim.

Disclosure for external material. “ReplicaBench Worlds is an independent,
AI-assisted research project with no affiliation with Secludy AI.”

## Prepare the separate shareable artifact

From a clean checkout of the exact finalized showcase commit, generate a single
local file outside the checkout.

```sh
python scripts/export_public_preview.py --output /tmp/replicabench-founder-preview.html
sha256sum /tmp/replicabench-founder-preview.html
```

The exporter validates the three sealed manifests and the aggregate inputs it
uses. It renders fixed prose and selected numeric fields. It does not copy any
source files, notebooks, Git metadata, record-level events, external corpus,
error atlas, raw excerpts, or model weights. The HTML is standalone and makes
no network requests when opened. Its only outbound links are the external
dataset attribution and license.

For external sharing, the owner can review the rendered HTML and attach that
file alone or print it to PDF. A PDF should be checked for visible content,
document properties, and embedded links before sending. Do not substitute
`git archive`, an Actions source bundle, a copy of the working directory or
access to the existing GitHub repository. For a later owner-authorized public
source release, create a new history-free repository after a source and
license review, explicitly allowlist each file, verify the exported tree and
rerun a redacted credential scan. This does not require modifying the existing
repository's history or permissions.
