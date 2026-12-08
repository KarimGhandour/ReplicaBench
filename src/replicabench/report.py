"""Render a run's measured evidence to standalone HTML and a Markdown error atlas."""

from collections import Counter
from html import escape
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


STYLE = """
:root {
  color-scheme: light;
  --ink: #172a39;
  --muted: #485d6b;
  --faint: #e0e8eb;
  --paper: #f3f6f6;
  --panel: #fff;
  --accent: #005f63;
  --accent-light: #e2f2ef;
  --negative: #9b4b2e;
  font-family: system-ui, sans-serif;
  font-synthesis: none;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink); line-height: 1.55; }
a { color: var(--accent); text-underline-offset: .18em; }
a:focus-visible, summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 4px; }
.shell { width: min(90rem, 100% - 3rem); margin-inline: auto; }
.hero { padding: 4rem 0 3rem; border-bottom: 1px solid var(--faint); background: #112d3a; color: #fff; }
.hero small { color: #a3d6d0; font-weight: 650; letter-spacing: .11em; }
.hero h1 { font-size: clamp(2.2rem, 7vw, 4.7rem); letter-spacing: -.055em; line-height: 1.02; margin: .65rem 0 1rem; }
.hero p { max-width: 53ch; margin: 0; color: #d9e7eb; font-size: 1.1rem; }
nav { border-bottom: 1px solid var(--faint); background: var(--panel); }
nav .shell { display: flex; flex-wrap: wrap; gap: .35rem 1.4rem; padding: .8rem 0; }
nav a { font-size: .9rem; font-weight: 650; }
main { padding: 1.7rem 0 3rem; }
section { margin: 0 0 2.8rem; scroll-margin-top: 1rem; }
h2, h3, h4 { line-height: 1.2; letter-spacing: -.018em; }
h2 { font-size: clamp(1.55rem, 4vw, 2.1rem); margin: 0 0 .6rem; }
h3 { font-size: 1.07rem; margin: 1.1rem 0 .65rem; }
p { margin: .35rem 0 .8rem; }
.context { max-width: 78ch; color: var(--muted); }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(10rem, 1fr)); gap: .9rem; margin: 0 0 2.8rem; }
.card, .table-wrap, details { background: var(--panel); border: 1px solid var(--faint); border-radius: .65rem; }
.card { padding: 1rem 1.2rem; }
.card strong { display: block; font-size: 2rem; font-variant-numeric: tabular-nums; }
.card span { color: var(--muted); font-size: .89rem; }
.table-wrap { overflow: auto; margin: .65rem 0 1.15rem; }
.table-wrap:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
table { border-collapse: collapse; font-size: .87rem; width: 100%; text-align: left; }
th, td { padding: .64rem .78rem; min-width: 5.6rem; vertical-align: top; }
thead th { background: #ebf0f2; color: #334b58; font-weight: 650; }
tbody tr + tr > * { border-top: 1px solid var(--faint); }
tbody th { color: var(--ink); font-weight: 620; min-width: 9rem; }
td { font-variant-numeric: tabular-nums; }
td small { display: block; color: var(--muted); }
code { font-size: .8rem; overflow-wrap: anywhere; }
.meta th { width: 16rem; }
.chart { padding: 1rem 1.2rem; margin: 0 0 1.1rem; }
.plot-row { display: grid; grid-template-columns: minmax(12rem, 1fr) minmax(8rem, 1.2fr) minmax(10rem, .7fr); align-items: center; gap: 1rem; padding: .45rem 0; }
.plot-row + .plot-row { border-top: 1px solid var(--faint); }
.plot-row small { color: var(--muted); }
.plot-row .quantity { font-weight: 650; font-variant-numeric: tabular-nums; }
.track { position: relative; display: block; height: .6rem; border-radius: .4rem; background: #eaf0f0; }
.track::before { content: ""; position: absolute; left: 50%; top: -.17rem; height: .95rem; border-left: 1px solid #7c9099; }
.interval, .dot { position: absolute; background: var(--accent); }
.interval { top: .21rem; height: .2rem; }
.dot { top: 0; margin-left: -.3rem; width: .6rem; height: .6rem; border-radius: 50%; }
.negative .interval, .negative .dot { background: var(--negative); }
.reliability { min-width: 8rem; margin: .4rem .1rem; }
.reliability .estimate { border: 2px solid var(--accent); background: white; z-index: 1; }
.reliability .empirical { background: var(--negative); z-index: 2; }
details { margin: .55rem 0; }
summary { padding: .78rem 1rem; font-weight: 650; cursor: pointer; color: var(--accent); }
.details-body { padding: 0 1rem .6rem; }
footer { background: #eaf0f1; border-top: 1px solid var(--faint); color: var(--muted); padding: 1rem 0; }
@media (max-width: 44rem) {
  .shell { width: calc(100% - 1.5rem); }
  .hero { padding: 2.65rem 0 2rem; }
  .plot-row { grid-template-columns: 1fr 1fr; gap: .3rem .8rem; }
  .plot-row .track { grid-row: 2; grid-column: 1 / -1; margin: .35rem 0; }
  .plot-row .quantity { justify-self: end; text-align: right; }
  .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media print {
  .hero { background: white; color: var(--ink); padding: 0 0 1rem; }
  .hero p, .hero small { color: var(--ink); }
  nav { display: none; }
  section, .chart { break-inside: avoid-page; }
}
"""

ARM_NAMES = {
    "source": "Source",
    "mask": "Masking",
    "per_file": "Per-file pseudonyms",
    "exact_global": "Global exact match",
    "entity_aware": "Entity-aware",
    "oracle_consistent": "Gold oracle",
}

VARIANT_NAMES = {
    "controlled": "Controlled spans",
    "end_to_end": "End-to-end detection",
}

WORKFLOW_METRICS = {
    "valid_feasible": "Feasible valid trace",
    "valid_success": "Successful valid trace",
    "reward_disagreement": "Reward disagreement",
    "false_pass": "False reward pass",
    "false_fail": "False reward failure",
    "semantic_false_pass": "Semantic false pass",
    "semantic_false_fail": "Semantic false failure",
    "grader_defect": "Grader defect",
    "unsolvable": "Unsolvable task",
}

_CATEGORIES = {
    "false_entity_merge": "False entity merge",
    "missed_entity_match": "Missed entity match",
    "broken_relationship": "Broken relationship",
    "unsolvable_task": "Unsolvable task",
    "false_reward_pass": "False reward pass",
    "false_reward_failure": "False reward failure",
    "semantic_false_reward_pass": "Semantic false reward pass",
    "semantic_false_reward_failure": "Semantic false reward failure",
    "known_identifier_leakage": "Known identifier leakage",
    "grader_defect": "Grader defect",
}


def _label(name):
    for labels in (ARM_NAMES, WORKFLOW_METRICS, _CATEGORIES):
        if name in labels:
            return labels[name]
    return name.replace("_", " ").capitalize()


def _variant_name(name):
    return VARIANT_NAMES.get(name, _label(name))


def _number(value):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float) and math.isfinite(value):
        return f"{value:.4g}"
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    return str(value)


def _percent(value):
    if value is None:
        return "—"
    return f"{100 * value:.2f}%"


def _points(value):
    return f"{100 * value:+.2f} pp"


def _rate(metric):
    if metric is None:
        return "—"
    if not isinstance(metric, dict):
        return _cell(metric)
    count, total = metric.get("count"), metric.get("total")
    rate = None if total == 0 else metric.get("rate")
    interval = metric.get("ci95")
    limits = f"<small>95% CI {_percent(interval[0])}–{_percent(interval[1])}</small>" if interval else ""
    return f"{_percent(rate)}<small>{_number(count)} / {_number(total)}</small>{limits}"


def _cell(value):
    return escape(_number(value))


def _table(headers, rows, label, classes=""):
    if not rows:
        return '<p class="context">0 observations</p>'
    headings = "".join(f'<th scope="col">{escape(header)}</th>' for header in headers)
    body = "".join(
        f'<tr><th scope="row">{row[0]}</th>' + "".join(f"<td>{cell}</td>" for cell in row[1:]) + "</tr>"
        for row in rows
    )
    return (
        f'<div class="table-wrap {classes}" role="region" aria-label="{escape(label)}" tabindex="0">'
        f"<table><thead><tr>{headings}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def _details(name, body):
    return f'<details><summary>{escape(name)}</summary><div class="details-body">{body}</div></details>'


def _metric_columns(arms, group, preferred):
    available = {key for arm in arms.values() for key in arm.get(group, {})}
    return [key for key in preferred if key in available] + sorted(available.difference(preferred))


def _rate_matrix(arms, group, preferred, title, label=_label):
    keys = _metric_columns(arms, group, preferred)
    rows = [
        [escape(_label(arm))] + [_rate(values.get(group, {}).get(key)) for key in keys]
        for arm, values in arms.items()
    ] if keys else []
    return _table(["Arm"] + [label(key) for key in keys], rows, title)


def _paired_plot(paired):
    if not paired:
        return '<p class="context">0 paired contrasts</p>'
    rows = []
    scale = max((
        abs(value) for item in paired.values()
        for value in [item["estimate"], *(item["ci95"] or [])] if value is not None
    ), default=0) or 1
    for comparison, item in paired.items():
        estimate = item["estimate"]
        left_name, separator, right_name = comparison.partition("-minus-")
        label = f"{_label(left_name)} − {_label(right_name)}" if separator else comparison
        info = (
            f"{_label(item['metric'])} · {_number(item['worlds'])} worlds · "
            f"{_number(item['tasks'])} tasks"
        )
        sign = " negative" if estimate is not None and estimate < 0 else ""
        marks = ""
        points = "—"
        if estimate is not None:
            dot = 50 + 50 * estimate / scale
            marks = f'<span class="dot" style="left:{dot:.4f}%"></span>'
            points = _points(estimate)
        if item["ci95"]:
            lower, upper = item["ci95"]
            left, right = [50 + 50 * value / scale for value in (lower, upper)]
            marks = f'<span class="interval" style="left:{left:.4f}%;width:{right - left:.4f}%"></span>' + marks
            points += f" [{_points(lower)}, {_points(upper)}]"
        rows.append(
            f'<div class="plot-row{sign}">'
            f'<div>{escape(label)}<br><small>{escape(info)}</small></div>'
            f'<div class="track" aria-hidden="true">{marks}</div>'
            f'<div class="quantity">{escape(points)}</div></div>'
        )
    other_rows = []
    for comparison, item in paired.items():
        left, _, right = comparison.partition("-minus-")
        label = f"{_label(left)} − {_label(right)}" if right else comparison
        for metric, endpoint in item.get("endpoints", {}).items():
            interval = endpoint["ci95"]
            estimate = endpoint["estimate"]
            other_rows.append([
                escape(label), escape(_label(metric)), _rate(endpoint.get("left")), _rate(endpoint.get("right")),
                _points(estimate) if estimate is not None else "—",
                " to ".join(_points(limit) for limit in interval) if interval else "—",
            ])
    extra = _details(
        "Sensitivity endpoints",
        _table(["Contrast", "Metric", "First arm", "Second arm", "Difference", "95% CI"],
               other_rows, "Sensitivity endpoints"),
    ) if other_rows else ""
    return (
        '<p class="context">Paired arm differences in percentage points with 95% world-bootstrap '
        'intervals. The center line marks zero.</p>'
        '<div class="card chart">' + "".join(rows) + "</div>" + extra
    )


def _arm_results(arms):
    metric = _rate_matrix(arms, "metrics", WORKFLOW_METRICS, "Workflow and reward metrics")
    transitions = _table(
        ["Arm", "0 → 0", "0 → 1", "1 → 0", "1 → 1"],
        [
            [escape(_label(arm))] + [_cell(values["transitions"].get(code, 0)) for code in ("00", "01", "10", "11")]
            for arm, values in arms.items() if "transitions" in values
        ],
        "Source-to-replica reward transitions",
    )
    relationships = _rate_matrix(arms, "relations", (), "Relational integrity")
    release_rates = {
        arm: {"coverage": {key: value for key, value in data.get("coverage", {}).items() if key != "release_reasons"}}
        for arm, data in arms.items()
    }
    coverage = _rate_matrix(release_rates, "coverage", (), "Release coverage")
    release_reasons = [
        [escape(_label(arm)), escape(_label(reason)), _cell(count)]
        for arm, data in arms.items()
        for reason, count in sorted(data.get("coverage", {}).get("release_reasons", {}).items())
    ]
    blocked = _details(
        "Reasons for blocked worlds",
        _table(["Arm", "Reason", "Worlds"], release_reasons, "Blocked worlds by reason"),
    ) if release_reasons else ""
    canaries = _rate_matrix(arms, "canaries", (), "Planted identifier survival")
    macro_keys = _metric_columns(arms, "macro", WORKFLOW_METRICS)
    macro_rows = [
        [escape(_label(arm))] + [_percent(values.get("macro", {}).get(key)) for key in macro_keys]
        for arm, values in arms.items()
    ]
    macro = (
        '<h3>Family macro averages</h3>'
        + _table(["Arm"] + [_label(key) for key in macro_keys], macro_rows, "Family macro averages")
    ) if macro_keys else ""
    return (
        '<h3>Workflow and reward outcomes</h3>'
        '<p class="context">Cells show the observed numerator and denominator and the 95% '
        'world-bootstrap interval where available.</p>'
        '<p class="context">False reward passes and failures compare paired rewards. '
        'Semantic errors compare the replica reward with independently checked replica state and actions.</p>'
        f'{metric}{macro}<h3>Reward transitions</h3>'
        '<p class="context">Binary reward on the source trace followed by reward on the paired replica trace.</p>'
        f'{transitions}<h3>Relational integrity</h3>{relationships}'
        f'<h3>Release coverage</h3>{coverage}{blocked}<h3>Planted identifier survival</h3>{canaries}'
    )


def _families(arms):
    names = sorted({family for arm in arms.values() for family in arm.get("families", {})})
    sections = []
    for family in names:
        subset = {arm: arm_data["families"][family] for arm, arm_data in arms.items() if family in arm_data.get("families", {})}
        first = next(iter(subset.values()))
        name = f"{_label(family)} · {first['split']} · {_number(first['tasks'])} tasks per arm"
        sections.append(_details(name, _rate_matrix(subset, "metrics", WORKFLOW_METRICS, name)))
    return "".join(sections)


def _linkage(arms):
    columns = [
        ("records", "Records"), ("pairs", "Record pairs"),
        ("tp", "True links"), ("fp", "False merges"), ("fn", "Missed matches"),
        ("tn", "True nonlinks"), ("precision", "Pair precision"), ("recall", "Pair recall"),
        ("f1", "Pair F1"), ("b_cubed_precision", "B³ precision"), ("b_cubed_recall", "B³ recall"),
        ("b_cubed_f1", "B³ F1"),
    ]
    rows = [
        [escape(_label(arm))] + [
            _cell(values["linkage"].get(key)) if key in {"records", "pairs", "tp", "fp", "fn", "tn"}
            else _percent(values["linkage"].get(key))
            for key, _ in columns
        ]
        for arm, values in arms.items() if "linkage" in values
    ]
    return _table(["Arm"] + [label for _, label in columns], rows, "Linkage and clustering")


def _detection(arms):
    columns = [
        ("tp", "True positive"), ("fp", "False positive"), ("fn", "False negative"),
        ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("f5", "F5"),
    ]
    rows = [
        [escape(_label(arm)), escape(_label(span_type))] + [
            _cell(data.get(key)) if key in {"tp", "fp", "fn"} else _percent(data.get(key))
            for key, _ in columns
        ]
        for arm, values in arms.items() for span_type, data in sorted(values.get("detection", {}).items())
    ]
    return _table(["Arm", "Span type"] + [label for _, label in columns], rows, "Span detection")


def _calibration(arms):
    rows = []
    bins = []
    for arm, values in arms.items():
        data = values.get("calibration", {})
        if not data or not data.get("count"):
            continue
        rows.append([
            escape(_label(arm)), _cell(data["count"]), _cell(data.get("positive_count")),
            _cell(data.get("brier")), _cell(data.get("ece")),
        ])
        observed = []
        for item in data["bins"]:
            if not item["count"]:
                continue
            mean, empirical = item["mean_score"], item["empirical_rate"]
            graphic = (
                '<span class="track reliability" aria-hidden="true">'
                f'<span class="dot estimate" style="left:{100 * mean:.4f}%"></span>'
                f'<span class="dot empirical" style="left:{100 * empirical:.4f}%"></span></span>'
            )
            observed.append([
                f'{_number(item["lower"])}–{_number(item["upper"])}',
                _cell(item["count"]), _percent(mean), _percent(empirical), graphic,
            ])
        bins.append(_details(
            f"{_label(arm)} reliability bins",
            '<p class="context">Open markers show mean scores and filled markers show observed match rates.</p>'
            + _table(["Score range", "Pairs", "Mean score", "Observed match rate", "0–100%"],
                     observed, "Reliability bins"),
        ))
    return (
        _table(["Arm", "Scored pairs", "True matches", "Brier score", "Expected calibration error"],
               rows, "Pair-score calibration")
        + "".join(bins)
    )


def _errors_section(errors):
    counts = Counter()
    for event in errors:
        key = (_variant_name(event["variant"]), event["arm"], event["category"])
        counts[key] += event.get("count", 1)
    rows = [
        [escape(variant), escape(_label(arm)), escape(_label(category)), _cell(count)]
        for (variant, arm, category), count in sorted(counts.items())
    ]
    return (
        '<p class="context">A case may contribute to several categories. World-level entries can '
        'represent multiple affected pairs, edges or spans.</p>'
        + _table(["Experiment variant", "Arm", "Attribution", "Count"], rows, "Error counts by arm")
        + '<p><a href="error_atlas.md">Download the error atlas</a></p>'
    )


def _arm_resources(arms):
    columns = (
        ("records", "Records", 1), ("actions", "Actions", 1),
        ("cpu_ns", "CPU seconds", 1e9), ("wall_ns", "Elapsed seconds", 1e9),
        ("world_wall_p50_ns", "Median world ms", 1e6),
        ("world_wall_p95_ns", "95th percentile world ms", 1e6),
        ("transform_cpu_ns", "Transform CPU seconds", 1e9),
        ("records_per_transform_second", "Records per transform second", 1),
    )
    rows = []
    for arm, data in arms.items():
        resource = data.get("resources", {})
        if resource:
            values = [
                _cell(resource[key] / scale if scale != 1 else resource[key]) if resource.get(key) is not None else "—"
                for key, _, scale in columns
            ]
            rows.append([escape(_label(arm)), *values])
    return _table(["Arm"] + [title for _, title, _ in columns], rows, "Resource use by arm")


def _provenance(manifest, summary, arms):
    def rows_for(mapping):
        return [[escape(_label(key)), f"<code>{_cell(value)}</code>"] for key, value in mapping.items()]

    runtime = manifest.get("runtime", {})
    run_keys = (
        "run_id", "experiment_id", "schema_version", "git_commit", "source_dirty",
        "started_utc", "finished_utc", "world_arm_events", "code_sha256",
        "configuration_sha256", "split_manifest_sha256", "semantic_events_sha256",
    )
    run = {key: manifest[key] for key in run_keys if key in manifest}
    hashes = manifest.get("files", manifest.get("artifact_sha256", manifest.get("evidence", {})))
    return (
        '<h3>Runtime and resource use</h3>' + _table(["Measurement", "Value"], rows_for(runtime), "Runtime", "meta")
        + _details("Resources by arm", _arm_resources(arms))
        + _details("World-bootstrap settings", _table(["Setting", "Value"],
                   rows_for(summary.get("bootstrap", {})), "World-bootstrap settings", "meta"))
        + '<h3>Run identity</h3>' + _table(["Field", "Value"], rows_for(run), "Run identity", "meta")
        + _details("Evidence file hashes", _table(["Artifact", "SHA-256"], rows_for(hashes), "Evidence file hashes", "meta"))
    )


def _ordered_arms(arms):
    order = {arm: index for index, arm in enumerate(ARM_NAMES)}
    return dict(sorted(arms.items(), key=lambda pair: (order.get(pair[0], len(order)), pair[0])))


def _dashboard(manifest, summary, errors):
    variants = summary["variants"]
    if not variants:
        raise ValueError("summary.json has no evaluated variants")
    primary_name = "controlled" if "controlled" in variants else next(iter(variants))
    primary = variants[primary_name]
    arms = _ordered_arms(primary["arms"])
    if not arms:
        raise ValueError("summary.json has no evaluated arms")
    first_arm = next(iter(arms.values()))
    scope = (
        ("Worlds", primary.get("worlds", first_arm.get("worlds", summary.get("worlds")))),
        ("Tasks per arm", first_arm.get("tasks")),
        ("Transformation arms", len(arms)),
        ("Experiment variants", len(variants)),
    )
    cards = "".join(
        f'<div class="card"><strong>{_cell(value)}</strong><span>{escape(label)}</span></div>'
        for label, value in scope if value is not None
    )
    metrics = _arm_results(arms)
    other_variants = []
    for variant, values in variants.items():
        if variant == primary_name:
            continue
        auxiliary_arms = _ordered_arms(values["arms"])
        body = (
            _paired_plot(values.get("paired", {})) + _arm_results(auxiliary_arms)
            + '<h3>Workflow families</h3>' + _families(auxiliary_arms)
            + '<h3>Identity linkage</h3>' + _linkage(auxiliary_arms)
            + '<h3>Span detection</h3>' + _detection(auxiliary_arms)
            + '<h3>Pair-score calibration</h3>' + _calibration(auxiliary_arms)
            + '<h3>Resource use by arm</h3>' + _arm_resources(auxiliary_arms)
        )
        other_variants.append(_details(_variant_name(variant), body))

    title = escape(manifest.get("experiment_id", "ReplicaBench Worlds"))
    variant_title = escape(_variant_name(primary_name))
    extensions = (
        '<section id="variants"><h2>Additional experiment variants</h2>'
        + "".join(other_variants) + "</section>"
    ) if other_variants else ""
    variant_link = '<a href="#variants">Variants</a>' if other_variants else ""
    return f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ReplicaBench Worlds research dashboard</title><style>{STYLE}</style></head>
<body>
<header class="hero"><div class="shell"><small>{title}</small><h1>ReplicaBench Worlds</h1>
<p>Paired evidence on identity linkage, executable workflows and reward integrity in synthetic enterprise worlds.</p></div></header>
<nav aria-label="Dashboard sections"><div class="shell">
<a href="#paired">Paired effects</a><a href="#arms">Arm outcomes</a><a href="#families">Workflow families</a>
<a href="#identity">Identity and calibration</a>{variant_link}<a href="#errors">Errors</a><a href="#run">Run details</a>
</div></nav>
<main class="shell">
<div class="kpis">{cards}</div>
<section id="paired"><h2>Paired effects</h2><p class="context">{variant_title}</p>{_paired_plot(primary.get("paired", {}))}</section>
<section id="arms"><h2>Arm outcomes</h2>{metrics}</section>
<section id="families"><h2>Workflow families</h2>{_families(arms)}</section>
<section id="identity"><h2>Identity and calibration</h2>
<h3>Linkage and clustering</h3>{_linkage(arms)}
<h3>Span detection</h3>{_detection(arms)}
<h3>Pair-score calibration</h3>{_calibration(arms)}</section>
{extensions}
<section id="errors"><h2>Error attribution</h2>{_errors_section(errors)}</section>
<section id="run"><h2>Run details</h2>{_provenance(manifest, summary, arms)}</section>
</main><footer><div class="shell">Generated from the recorded experiment artifacts.</div></footer>
</body></html>
"""


def _markdown(value):
    return escape(_number(value), quote=False).replace("|", r"\|").replace("\n", " ").replace("`", "'")


def _markdown_row(*cells):
    return "| " + " | ".join(_markdown(cell) for cell in cells) + " |"


def _atlas(manifest, errors):
    lines = [
        "# ReplicaBench Worlds error atlas", "",
        f"Run `{_markdown(manifest.get('run_id'))}`", "",
        "Counts come from the run's error ledger. A case can contribute to several categories. "
        "An aggregate entry represents multiple affected pairs, edges or spans.", "",
        "## Attribution counts", "",
        "| Attribution | Ledger entries | Count |",
        "| --- | ---: | ---: |",
    ]
    entries = Counter(event["category"] for event in errors)
    counts = Counter()
    grouped = {}
    for event in errors:
        category = event["category"]
        counts[category] += event.get("count", 1)
        grouped.setdefault(category, []).append(event)
    for category in sorted(set(_CATEGORIES).union(counts)):
        lines.append(_markdown_row(_label(category), entries[category], counts[category]))
    lines.extend(["", "## Workflow breakdown", ""])
    by_family = Counter()
    for event in errors:
        if event.get("family"):
            group = (event["variant"], event["arm"], event["family"], event["category"])
            by_family[group] += event.get("count", 1)
    if by_family:
        lines.extend([
            "| Variant | Arm | Workflow | Attribution | Count |",
            "| --- | --- | --- | --- | ---: |",
        ])
        for (variant, arm, family, category), count in sorted(by_family.items()):
            lines.append(_markdown_row(_variant_name(variant), _label(arm), _label(family), _label(category), count))
    else:
        lines.append("The ledger recorded 0 workflow-level error events.")
    lines.extend([
        "", "## Evidence examples", "",
        "Each category shows the first ledger entry for each affected arm in each variant.", "",
    ])
    for category, category_events in sorted(grouped.items()):
        lines.extend([
            f"### {_markdown(_label(category))}", "",
            "| Variant | Arm | World | Task | Trace | Source reward | Replica reward | Count | Reason | Trace SHA-256 |",
            "| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |",
        ])
        seen = set()
        for event in category_events:
            key = (event["variant"], event["arm"])
            if key in seen:
                continue
            seen.add(key)
            lines.append(_markdown_row(
                _variant_name(key[0]), _label(key[1]), event.get("world_id"), event.get("task_id"),
                event.get("trace"), event.get("source_reward"), event.get("replica_reward"),
                event.get("count", 1), event.get("reason"), event.get("trace_hash"),
            ))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _write(path, content):
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as draft:
        temporary = Path(draft.name)
        try:
            draft.write(content)
            draft.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def generate_report(run_dir, output_dir):
    """Write a reproducible dashboard and error atlas outside the run directory."""
    run_dir = Path(run_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir == run_dir or run_dir in output_dir.parents:
        raise ValueError("report output directory must be outside the sealed run directory")

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    with (run_dir / "errors.jsonl").open(encoding="utf-8") as stream:
        errors = [json.loads(line) for line in stream if line.strip()]
    dashboard = _dashboard(manifest, summary, errors)
    atlas = _atlas(manifest, errors)
    output_dir.mkdir(parents=True, exist_ok=True)
    dashboard_path = output_dir / "dashboard.html"
    atlas_path = output_dir / "error_atlas.md"
    _write(dashboard_path, dashboard)
    _write(atlas_path, atlas)
    return dashboard_path, atlas_path
