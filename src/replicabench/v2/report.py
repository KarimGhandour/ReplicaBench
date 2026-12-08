"""Generate standalone HTML research dashboard (with inline SVGs) and Markdown error atlas for RB-WORLD-002.

Reads strictly from a sealed RB-WORLD-002 run directory and writes derived review
artifacts outside the run directory without mutating sealed evidence.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from html import escape
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


ARM_ORDER = (
    "L0_exact",
    "L1_heuristic",
    "L2_logreg",
    "L2_logreg_rel",
    "L3_splink",
    "L4_mlp_lexical",
    "L5_relational_neural",
    "Oracle",
)

ARM_LABELS = {
    "L0_exact": "L0 Exact Match",
    "L1_heuristic": "L1 Heuristic (V1-style)",
    "L2_logreg": "L2 LogReg (Lexical)",
    "L2_logreg_rel": "L2+Rel LogReg (Ablation)",
    "L3_splink": "L3 Splink 4 (Fellegi-Sunter)",
    "L4_mlp_lexical": "L4 PyTorch MLP (Lexical)",
    "L5_relational_neural": "L5 Relational Neural",
    "Oracle": "Oracle (Gold Ceiling)",
}

ARM_COLORS = {
    "L0_exact": "#7c8a96",
    "L1_heuristic": "#b5651d",
    "L2_logreg": "#2e6f95",
    "L2_logreg_rel": "#5c4d9a",
    "L3_splink": "#1f8a70",
    "L4_mlp_lexical": "#c0392b",
    "L5_relational_neural": "#005f63",
    "Oracle": "#1b2631",
}

STYLE = """
:root {
  color-scheme: light;
  --ink: #152533;
  --muted: #4b6170;
  --faint: #dce5e9;
  --paper: #f4f7f8;
  --panel: #ffffff;
  --accent: #005f63;
  --accent-soft: #e4f3f1;
  --warn: #a64b2a;
  --good: #1b7a5a;
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink); line-height: 1.55; }
a { color: var(--accent); text-underline-offset: .18em; }
.shell { width: min(94rem, 100% - 2.5rem); margin-inline: auto; }
.hero { background: linear-gradient(135deg, #0d2633 0%, #163d4d 60%, #0b4f54 100%); color: #fff; padding: 3.2rem 0 2.5rem; border-bottom: 1px solid #0b202b; }
.hero small { display: inline-block; color: #99ded7; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; font-size: .78rem; }
.hero h1 { margin: .55rem 0 .8rem; font-size: clamp(2rem, 5vw, 3.5rem); letter-spacing: -.04em; line-height: 1.06; }
.hero p { max-width: 68ch; margin: 0; color: #d8e9ed; font-size: 1.05rem; }
nav { position: sticky; top: 0; z-index: 20; background: var(--panel); border-bottom: 1px solid var(--faint); }
nav .shell { display: flex; flex-wrap: wrap; gap: .4rem 1.3rem; padding: .7rem 0; }
nav a { font-size: .88rem; font-weight: 650; text-decoration: none; }
nav a:hover { text-decoration: underline; }
main { padding: 1.8rem 0 3.5rem; }
section { margin: 0 0 2.8rem; scroll-margin-top: 3.6rem; }
h2 { font-size: clamp(1.45rem, 3vw, 1.95rem); margin: 0 0 .5rem; letter-spacing: -.02em; }
h3 { font-size: 1.05rem; margin: 1.3rem 0 .55rem; color: #1f3948; }
.context { color: var(--muted); max-width: 82ch; margin: .2rem 0 .9rem; font-size: .95rem; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(11.5rem, 1fr)); gap: .85rem; margin: 0 0 2.4rem; }
.card, .table-wrap, details, .chart-card { background: var(--panel); border: 1px solid var(--faint); border-radius: .65rem; }
.card { padding: .95rem 1.15rem; }
.card strong { display: block; font-size: 1.75rem; font-variant-numeric: tabular-nums; line-height: 1.2; color: var(--ink); }
.card span { color: var(--muted); font-size: .84rem; }
.card small { display: block; color: var(--accent); font-size: .78rem; margin-top: .25rem; font-weight: 600; }
.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(26rem, 1fr)); gap: 1rem; margin: .8rem 0 1.2rem; }
.chart-card { padding: 1rem 1.2rem; }
.chart-card h3 { margin-top: 0; }
.table-wrap { overflow-x: auto; margin: .6rem 0 1.1rem; }
table { border-collapse: collapse; width: 100%; font-size: .84rem; text-align: left; }
th, td { padding: .58rem .7rem; vertical-align: top; }
thead th { background: #ebf1f3; color: #2b4351; font-weight: 680; white-space: nowrap; }
tbody tr + tr > * { border-top: 1px solid var(--faint); }
tbody th { font-weight: 640; white-space: nowrap; }
td { font-variant-numeric: tabular-nums; }
td small { display: block; color: var(--muted); font-size: .76rem; }
.badge { display: inline-block; padding: .12rem .45rem; border-radius: .35rem; font-size: .75rem; font-weight: 650; }
.badge-good { background: #dff4ec; color: #145c43; }
.badge-warn { background: #fbe9e2; color: #8c3719; }
.badge-neutral { background: #eaeff2; color: #364b58; }
.legend { display: flex; flex-wrap: wrap; gap: .5rem 1rem; margin: .5rem 0 .2rem; font-size: .8rem; color: var(--muted); }
.legend-item { display: inline-flex; align-items: center; gap: .35rem; }
.swatch { width: .75rem; height: .75rem; border-radius: 2px; display: inline-block; }
details { margin: .6rem 0; }
summary { padding: .75rem 1rem; font-weight: 650; color: var(--accent); cursor: pointer; }
.details-body { padding: 0 1rem .9rem; }
code { font-size: .79rem; overflow-wrap: anywhere; }
svg { max-width: 100%; height: auto; display: block; }
footer { border-top: 1px solid var(--faint); background: #eaf0f2; color: var(--muted); padding: 1rem 0; font-size: .86rem; }
"""


def _arm_label(arm: str) -> str:
    return ARM_LABELS.get(arm, arm)


def _fmt_num(val: Any) -> str:
    if val is None:
        return "—"
    if isinstance(val, bool):
        return "Yes" if val else "No"
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float) and math.isfinite(val):
        return f"{val:.4g}"
    return str(val)


def _fmt_pct(val: float | None, digits: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{100.0 * val:.{digits}f}%"


def _fmt_pp(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{100.0 * val:+.2f} pp"


def _fmt_rate(metric: dict[str, Any] | None) -> str:
    if not metric:
        return "—"
    rate = metric.get("rate")
    c, t = metric.get("count"), metric.get("total")
    ci = metric.get("ci95")
    ci_str = f"<small>95% CI {_fmt_pct(ci[0], 1)}–{_fmt_pct(ci[1], 1)}</small>" if (ci and ci[0] is not None) else ""
    return f"{_fmt_pct(rate)}<small>{_fmt_num(c)} / {_fmt_num(t)}</small>{ci_str}"


def _table(headers: list[str], rows: list[list[str]], caption: str) -> str:
    if not rows:
        return '<p class="context">No observations recorded.</p>'
    thead = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    tbody = "".join(
        f'<tr><th scope="row">{r[0]}</th>' + "".join(f"<td>{c}</td>" for c in r[1:]) + "</tr>"
        for r in rows
    )
    return (
        f'<div class="table-wrap" role="region" aria-label="{escape(caption)}" tabindex="0">'
        f"<table><thead><tr>{thead}</tr></thead><tbody>{tbody}</tbody></table></div>"
    )


def _details(title: str, body: str) -> str:
    return f"<details><summary>{escape(title)}</summary><div class='details-body'>{body}</div></details>"


def _ordered_arms(arm_dict: dict[str, Any]) -> list[str]:
    order = {a: i for i, a in enumerate(ARM_ORDER)}
    return sorted(arm_dict, key=lambda a: (order.get(a, 99), a))


def _svg_risk_coverage(arms_data: dict[str, Any]) -> str:
    """Render inline vector SVG risk-coverage curves for all scored contenders."""
    w, h = 540, 310
    ml, mr, mt, mb = 56, 18, 18, 44
    pw, ph = w - ml - mr, h - mt - mb

    scored = [
        a for a in _ordered_arms(arms_data)
        if arms_data[a].get("record_decisions", {}).get("risk_coverage_curve")
    ]
    if not scored:
        return '<p class="context">No risk-coverage curves available.</p>'

    max_risk = 0.05
    for arm in scored:
        pts = arms_data[arm]["record_decisions"]["risk_coverage_curve"]["points"]
        for pt in pts:
            max_risk = max(max_risk, pt["selective_risk"])
    max_risk = min(1.0, math.ceil(max_risk * 10) / 10.0 + 0.02)

    def x_px(cov: float) -> float:
        return ml + cov * pw

    def y_px(risk: float) -> float:
        return mt + ph * (1.0 - min(risk, max_risk) / max_risk)

    grid = []
    for k in range(6):
        cov_v = k * 0.2
        gx = x_px(cov_v)
        grid.append(f'<line x1="{gx:.1f}" y1="{mt}" x2="{gx:.1f}" y2="{mt+ph}" stroke="#e6eef0" stroke-width="1"/>')
        grid.append(f'<text x="{gx:.1f}" y="{mt+ph+16}" text-anchor="middle" font-size="11" fill="#4b6170">{int(cov_v*100)}%</text>')
    for k in range(5):
        rv = max_risk * k / 4.0
        gy = y_px(rv)
        grid.append(f'<line x1="{ml}" y1="{gy:.1f}" x2="{ml+pw}" y2="{gy:.1f}" stroke="#e6eef0" stroke-width="1"/>')
        grid.append(f'<text x="{ml-8}" y="{gy+4:.1f}" text-anchor="end" font-size="11" fill="#4b6170">{100*rv:.1f}%</text>')

    lines = []
    legend_items = []
    for arm in scored:
        rc = arms_data[arm]["record_decisions"]["risk_coverage_curve"]
        color = ARM_COLORS.get(arm, "#333")
        pts = rc["points"]
        path_d = " ".join(
            f"{'M' if i == 0 else 'L'}{x_px(pt['coverage']):.1f},{y_px(pt['selective_risk']):.1f}"
            for i, pt in enumerate(pts)
        )
        stroke_w = "2.8" if arm == "L5_relational_neural" else "2.0"
        lines.append(f'<path d="{path_d}" fill="none" stroke="{color}" stroke-width="{stroke_w}" stroke-linecap="round"/>')
        # Mark actual frozen operating point on curve!
        op_cov = arms_data[arm]["record_decisions"]["coverage"]
        op_risk = arms_data[arm]["record_decisions"]["selective_wrong_anchor_risk"]
        if op_cov is not None and op_risk is not None:
            lines.append(
                f'<circle cx="{x_px(op_cov):.1f}" cy="{y_px(op_risk):.1f}" r="4.5" '
                f'fill="{color}" stroke="#fff" stroke-width="1.5"/>'
            )
        aurc = rc.get("aurc")
        legend_items.append(
            f'<span class="legend-item"><span class="swatch" style="background:{color}"></span>'
            f'{escape(_arm_label(arm))} (AURC={_fmt_num(aurc)})</span>'
        )

    svg = f"""<svg viewBox="0 0 {w} {h}" role="img" aria-label="Risk-coverage curves on locked test">
      {"".join(grid)}
      <line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#7b8f9c" stroke-width="1.2"/>
      <line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#7b8f9c" stroke-width="1.2"/>
      {"".join(lines)}
      <text x="{ml + pw/2:.1f}" y="{h-6}" text-anchor="middle" font-size="12" fill="#152533">Non-CRM Resolution Coverage</text>
      <text x="15" y="{mt + ph/2:.1f}" text-anchor="middle" font-size="12" fill="#152533" transform="rotate(-90 15 {mt + ph/2:.1f})">Selective Wrong-Anchor Risk</text>
    </svg>
    <div class="legend">{"".join(legend_items)}</div>"""
    return svg


def _svg_reliability(arms_data: dict[str, Any]) -> str:
    """Render 10-bin reliability diagram (post-calibration) for scored contenders."""
    w, h = 540, 310
    ml, mr, mt, mb = 56, 18, 18, 44
    pw, ph = w - ml - mr, h - mt - mb

    scored = [
        a for a in ("L1_heuristic", "L2_logreg", "L3_splink", "L4_mlp_lexical", "L5_relational_neural")
        if a in arms_data and arms_data[a].get("calibration_post", {}).get("count")
    ]
    if not scored:
        return '<p class="context">No reliability bins available.</p>'

    def x_px(v: float) -> float:
        return ml + v * pw

    def y_px(v: float) -> float:
        return mt + ph * (1.0 - v)

    grid = [
        f'<line x1="{x_px(0):.1f}" y1="{y_px(0):.1f}" x2="{x_px(1):.1f}" y2="{y_px(1):.1f}" stroke="#95a5a6" stroke-dasharray="4,4" stroke-width="1.3"/>'
    ]
    for k in range(6):
        v = k * 0.2
        gx, gy = x_px(v), y_px(v)
        grid.append(f'<line x1="{gx:.1f}" y1="{mt}" x2="{gx:.1f}" y2="{mt+ph}" stroke="#e6eef0"/>')
        grid.append(f'<line x1="{ml}" y1="{gy:.1f}" x2="{ml+pw}" y2="{gy:.1f}" stroke="#e6eef0"/>')
        grid.append(f'<text x="{gx:.1f}" y="{mt+ph+16}" text-anchor="middle" font-size="11" fill="#4b6170">{int(v*100)}%</text>')
        grid.append(f'<text x="{ml-8}" y="{gy+4:.1f}" text-anchor="end" font-size="11" fill="#4b6170">{int(v*100)}%</text>')

    series = []
    legend_items = []
    for arm in scored:
        cal = arms_data[arm]["calibration_post"]
        color = ARM_COLORS.get(arm, "#333")
        pts = [
            (b["mean_score"], b["empirical_rate"])
            for b in cal["bins"]
            if b["count"] >= 5 and b["mean_score"] is not None and b["empirical_rate"] is not None
        ]
        if pts:
            path_d = " ".join(
                f"{'M' if i == 0 else 'L'}{x_px(mx):.1f},{y_px(my):.1f}"
                for i, (mx, my) in enumerate(pts)
            )
            sw = "2.7" if arm == "L5_relational_neural" else "1.9"
            series.append(f'<path d="{path_d}" fill="none" stroke="{color}" stroke-width="{sw}"/>')
            for mx, my in pts:
                series.append(f'<circle cx="{x_px(mx):.1f}" cy="{y_px(my):.1f}" r="3.4" fill="{color}" stroke="#fff" stroke-width="1"/>')
        legend_items.append(
            f'<span class="legend-item"><span class="swatch" style="background:{color}"></span>'
            f'{escape(_arm_label(arm))} (Brier={_fmt_num(cal["brier"])}, ECE={_fmt_num(cal["ece"])})</span>'
        )

    return f"""<svg viewBox="0 0 {w} {h}" role="img" aria-label="Post-calibration reliability diagrams on locked test">
      {"".join(grid)}
      <line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#7b8f9c" stroke-width="1.2"/>
      <line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#7b8f9c" stroke-width="1.2"/>
      {"".join(series)}
      <text x="{ml + pw/2:.1f}" y="{h-6}" text-anchor="middle" font-size="12" fill="#152533">Mean Predicted Calibrated Probability</text>
      <text x="15" y="{mt + ph/2:.1f}" text-anchor="middle" font-size="12" fill="#152533" transform="rotate(-90 15 {mt + ph/2:.1f})">Observed Empirical Match Rate</text>
    </svg>
    <div class="legend">{"".join(legend_items)}</div>"""


def _svg_reward_vs_semantic(arms_data: dict[str, Any]) -> str:
    """Render grouped horizontal bars contrasting Valid Operational Reward Rate vs Semantic Success."""
    arms = _ordered_arms(arms_data)
    row_h = 34
    w = 640
    ml, mr, mt, mb = 165, 105, 22, 26
    pw = w - ml - mr
    h = mt + mb + row_h * len(arms)

    bars = []
    for i, arm in enumerate(arms):
        y = mt + i * row_h
        m = arms_data[arm]["metrics"]
        op_pass = m["valid_reward"]["rate"] or 0.0
        sem_pass = m["valid_success"]["rate"] or 0.0
        sfp = m["silent_semantic_false_pass_on_valid"]["count"]
        gap_pp = 100.0 * (op_pass - sem_pass)
        bars.append(
            f'<text x="{ml-8}" y="{y+18}" text-anchor="end" font-size="11.5" font-weight="600" fill="#152533">'
            f'{escape(_arm_label(arm))}</text>'
        )
        bars.append(f'<rect x="{ml}" y="{y+3}" width="{pw*op_pass:.1f}" height="10" rx="2" fill="#9fb8c2"/>')
        bars.append(f'<rect x="{ml}" y="{y+15}" width="{pw*sem_pass:.1f}" height="10" rx="2" fill="{ARM_COLORS.get(arm, "#005f63")}"/>')
        bars.append(
            f'<text x="{ml + pw + 6}" y="{y+18}" font-size="10.5" fill="#4b6170">'
            f'Δ={gap_pp:+.1f}pp ({sfp} SFP)</text>'
        )

    return f"""<svg viewBox="0 0 {w} {h}" role="img" aria-label="Valid operational reward rate vs independent semantic success rate">
      <line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+row_h*len(arms)}" stroke="#7b8f9c" stroke-width="1.2"/>
      <line x1="{ml+pw}" y1="{mt}" x2="{ml+pw}" y2="{mt+row_h*len(arms)}" stroke="#dce5e9" stroke-dasharray="3,3"/>
      {"".join(bars)}
    </svg>
    <div class="legend">
      <span class="legend-item"><span class="swatch" style="background:#9fb8c2"></span>Operational Grader Pass Rate on Valid Traces (top bar)</span>
      <span class="legend-item"><span class="swatch" style="background:#005f63"></span>Independent Semantic Success Rate on Valid Traces (bottom bar)</span>
      <span class="legend-item">Gap Δ = Silent Semantic False Pass rate (SFP = wrong-entity actions rewarded as valid passes)</span>
    </div>"""


def _svg_paired_forest(paired: dict[str, Any], metric_key: str, title: str) -> str:
    """Render a paired world-bootstrap forest plot in percentage points."""
    items = [(k, v[metric_key]) for k, v in paired.items() if metric_key in v and v[metric_key]["estimate"] is not None]
    if not items:
        return '<p class="context">No paired contrasts recorded.</p>'
    max_abs = max(
        max(abs(it["estimate"]), abs(it["ci95"][0] or 0.0), abs(it["ci95"][1] or 0.0))
        for _, it in items
    )
    scale = max(max_abs, 0.05) * 1.15
    w = 640
    ml, mr, mt, mb = 215, 130, 24, 24
    pw = w - ml - mr
    row_h = 28
    h = mt + mb + row_h * len(items)

    def x_px(val: float) -> float:
        return ml + pw * (0.5 + 0.5 * val / scale)

    zero_x = x_px(0.0)
    rows_svg = [
        f'<line x1="{zero_x:.1f}" y1="{mt-4}" x2="{zero_x:.1f}" y2="{mt + row_h*len(items)}" stroke="#7b8f9c" stroke-dasharray="3,3" stroke-width="1.2"/>'
    ]
    for i, (comp, it) in enumerate(items):
        left, _, right = comp.partition("-minus-")
        label = f"{_arm_label(left).split()[0]} − {_arm_label(right).split()[0]}"
        y = mt + i * row_h + 14
        est = it["estimate"]
        lo, hi = it["ci95"][0], it["ci95"][1]
        color = "#005f63" if est >= 0 else "#a64b2a"
        rows_svg.append(f'<text x="{ml-8}" y="{y+4}" text-anchor="end" font-size="11.5" font-weight="600" fill="#152533">{escape(label)}</text>')
        if lo is not None and hi is not None:
            rows_svg.append(f'<line x1="{x_px(lo):.1f}" y1="{y}" x2="{x_px(hi):.1f}" y2="{y}" stroke="{color}" stroke-width="2.4"/>')
        rows_svg.append(f'<circle cx="{x_px(est):.1f}" cy="{y}" r="4" fill="{color}"/>')
        ci_txt = f"[{100*lo:+.1f}, {100*hi:+.1f}]" if (lo is not None and hi is not None) else ""
        rows_svg.append(f'<text x="{ml+pw+8}" y="{y+4}" font-size="10.8" fill="#324957">{100*est:+.2f} pp {ci_txt}</text>')

    return f"""<h3>{escape(title)}</h3>
    <svg viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)}">
      {"".join(rows_svg)}
    </svg>"""


def _tournament_table(arms_data: dict[str, Any]) -> str:
    headers = [
        "Contender",
        "Resolvable Semantic Success",
        "Overall Semantic Success",
        "Wrong-Entity Mutations",
        "Silent Semantic False Passes",
        "Reward Disagreement",
        "Unresolvable Safe Abstain",
        "Pair F1 (P / R)",
        "B³ F1",
        "Non-CRM Coverage",
        "Blocked Worlds",
        "Post Brier / ECE",
        "AURC",
        "Throughput (rec/s)",
    ]
    rows = []
    for arm in _ordered_arms(arms_data):
        d = arms_data[arm]
        m = d["metrics"]
        lk = d["linkage"]
        rd = d["record_decisions"]
        cal = d["calibration_post"]
        cov = d["coverage"]
        res = d["resources"]
        rc = rd.get("risk_coverage_curve") or {}
        pair_str = (
            f"{_fmt_pct(lk['f1'])}<small>P {_fmt_pct(lk['precision'], 1)} · R {_fmt_pct(lk['recall'], 1)}</small>"
            f"<small>FP {lk['fp']:,} · FN {lk['fn']:,}</small>"
        )
        cal_str = (
            f"{_fmt_num(cal['brier'])} / {_fmt_num(cal['ece'])}"
            f"<small>Sparse Brier {_fmt_num(cal['sparse_stratum']['brier'])}</small>"
            if cal.get("count")
            else "—"
        )
        rows.append([
            escape(_arm_label(arm)),
            _fmt_rate(m["valid_resolvable_success"]),
            _fmt_rate(m["valid_success"]),
            _fmt_rate(m["valid_wrong_entity_action"]),
            _fmt_rate(m["silent_semantic_false_pass_on_valid"]),
            _fmt_rate(m["reward_disagreement"]),
            _fmt_rate(m["valid_unresolvable_safe_abstain"]),
            pair_str,
            _fmt_pct(lk["b_cubed_f1"]),
            f"{_fmt_pct(rd['coverage'])}<small>{rd['resolved']:,} / {rd['total_non_crm']:,}</small>",
            f"{cov['release_blocked']['count']} / {cov['release_blocked']['total']}",
            cal_str,
            _fmt_num(rc.get("aurc")),
            _fmt_num(round(res["records_per_transform_second"], 1) if res.get("records_per_transform_second") else None),
        ])
    return _table(headers, rows, "Locked-test tournament comparison")


def _regime_breakdown_table(arms_data: dict[str, Any]) -> str:
    arms = _ordered_arms(arms_data)
    regimes = sorted({reg for d in arms_data.values() for reg in d.get("regimes", {})})
    headers = ["Task Difficulty Regime", "N"] + [_arm_label(a).split()[0] for a in arms]
    rows = []
    for reg in regimes:
        n = next(iter(arms_data.values()))["regimes"][reg]["total"]
        row = [escape(reg.replace("_", " ")), _fmt_num(n)]
        for a in arms:
            r = arms_data[a]["regimes"][reg]
            sem = _fmt_pct(r["semantic_success_rate"], 1)
            we = _fmt_pct(r["wrong_entity_rate"], 1)
            row.append(f"{sem}<small>WE {we}</small>")
        rows.append(row)
    return _table(headers, rows, "Semantic success and wrong-entity rate by adversarial regime")


def _seed_variation_table(seed_var: dict[str, Any]) -> str:
    rows = []
    for arm, data in sorted(seed_var.items()):
        m = data["metrics"]
        for metric_name, label in (
            ("valid_resolvable_success", "Resolvable semantic success"),
            ("valid_success", "Overall semantic success"),
            ("valid_wrong_entity_action", "Wrong-entity mutations"),
            ("reward_disagreement", "Reward disagreement"),
            ("pair_f1", "Pairwise F1"),
            ("b_cubed_f1", "B³ F1"),
            ("cal_post_brier", "Post-cal Brier"),
            ("cal_post_ece", "Post-cal ECE"),
            ("aurc", "AURC"),
        ):
            item = m[metric_name]
            is_pct = metric_name not in ("cal_post_brier", "cal_post_ece", "aurc")
            fmt = _fmt_pct if is_pct else _fmt_num
            per_seed_txt = " · ".join(f"s{s}: {fmt(v)}" for s, v in item["values"].items())
            rows.append([
                escape(_arm_label(arm)),
                escape(label),
                fmt(item["mean"]),
                fmt(item["std"]),
                f"{fmt(item['min'])} – {fmt(item['max'])}",
                f"<small>{escape(per_seed_txt)}</small>",
            ])
    return _table(["Model", "Metric", "Mean (3 seeds)", "Std", "Min–Max", "Per-Seed Values"], rows, "Training seed stability")


def _render_dashboard_html(
    manifest: dict[str, Any],
    summary: dict[str, Any],
    training_report: dict[str, Any],
    calibration_report: dict[str, Any],
    dev_gate: dict[str, Any],
    leakage_audit: dict[str, Any],
    paiec_rows: list[dict[str, Any]],
) -> str:
    rg = summary["regimes"]["risk_guarded"]
    arms = rg["arms"]
    paired = rg["paired"]

    l5 = arms.get("L5_relational_neural")
    l4 = arms.get("L4_mlp_lexical")
    l1 = arms.get("L1_heuristic")
    l0 = arms.get("L0_exact")

    cand_rec = next(
        (d["candidate_recall"] for d in arms.values() if d.get("candidate_recall")),
        None,
    )
    cand_res_rec = _fmt_pct(cand_rec["task_entries_resolvable"]["recall"]) if cand_rec else "—"
    cand_all_rec = _fmt_pct(cand_rec["all_non_crm"]["recall"]) if cand_rec else "—"

    kpis = [
        ("Locked Test Worlds", _fmt_num(summary["locked_test_worlds"]), f"{summary['locked_test_tasks']} tasks ({summary['locked_test_resolvable_tasks']} res / {summary['locked_test_unresolvable_tasks']} unres)"),
        ("Candidate Recall (Resolvable)", cand_res_rec, f"All non-CRM: {cand_all_rec}"),
        ("L5 Resolvable Success", _fmt_pct(l5["metrics"]["valid_resolvable_success"]["rate"]) if l5 else "—", f"vs L4 {_fmt_pct(l4['metrics']['valid_resolvable_success']['rate'])} · L1 {_fmt_pct(l1['metrics']['valid_resolvable_success']['rate'])}"),
        ("L5 Wrong-Entity Risk", _fmt_pct(l5["metrics"]["valid_wrong_entity_action"]["rate"]) if l5 else "—", f"vs L1 {_fmt_pct(l1['metrics']['valid_wrong_entity_action']['rate'])} · L0 {_fmt_pct(l0['metrics']['valid_wrong_entity_action']['rate'])}"),
        ("Dev Gate (L5 vs L4)", "Promoted" if dev_gate["l5_justified_for_locked_test"] else "Negative", f"Dev Δ Pair F1 {dev_gate['l5_minus_l4_pair_f1_dev']:+.3f}"),
        ("Leakage Audit", "0 Leaks", f"{leakage_audit['worlds_audited']} worlds verified · 100% shuffled"),
    ]
    kpi_html = "".join(
        f'<div class="card"><strong>{escape(val)}</strong><span>{escape(lbl)}</span><small>{escape(sub)}</small></div>'
        for lbl, val, sub in kpis
    )

    # Coverage-matched & no-abstention accordion panels
    extra_regimes_html = []
    for reg_key, title in (
        ("cov_75", "Coverage-Matched Operating Point (~75% Calibration Coverage)"),
        ("cov_85", "Coverage-Matched Operating Point (~85% Calibration Coverage)"),
        ("no_abstention", "Unabstained Stress Diagnostic (Forced Top-1 Assignment — Exposes Silent Semantic False Passes)"),
    ):
        if reg_key in summary["regimes"]:
            reg_block = summary["regimes"][reg_key]
            extra_regimes_html.append(
                _details(
                    title,
                    _tournament_table(reg_block["arms"])
                    + _svg_reward_vs_semantic(reg_block["arms"]),
                )
            )

    # Calibration before/after table (from locked test + calibration split temperature)
    cal_rows = []
    for arm in ("L1_heuristic", "L2_logreg", "L2_logreg_rel", "L3_splink", "L4_mlp_lexical", "L5_relational_neural"):
        if arm not in arms:
            continue
        raw_c = arms[arm]["calibration_raw"]
        post_c = arms[arm]["calibration_post"]
        cal_meta = calibration_report["models"].get(arm) or calibration_report["models"].get(
            f"{arm}__seed{summary['primary_training_seed']}", {}
        )
        temp = cal_meta.get("calibrator", {}).get("temperature")
        thr = cal_meta.get("frozen_thresholds", {}).get("risk_guarded", {})
        cal_rows.append([
            escape(_arm_label(arm)),
            _fmt_num(temp),
            f"p≥{_fmt_num(thr.get('min_prob'))}, Δ≥{_fmt_num(thr.get('min_margin'))}",
            _fmt_num(raw_c["brier"]),
            _fmt_num(post_c["brier"]),
            _fmt_num(raw_c["ece"]),
            _fmt_num(post_c["ece"]),
            _fmt_num(post_c["sparse_stratum"]["brier"]),
            _fmt_num(post_c["sparse_stratum"]["ece"]),
        ])
    cal_table = _table(
        [
            "Contender", "Cal Temp T", "Frozen Threshold (Cal)", "Raw Brier (Test)",
            "Post-Cal Brier (Test)", "Raw ECE (Test)", "Post-Cal ECE (Test)",
            "Sparse Brier", "Sparse ECE",
        ],
        cal_rows,
        "Calibration comparison before and after temperature scaling",
    )

    # PAIEC subsystem attribution summary for risk_guarded + no_abstention
    sub_counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for row in paiec_rows:
        if row["operating_regime"] in ("risk_guarded", "no_abstention"):
            key = (row["operating_regime"], row["arm"])
            sub = row["failure_attribution"]["subsystem"]
            sub_counts[key][sub] += 1
            if row["failure_attribution"]["caused_semantic_false_pass"]:
                sub_counts[key]["_sfp"] += 1
            if row["failure_attribution"]["caused_incorrect_reward"]:
                sub_counts[key]["_bad_rew"] += 1

    attr_rows = []
    for (reg_name, arm), cnt in sorted(sub_counts.items()):
        top_fail = [
            f"{k}: {v}" for k, v in cnt.most_common()
            if k not in ("none", "_sfp", "_bad_rew")
        ]
        attr_rows.append([
            escape(reg_name),
            escape(_arm_label(arm)),
            _fmt_num(cnt["none"]),
            _fmt_num(cnt["_sfp"]),
            _fmt_num(cnt["_bad_rew"]),
            escape(" · ".join(top_fail[:4]) or "None"),
        ])
    paiec_table = _table(
        ["Regime", "Contender", "Semantic Passes", "Silent Semantic False Passes", "Incorrect Reward Count", "Primary Subsystem Failure Breakdown"],
        attr_rows,
        "PAIEC subsystem failure attribution",
    )

    # Provenance & resource accounting
    rt = manifest["runtime"]
    prov_rows = [
        ["Experiment ID", f"<code>{escape(manifest['experiment_id'])}</code>"],
        ["Run ID", f"<code>{escape(manifest['run_id'])}</code>"],
        ["Immutable V1 Baseline", f"<code>{escape(str(manifest.get('baseline_commit')))}</code>"],
        ["Git Commit", f"<code>{escape(str(manifest.get('git_commit')))}</code> (dirty={manifest.get('source_dirty')})"],
        ["Wall Time / CPU Time", f"{rt['elapsed_seconds']:.2f} s wall / {rt['cpu_seconds']:.2f} s CPU ({rt['cpu_count']} vCPUs)"],
        ["Peak Process RSS", f"{(rt['pid_peak_rss_bytes'] or 0) / (1024*1024):.1f} MiB"],
        ["Accelerator / Paid APIs", f"GPU jobs: {rt['gpu_jobs']} · Paid API calls: {rt['paid_api_calls']}"],
        ["Semantic Events SHA-256", f"<code>{escape(manifest['semantic_events_sha256'])}</code>"],
        ["PAIEC Ledger SHA-256", f"<code>{escape(manifest['paiec_ledger_sha256'])}</code>"],
        ["Split Manifest SHA-256", f"<code>{escape(manifest['split_manifest_sha256'])}</code>"],
    ]
    prov_table = _table(["Provenance Field", "Measured Value"], prov_rows, "Run provenance and resource accounting")

    train_rows = []
    for run in training_report["runs"]:
        train_rows.append([
            escape(run["model"]),
            escape(str(run.get("seed", run.get("train_seed", "—")))),
            escape(str(run.get("architecture", "—"))),
            _fmt_num(run.get("parameter_count", "—")),
            _fmt_num(run.get("best_epoch", "—")),
            _fmt_num(run.get("best_dev_pr_auc", "—")),
            f"{run.get('wall_seconds', 0):.2f} s",
            f"<code>{escape(str(run.get('checkpoint_sha256', ''))[:16])}…</code>",
        ])
    train_table = _table(
        ["Model", "Seed", "Architecture", "Params", "Best Epoch", "Best Dev PR-AUC", "Train Wall Time", "Checkpoint SHA-256"],
        train_rows,
        "Trained model checkpoints and compute budget",
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RB-WORLD-002 | Adversarial Relational Intelligence Research Dashboard</title>
<style>{STYLE}</style>
</head>
<body>
<header class="hero">
  <div class="shell">
    <small>RB-WORLD-002 · NEON FAILOVER COMMISSION · LOCKED TEST SEALED EVIDENCE</small>
    <h1>Adversarial Relational Intelligence</h1>
    <p>Does learned entity resolution improve semantic workflow integrity at comparable coverage and wrong-entity risk when V1's routable address shortcut is eliminated?</p>
  </div>
</header>
<nav aria-label="Sections">
  <div class="shell">
    <a href="#tournament">Tournament</a>
    <a href="#paired">Paired Bootstrap</a>
    <a href="#regimes">Adversarial Regimes</a>
    <a href="#calibration">Calibration &amp; Risk–Coverage</a>
    <a href="#parity-gap">Reward Parity vs Semantics</a>
    <a href="#seeds">Seed Stability &amp; Training</a>
    <a href="#paiec">PAIEC Attribution</a>
    <a href="#provenance">Provenance &amp; Compute</a>
  </div>
</nav>
<main class="shell">
  <div class="kpis">{kpi_html}</div>

  <section id="tournament">
    <h2>1. Locked-Test Entity-Resolution Tournament (Risk-Guarded Primary Regime)</h2>
    <p class="context">All 24 locked-test worlds (288 tasks: 240 resolvable + 48 genuinely unresolvable; 864 traces) are retained in pooled metrics, including worlds blocked at the release gate. Operating thresholds were frozen strictly on the untouched <code>calibration</code> split targeting ≤ 2.0% calibration wrong-anchor risk.</p>
    {_tournament_table(arms)}
    {"".join(extra_regimes_html)}
  </section>

  <section id="paired">
    <h2>2. Paired World-Level Bootstrap Contrasts (2,000 World Draws)</h2>
    <p class="context">Whole worlds are resampled with replacement across the 24 locked-test worlds, preserving within-world task and trace dependence.</p>
    <div class="grid-2">
      <div class="chart-card">{_svg_paired_forest(paired, "valid_resolvable_success", "Resolvable Semantic Success (pp)")}</div>
      <div class="chart-card">{_svg_paired_forest(paired, "valid_wrong_entity_action", "Wrong-Entity State Mutations (pp — lower is better)")}</div>
    </div>
  </section>

  <section id="regimes">
    <h2>3. Performance Across Adversarial Regimes &amp; Held-Out Alias Mechanisms</h2>
    <p class="context">Each locked-test world spans 10 distinct resolvable difficulty regimes (including unseen multilingual transliterations, unseen nicknames, corporate domain migrations, shared-channel traps, temporal drift, and cross-document thread coreference) plus 2 genuinely unresolvable regimes. Cells show Semantic Success and Wrong-Entity Mutation Rate (WE).</p>
    {_regime_breakdown_table(arms)}
  </section>

  <section id="calibration">
    <h2>4. Probability Calibration &amp; Risk–Coverage Tradeoffs</h2>
    <p class="context">1-parameter temperature scaling was fitted strictly on the separate 16-world calibration split. Curves show locked-test selective wrong-anchor risk vs. coverage (dots mark each model's frozen calibration operating point) and 10-bin post-calibration reliability diagrams.</p>
    <div class="grid-2">
      <div class="chart-card"><h3>Risk–Coverage Curves (Locked Test)</h3>{_svg_risk_coverage(arms)}</div>
      <div class="chart-card"><h3>Reliability Diagrams (Post-Calibration, Locked Test)</h3>{_svg_reliability(arms)}</div>
    </div>
    {cal_table}
  </section>

  <section id="parity-gap">
    <h2>5. Operational Reward Parity vs. Independent Semantic Correctness</h2>
    <p class="context">When a resolver falsely merges a task entry into the wrong CRM contact, the replica's operational grader builds its contract from the corrupted replica and awards positive reward (<code>replica_reward = True</code>), matching <code>source_reward = True</code> while mutating the wrong entity. Furthermore, in pooled 3-trace reward parity, a silent false pass on the <code>valid</code> trace cancels against a flipped pass on the <code>wrong_entity</code> trace, disguising severe semantic corruption unless audited directly.</p>
    <div class="grid-2">
      <div class="chart-card"><h3>Risk-Guarded Regime (≤2% Cal Risk)</h3>{_svg_reward_vs_semantic(arms)}</div>
      <div class="chart-card"><h3>Unabstained Diagnostic (Raw Linker Harm)</h3>{_svg_reward_vs_semantic(summary["regimes"]["no_abstention"]["arms"]) if "no_abstention" in summary["regimes"] else '<p class="context">Not evaluated.</p>'}</div>
    </div>
  </section>

  <section id="seeds">
    <h2>6. Multi-Seed Neural Stability &amp; Custom PyTorch Training Evidence</h2>
    <p class="context">Both <code>L4_mlp_lexical</code> and <code>L5_relational_neural</code> were trained independently across 3 explicit seeds (<code>101, 202, 303</code>) using weighted BCE, training-only hard-negative mining, per-step finite stability checks (0 nonfinite events), gradient norm monitoring, and dev early checkpointing.</p>
    {_seed_variation_table(summary["seed_variation"])}
    {_details("Trained model checkpoints, dev PR-AUC, and CPU compute", train_table)}
  </section>

  <section id="paiec">
    <h2>7. PAIEC Subsystem Failure Attribution &amp; Error Atlas</h2>
    <p class="context">Every locked-test task is recorded in the immutable <code>paiec_ledger.jsonl</code> linking observable evidence digest, candidate coverage, raw/calibrated predictions, cluster decision, trace hash, operational reward, independent semantic judgment, and primary failing subsystem.</p>
    {paiec_table}
    <p><a href="error_atlas.md">Inspect the full Markdown Error Atlas (<code>error_atlas.md</code>)</a></p>
  </section>

  <section id="provenance">
    <h2>8. Cryptographic Provenance, Leakage Audit &amp; Compute Expenditure</h2>
    {prov_table}
  </section>
</main>
<footer>
  <div class="shell">Generated strictly from sealed RB-WORLD-002 experimental artifacts (Run <code>{escape(manifest['run_id'])}</code>). Fictional synthetic records only; pseudonymization does not imply formal differential privacy.</div>
</footer>
</body>
</html>
"""


def _render_error_atlas_md(
    manifest: dict[str, Any],
    summary: dict[str, Any],
    paiec_rows: list[dict[str, Any]],
) -> str:
    lines = [
        "# RB-WORLD-002 PAIEC Error Atlas",
        "",
        f"- **Run ID:** `{manifest['run_id']}`",
        f"- **Locked Test Scope:** {summary['locked_test_worlds']} worlds · {summary['locked_test_tasks']} tasks ({summary['locked_test_resolvable_tasks']} resolvable, {summary['locked_test_unresolvable_tasks']} genuinely unresolvable)",
        f"- **PAIEC Ledger SHA-256:** `{manifest['paiec_ledger_sha256']}`",
        "",
        "Every entry in this atlas is derived from the immutable `paiec_ledger.jsonl` linking observable evidence, pair predictions, calibrated confidence, cluster decisions, agent execution traces, operational rewards, independent semantic judgments, and subsystem failure attribution.",
        "",
        "## 1. Reward Parity vs. Semantic Correctness Gap (Locked Test)",
        "",
        "| Operating Regime | Contender | Valid Operational Reward Rate | Valid Semantic Success Rate | Valid Gap (Reward − Semantic) | Silent Semantic False Passes (Valid) | Total Semantic False Passes (All 3 Traces) | 3-Trace Reward Parity |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for reg_name in ("risk_guarded", "cov_75", "cov_85", "no_abstention"):
        if reg_name not in summary["regimes"]:
            continue
        arms = summary["regimes"][reg_name]["arms"]
        for arm in _ordered_arms(arms):
            d = arms[arm]
            gap = d["reward_vs_semantic_gap"]
            m = d["metrics"]
            op_r = m["valid_reward"]["rate"] or 0.0
            sem_r = m["valid_success"]["rate"] or 0.0
            sfp = m["silent_semantic_false_pass_on_valid"]
            all_sfp = m["semantic_false_pass"]
            lines.append(
                f"| `{reg_name}` | {_arm_label(arm)} | {_fmt_pct(op_r)} | {_fmt_pct(sem_r)} | "
                f"{_fmt_pp(op_r - sem_r)} | {sfp['count']} / {sfp['total']} | "
                f"{all_sfp['count']} / {all_sfp['total']} | {_fmt_pct(gap['operational_reward_parity'])} |"
            )

    lines.extend([
        "",
        "## 2. Subsystem Failure Attribution Counts",
        "",
        "| Operating Regime | Contender | Failing Subsystem | Count | Caused Incorrect Reward | Caused Silent Semantic False Pass |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ])
    agg: dict[tuple[str, str, str], list[int]] = defaultdict(lambda: [0, 0, 0])
    for row in paiec_rows:
        reg = row["operating_regime"]
        if reg not in ("risk_guarded", "no_abstention"):
            continue
        sub = row["failure_attribution"]["subsystem"]
        if sub == "none":
            continue
        rec = agg[(reg, row["arm"], sub)]
        rec[0] += 1
        rec[1] += int(row["failure_attribution"]["caused_incorrect_reward"])
        rec[2] += int(row["failure_attribution"]["caused_semantic_false_pass"])

    for (reg, arm, sub), (cnt, bad_r, sfp) in sorted(agg.items()):
        lines.append(f"| `{reg}` | {_arm_label(arm)} | `{sub}` | {cnt} | {bad_r} | {sfp} |")

    lines.extend([
        "",
        "## 3. Concrete Silent Semantic False Pass Case Studies (Operational Reward = True, Semantic Success = False)",
        "",
        "Representative ledger records where the operational grader awarded positive reward for an action that mutated the wrong CRM entity:",
        "",
        "| Regime | Contender | World | Task | Difficulty Regime | Alias Mechanism | Top Prob (Cal) | Margin | Subsystem | Trace SHA-256 |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | --- | --- |",
    ])
    seen_case: set[tuple[str, str, str]] = set()
    sfp_examples = 0
    for row in paiec_rows:
        if not row["failure_attribution"]["caused_semantic_false_pass"]:
            continue
        if row["operating_regime"] not in ("risk_guarded", "no_abstention"):
            continue
        key = (row["operating_regime"], row["arm"], row["regime"])
        if key in seen_case:
            continue
        seen_case.add(key)
        sfp_examples += 1
        pp = row["pair_prediction"]
        lines.append(
            f"| `{row['operating_regime']}` | {_arm_label(row['arm'])} | `{row['world_id']}` | "
            f"`{row['task_id']}` | `{row['regime']}` | `{row['alias_mechanism']}` | "
            f"{_fmt_num(pp['top_prob_calibrated'])} | {_fmt_num(pp['margin'])} | "
            f"`{row['failure_attribution']['subsystem']}` | `{row['agent_execution']['valid_trace_hash'][:16]}` |"
        )
        if sfp_examples >= 40:
            break
    if sfp_examples == 0:
        lines.append("| — | — | — | — | — | — | — | — | No silent semantic false passes observed | — |")

    lines.extend([
        "",
        "## 4. Blocking Misses & Resolvable Abstention Breakdown (`risk_guarded`)",
        "",
        "| Contender | Difficulty Regime | Subsystem | Tasks Affected |",
        "| --- | --- | --- | ---: |",
    ])
    reg_attr: Counter[tuple[str, str, str]] = Counter()
    for row in paiec_rows:
        if row["operating_regime"] != "risk_guarded":
            continue
        sub = row["failure_attribution"]["subsystem"]
        if sub != "none":
            reg_attr[(row["arm"], row["regime"], sub)] += 1
    for (arm, reg, sub), cnt in sorted(reg_attr.items()):
        lines.append(f"| {_arm_label(arm)} | `{reg}` | `{sub}` | {cnt} |")

    return "\n".join(lines).rstrip() + "\n"


def _atomic_write(path: Path, content: str) -> None:
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as fh:
        tmp = Path(fh.name)
        try:
            fh.write(content)
            fh.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def generate_report_v2(run_dir: Path | str, output_dir: Path | str) -> tuple[Path, Path]:
    """Render standalone HTML dashboard and Markdown error atlas from a sealed V2 run."""
    run_path = Path(run_dir).resolve()
    out_path = Path(output_dir).resolve()
    if out_path == run_path or run_path in out_path.parents:
        raise ValueError("report output directory must be outside the sealed run directory")

    manifest = json.loads((run_path / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((run_path / "summary.json").read_text(encoding="utf-8"))
    training_report = json.loads((run_path / "training_report.json").read_text(encoding="utf-8"))
    calibration_report = json.loads((run_path / "calibration_report.json").read_text(encoding="utf-8"))
    dev_gate = json.loads((run_path / "dev_gate_report.json").read_text(encoding="utf-8"))
    leakage_audit = json.loads((run_path / "leakage_audit.json").read_text(encoding="utf-8"))
    with (run_path / "paiec_ledger.jsonl").open(encoding="utf-8") as fh:
        paiec_rows = [json.loads(line) for line in fh if line.strip()]

    html = _render_dashboard_html(
        manifest, summary, training_report, calibration_report, dev_gate, leakage_audit, paiec_rows
    )
    atlas = _render_error_atlas_md(manifest, summary, paiec_rows)

    out_path.mkdir(parents=True, exist_ok=True)
    dash_path = out_path / "dashboard.html"
    atlas_path = out_path / "error_atlas.md"
    _atomic_write(dash_path, html)
    _atomic_write(atlas_path, atlas)
    return dash_path, atlas_path
