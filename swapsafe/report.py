"""Single-file HTML report (no external assets), plus estimate.json for machines and CI gates."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path

import numpy as np

from swapsafe.analysis import examples
from swapsafe.workspace import Workspace

CSS = """
:root{--fg:#1c1917;--mut:#78716c;--line:#e7e5e4;--bg:#fafaf9;--good:#15803d;--bad:#b91c1c;--neu:#a16207;--a:#57534e;--b:#1d4ed8}
*{box-sizing:border-box}body{margin:0;font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif;color:var(--fg);background:var(--bg)}
main{max-width:980px;margin:0 auto;padding:32px 24px 64px}h1{font-size:24px;margin:0 0 4px;letter-spacing:-.01em;overflow-wrap:anywhere}
h2{font-size:17px;margin:36px 0 10px;padding-top:8px;border-top:1px solid var(--line)}.mut{color:var(--mut)}
.v{border-radius:12px;padding:18px 20px;margin:20px 0;background:#fff;border:1px solid var(--line);border-left-width:6px}
.v.good{border-left-color:var(--good)}.v.bad{border-left-color:var(--bad)}.v.neutral{border-left-color:var(--neu)}
.v .h{font-size:22px;font-weight:650}.v ul{margin:10px 0 0;padding-left:20px}
table{border-collapse:collapse;width:100%;font-size:13.5px;background:#fff;border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{background:#f5f5f4;font-weight:600}
td.n{text-align:right;font-variant-numeric:tabular-nums}.pill{display:inline-block;padding:1px 8px;border-radius:99px;font-size:12px;white-space:nowrap}
.regression{background:#fee2e2;color:var(--bad)}.improvement{background:#dcfce7;color:var(--good)}
.suspected{background:#fef3c7;color:var(--neu)}.none{background:#f5f5f4;color:var(--mut)}
.ex{background:#fff;border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:10px 0}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:14px;font-size:13px}.cols ol{margin:4px 0;padding-left:18px}
.g{font-size:11px;padding:0 5px;border-radius:4px;background:#f5f5f4;margin-left:4px}
.kpi{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.kpi div{background:#fff;border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.kpi b{display:block;font-size:20px}code{background:#f5f5f4;padding:1px 5px;border-radius:4px;font-size:13px}
svg text{font:12px system-ui,sans-serif;fill:var(--fg)}
"""


def _f(x, d=3, sign=True) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def forest(rows: list[tuple[str, float, float, float, str]], width: int = 900, label_w: int = 300) -> str:
    """rows: (label, est, lo, hi, color). Horizontal CIs around a zero line."""
    rows = [r for r in rows if all(np.isfinite([r[1], r[2], r[3]]))]
    if not rows:
        return ""
    lo = min(min(r[2] for r in rows), 0)
    hi = max(max(r[3] for r in rows), 0)
    pad = (hi - lo) * 0.08 or 0.01
    lo, hi = lo - pad, hi + pad
    rh, top = 26, 22
    h = top + rh * len(rows) + 10
    x = lambda v: label_w + (v - lo) / (hi - lo) * (width - label_w - 20)  # noqa: E731
    out = [f'<svg viewBox="0 0 {width} {h}" width="100%" role="img">']
    out.append(f'<line x1="{x(0):.1f}" y1="{top - 8}" x2="{x(0):.1f}" y2="{h - 6}" stroke="#a8a29e" stroke-dasharray="3 3"/>')
    out.append(f'<text x="{x(0):.1f}" y="12" text-anchor="middle" fill="#78716c">0 (no change)</text>')
    out.append(f'<text x="{label_w}" y="12" fill="#78716c">← B worse</text>')
    out.append(f'<text x="{width - 20}" y="12" text-anchor="end" fill="#78716c">B better →</text>')
    for i, (lab, e, a, b, col) in enumerate(rows):
        y = top + i * rh + rh / 2
        out.append(f'<text x="{label_w - 10}" y="{y + 4:.1f}" text-anchor="end">{html.escape(lab[:46])}</text>')
        out.append(f'<line x1="{x(a):.1f}" y1="{y:.1f}" x2="{x(b):.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="3" stroke-linecap="round"/>')
        out.append(f'<circle cx="{x(e):.1f}" cy="{y:.1f}" r="5" fill="{col}"/>')
        out.append(f'<text x="{x(b) + 8:.1f}" y="{y + 4:.1f}" fill="#78716c">{_f(e)}</text>')
    out.append("</svg>")
    return "".join(out)


def _pill(status: str) -> str:
    cls = {"regression": "regression", "improvement": "improvement"}.get(status, "suspected" if status.startswith("suspected") else "none")
    return f'<span class="pill {cls}">{html.escape(status)}</span>'


def render(ws: Workspace, res: dict) -> str:
    esc = html.escape
    o = res["overall"]
    v = res["verdict"]
    m = res["metric"]
    ppi = o["ppi"]
    parts = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>swapsafe: {esc(res['model_a'])} → {esc(res['model_b'])}</title><style>{CSS}</style></head><body><main>"]
    parts.append(f"<h1>{esc(res['model_a'])} → {esc(res['model_b'])}</h1>")
    parts.append(f"<div class='mut'>Metric {esc(m)} on {res['queries']:,} queries · judge {esc(res['judge'] or 'none')} · "
                 f"{res['human_labeled_queries']} human-labeled queries · {int((1 - res['alpha']) * 100)}% intervals</div>")

    ci = f"{_f(ppi['est'])} {esc(m)} [{_f(ppi['lo'])}, {_f(ppi['hi'])}]" if np.isfinite(ppi["est"]) else ""
    parts.append(f"<div class='v {v['tone']}'><div class='h'>{esc(v['headline'])}</div><div>{ci}</div>"
                 f"<div class='mut'>{esc(v['basis'])}</div>")
    if v["warnings"]:
        parts.append("<ul>" + "".join(f"<li>{esc(w)}</li>" for w in v["warnings"]) + "</ul>")
    parts.append("</div>")

    a, b = o["a"], o["b"]
    d = res["diagnostics"]
    parts.append("<div class='kpi'>"
                 f"<div><span class='mut'>A {esc(m)}</span><b>{_f(a['est'], sign=False)}</b></div>"
                 f"<div><span class='mut'>B {esc(m)}</span><b>{_f(b['est'], sign=False)}</b></div>"
                 f"<div><span class='mut'>Queries whose top result changes</span><b>{d['top1_changed']:.0%}</b></div>"
                 f"<div><span class='mut'>Queries with &lt;50% overlap</span><b>{d['heavily_changed']:.0%}</b></div></div>")

    # overall estimators
    parts.append("<h2>How sure are we? Three ways to estimate the difference</h2>")
    rows = []
    if o["judge_only"]:
        jo = o["judge_only"]
        rows.append((f"LLM judge only ({res['judged_queries']:,} queries)", jo["est"], jo["lo"], jo["hi"], "#a16207"))
    ho = o["human_only"]
    rows.append((f"Humans only ({res['human_labeled_queries']} queries)", ho["est"], ho["lo"], ho["hi"], "#57534e"))
    rows.append(("PPI: judge corrected by humans", ppi["est"], ppi["lo"], ppi["hi"], "#1d4ed8"))
    parts.append(forest(rows))
    parts.append("<p class='mut'>The judge alone is precise but can be biased; humans alone are unbiased but noisy. "
                 "PPI uses the human sample to measure the judge's bias and remove it, keeping most of the judge's precision. "
                 "Its interval is valid however good or bad the judge is.</p>")

    # slices
    sl = res["slices"]
    if sl:
        parts.append("<h2>Where does it change? Query slices</h2>")
        frows = []
        for r in sorted(sl, key=lambda r: r["est"] if np.isfinite(r["est"]) else r["judge_est"]):
            col = "#b91c1c" if r["status"] == "regression" else "#15803d" if r["status"] == "improvement" else "#a8a29e"
            if np.isfinite(r["est"]):
                frows.append((f"{r['name']} ({r['share']:.0%})", r["est"], r["lo"], r["hi"], col))
            elif np.isfinite(r["judge_est"]):
                frows.append((f"{r['name']} ({r['share']:.0%}) · judge only", r["judge_est"], r["judge_lo"], r["judge_hi"], "#d6d3d1"))
        parts.append(forest(frows))
        parts.append("<table><tr><th>Slice</th><th>Status</th><th class='n'>Share</th><th class='n'>Overlap A/B</th>"
                     "<th class='n'>Δ (PPI)</th><th class='n'>Δ (judge)</th><th class='n'>q</th><th class='n'>Labeled</th><th class='n'>Label more</th></tr>")
        for r in sorted(sl, key=lambda r: (r["status"] not in ("regression",), not r["status"].startswith("suspected"), -r["share"])):
            parts.append(f"<tr><td>{esc(r['name'])}</td><td>{_pill(r['status'])}</td><td class='n'>{r['share']:.0%}</td>"
                         f"<td class='n'>{_f(r['overlap'], 2, False)}</td><td class='n'>{_f(r['est'])} <span class='mut'>[{_f(r['lo'])}, {_f(r['hi'])}]</span></td>"
                         f"<td class='n'>{_f(r['judge_est'])}</td><td class='n'>{_f(r['q'], 3, False)}</td><td class='n'>{r['labeled']}</td>"
                         f"<td class='n'>{r['labels_to_confirm'] or ''}</td></tr>")
        how = ("Slices are the query segments you provided." if res.get("slices_from") == "segment"
               else "Slices are k-means clusters of queries in system A's embedding space; top words name them.")
        parts.append(f"</table><p class='mut'>{how} "
                     f"q = Benjamini-Hochberg adjusted p-value; a slice is flagged when q &lt; {res['fdr']}. "
                     "“Suspected” means the judge sees a change that humans haven't confirmed; "
                     "<code>swapsafe sample --slice N --n M</code> labels more queries there.</p>")

        flagged = [r for r in sl if r["status"] in ("regression", "suspected regression")]
        if flagged:
            parts.append("<h2>What the regressions look like</h2>")
            for r in sorted(flagged, key=lambda r: r["est"] if np.isfinite(r["est"]) else r["judge_est"])[:4]:
                parts.append(f"<h3 style='font-size:15px;margin:18px 0 4px'>{esc(r['name'])} {_pill(r['status'])}</h3>")
                for ex in examples(ws, res, r["slice"]):
                    def li(items):
                        return "".join(f"<li>{esc(t)}<span class='g'>{'?' if g is None else g}</span></li>" for t, g in items)
                    parts.append(f"<div class='ex'><b>{esc(str(ex['query']))}</b> <span class='mut'>Δ {_f(ex['delta'])}</span>"
                                 f"<div class='cols'><div><span class='mut'>A (current)</span><ol>{li(ex['a'])}</ol></div>"
                                 f"<div><span class='mut'>B (candidate)</span><ol>{li(ex['b'])}</ol></div></div></div>")

    # judge + power
    ag = res["agreement"]
    pw = res["power"]
    parts.append("<h2>Judge quality and label budget</h2><table>")
    if ag.get("pairs"):
        parts.append(f"<tr><td>Judge vs human, same results</td><td>{ag['pairs']} pairs · exact {ag['exact']:.0%} · within one grade {ag['within_1']:.0%} · "
                     f"weighted kappa {_f(ag['qwk'], 2, False)} · judge grades {_f(ag['judge_mean_minus_human_mean'], 2)} vs humans on average</td></tr>")
        if "delta_corr" in ag:
            parts.append(f"<tr><td>Judge vs human, per-query Δ</td><td>correlation {_f(ag['delta_corr'], 2, False)} (higher = narrower PPI intervals)</td></tr>")
    if pw["labels_needed"] and pw["labels_needed"] > 0:
        parts.append(f"<tr><td>Labels to detect ±{pw['min_effect']} {esc(m)}</td><td>~{pw['labels_needed']} queries with the judge "
                     f"vs ~{pw['labels_needed_human_only']} without it (80% power)</td></tr>")
    parts.append("</table>")
    parts.append("<p class='mut'>Generated by swapsafe. Raw numbers: <code>estimate.json</code>.</p></main></body></html>")
    return "".join(parts)


def write(ws: Workspace, res: dict, path: Path | None = None) -> Path:
    path = path or ws.root / "report.html"
    path.write_text(render(ws, res), encoding="utf-8")
    clean = {k: v for k, v in res.items() if not k.startswith("_")}
    (ws.root / "estimate.json").write_text(json.dumps(clean, indent=2, default=float))
    return path
