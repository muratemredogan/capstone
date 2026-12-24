"""Self-contained HTML report (opens in any browser) and JSON export."""
from __future__ import annotations
import base64, html, io, json, datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LABEL = {"PROBABLE_PROBLEM": "Probable problem", "INVESTIGATE": "Investigate", "DATA_QUALITY": "Data quality",
         "INSUFFICIENT_DATA": "Insufficient data", "NORMAL": "Normal"}
BADGE = {"PROBABLE_PROBLEM": "#c0392b", "INVESTIGATE": "#d68910", "DATA_QUALITY": "#6c3483",
         "INSUFFICIENT_DATA": "#566573", "NORMAL": "#1e8449"}


def _profile_png(means: pd.DataFrame, cfg: dict, var: str) -> str:
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=130)
    stage_col, group_cols = cfg["stage_col"], cfg["group_cols"]
    palette = ["#257de0", "#f47230", "#00b894", "#8e44ad", "#7f8c8d", "#c0392b"]
    if group_cols:
        for i, (g, m) in enumerate(means.groupby(group_cols, observed=True)):
            g = g if isinstance(g, tuple) else (g,)
            ax.plot(m[stage_col].astype(str), m[var], marker="o", lw=2, ms=4, color=palette[i % len(palette)],
                    label=" / ".join(map(str, g)))
        ax.legend(frameon=False, fontsize=8)
    else:
        ax.plot(means[stage_col].astype(str), means[var], marker="o", lw=2, ms=4, color=palette[0])
    unit = cfg["variables"][var].get("unit", "")
    ax.set_xlabel(stage_col); ax.set_ylabel(f"{var} [{unit}]" if unit else var)
    ax.set_title(f"Mean {var} by stage", fontsize=10, loc="left")
    ax.grid(axis="y", color="#e5e5e5"); [ax.spines[s].set_visible(False) for s in ("top", "right")]
    buf = io.BytesIO(); fig.tight_layout(); fig.savefig(buf, format="png"); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def to_html(result: dict, priorities: list | None = None) -> str:
    e = html.escape
    cfg = result["config"]
    rows = []
    for f in result["findings"]:
        if f["status"] == "NORMAL":
            continue
        rows.append(f"<tr><td><span class='b' style='background:{BADGE[f['status']]}'>{e(LABEL[f['status']])}</span></td>"
                    f"<td>{e(f['analysis'])}</td><td>{e(f['variable'])}</td><td>{e(f['group'])}</td><td>{e(f['location'])}</td>"
                    f"<td>{e(f['reason'])}</td></tr>")
    details = []
    for f in result["findings"]:
        if f["status"] in ("NORMAL",):
            continue
        checks = "".join(f"<li>{e(c)}</li>" for c in f["human_checks"])
        details.append(
            f"<details><summary><b>{e(LABEL[f['status']])}</b> · {e(f['variable'])} · {e(f['group'])} · {e(f['location'])}</summary>"
            f"<p><b>Reason:</b> {e(f['reason'])}</p><p><b>Data used:</b> {e(f['data_used'])}</p>"
            f"<p><b>Method:</b> {e(f['method'])}</p><p><b>Indicators:</b> <code>{e(json.dumps(f['indicators'], ensure_ascii=False))}</code></p>"
            f"<p><b>Uncertainty:</b> {e(f['uncertainty'])}</p><p><b>Conditions of validity:</b> {e(f['conditions'])}</p>"
            f"<p><b>Required human checks:</b></p><ul>{checks}</ul>"
            + (f"<p class='s'><b>Safety:</b> {e(f['safety_note'])}</p>" if f.get("safety_note") else "") + "</details>")
    charts = "".join(f"<img alt='Profile of {e(v)}' src='data:image/png;base64,{_profile_png(m, cfg, v)}'/>"
                     for v, m in result["profile_means"].items())
    val = result["validation"]
    warn = "".join(f"<li>{e(w)}</li>" for w in val["warnings"]) or "<li>No data-quality warnings.</li>"
    n_normal = sum(1 for f in result["findings"] if f["status"] == "NORMAL")
    prio = ""
    if priorities:
        prio = ("<h2>Prioritised issues (safety as a hard constraint)</h2><table><tr><th>Rank</th><th>Issue</th><th>Tier</th>"
                "<th>Score</th><th>Reason</th><th>Trigger</th></tr>" +
                "".join(f"<tr><td>{p['rank']}</td><td>{e(p['title'])}</td><td>{e(p['tier'])}</td><td>{p['score']}</td>"
                        f"<td>{e(p['reason'])}</td><td>{e(p['trigger'])}</td></tr>" for p in priorities) + "</table>")
    return f"""<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>DSS report – {e(result['dataset'])}</title>
<style>body{{font-family:Arial,Helvetica,sans-serif;margin:32px;color:#191919;max-width:1100px}}h1{{font-size:22px}}
h2{{font-size:17px;margin-top:28px}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border:1px solid #ccc;padding:6px;vertical-align:top;text-align:left}}
th{{background:#f2f2f2}}.b{{color:#fff;border-radius:4px;padding:2px 6px;font-size:12px;white-space:nowrap}}details{{border:1px solid #ddd;border-radius:6px;padding:8px 12px;margin:8px 0}}
.s{{background:#fdecea;padding:6px;border-radius:4px}}.muted{{color:#666;font-size:12px}}img{{max-width:100%;margin:8px 0}}</style></head><body>
<h1>Decision support report – {e(result['dataset'])}</h1>
<p class='muted'>Generated {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} · rows analysed: {val['n_rows']} · findings: {len(result['findings'])} ({n_normal} normal).
This report supports, but does not replace, engineering judgement. It never changes setpoints or operating modes.</p>
<h2>Data quality</h2><ul>{warn}</ul>
<h2>Findings that need attention</h2><table><tr><th>Status</th><th>Analysis</th><th>Variable</th><th>Group</th><th>Location</th><th>Reason</th></tr>{''.join(rows) or '<tr><td colspan=6>None</td></tr>'}</table>
<h2>Explanations</h2>{''.join(details) or '<p>No findings require attention.</p>'}
<h2>Profiles</h2>{charts}{prio}
</body></html>"""


def to_json(result: dict) -> str:
    r = dict(result)
    r["profile_means"] = {k: v.astype({c: str for c in v.columns if str(v[c].dtype) == "category"}).to_dict(orient="records")
                          for k, v in result["profile_means"].items()}
    return json.dumps(r, ensure_ascii=False, indent=1, default=str)
