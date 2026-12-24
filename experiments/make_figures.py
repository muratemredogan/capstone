"""Figures for the benchmark (RQ1/RQ3) and the prioritisation experiment (RQ2). Palette: validated categorical slots."""
import os, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
OUT = os.environ.get("FIG_OUT", R)
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2})


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_benchmark():
    d = pd.read_csv(os.path.join(R, "benchmark_by_scenario.csv"), keep_default_na=False, na_values=[""])
    methods = ["Rules (alarm)", "Rules (any flag)", "IF pooled", "IF reference", "LOF reference"]
    pers = [("reversal", "Reversal"), ("weak_stage", "Weak stage"), ("reversal_with_data_errors", "Reversal +\ndata errors")]
    neg = [("null", "No anomaly"), ("sporadic_spikes", "Sporadic\nspikes")]
    fig = plt.figure(figsize=(7.2, 3.4), dpi=200)
    ax1 = fig.add_axes([0.08, 0.30, 0.52, 0.58]); ax2 = fig.add_axes([0.68, 0.30, 0.30, 0.58], sharey=ax1)
    w = 0.16
    for ax, groups, col, title, lab in [(ax1, pers, "detection_rate", "(a) Detection rate, persistent anomalies", False),
                                        (ax2, neg, "dataset_false_alarm_rate", "(b) Datasets with a false alarm", True)]:
        x = np.arange(len(groups))
        for i, m in enumerate(methods):
            vals = [float(d[(d.method == m) & (d.scenario == g)][col].iloc[0]) * 100 for g, _ in groups]
            bars = ax.bar(x + (i - 2) * w, vals, width=w - 0.02, color=C[i], label=m, zorder=3)
            if lab:
                for b, v in zip(bars, vals):
                    if v > 0:
                        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, color=INK2)
        ax.set_xticks(x); ax.set_xticklabels([l for _, l in groups], fontsize=8)
        ax.set_title(title, loc="left", fontsize=8.5, color=INK); ax.set_ylim(0, 105); style(ax)
    plt.setp(ax2.get_yticklabels(), visible=False)
    ax1.set_ylabel("% of datasets")
    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, ncol=5, frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 0.06))
    fig.text(0.01, 0.01, "Labelled SYNTHETIC datasets (50 per scenario). IF = Isolation Forest; LOF = Local Outlier Factor. "
             "LOF pooled detected none of the persistent anomalies (not shown).", fontsize=6, color=INK2)
    fig.savefig(os.path.join(OUT, "fig09_benchmark_en.png")); plt.close(fig)


def fig_prioritisation():
    s = pd.read_csv(os.path.join(R, "prioritisation_summary.csv"))
    fig, ax = plt.subplots(figsize=(6.2, 2.9), dpi=200)
    ax.plot(s.safety_weight, s.share_with_inversion * 100, marker="o", ms=4, lw=2, color=C[1], label="Weighted sum: ≥1 safety inversion")
    ax.plot(s.safety_weight, s.share_top_operational * 100, marker="o", ms=4, lw=2, color=C[3], label="Weighted sum: operational issue ranked first")
    ax.plot(s.safety_weight, [0] * len(s), marker="o", ms=4, lw=2, color=C[0], label="Lexicographic (safety as constraint)")
    for xv, yv in zip(s.safety_weight, s.share_with_inversion * 100):
        ax.text(xv, yv + 1.2, f"{yv:.1f}%", ha="center", fontsize=6.5, color=INK2)
    ax.set_xlabel("Weight of the safety criterion in the weighted sum"); ax.set_ylabel("% of random scenarios")
    ax.set_xticks(s.safety_weight); ax.set_ylim(-1.5, max(30, s.share_with_inversion.max() * 100 + 5)); style(ax)
    ax.legend(frameon=False, fontsize=7.5)
    ax.set_title("Safety inversions under random criterion weights (10,000 scenarios per weight)", loc="left", fontsize=9, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig10_prioritisation_en.png")); plt.close(fig)


if __name__ == "__main__":
    fig_benchmark(); fig_prioritisation(); print("figures written to", OUT)
