"""Charts for the README."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREY = "#2a6fdb", "#e0703a", "#9a9a9a"


def make_plots(report: dict, out: Path):
    ab = report["ablation"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    names = list(ab)
    vals = [ab[n]["test_roc_auc"] for n in names]
    ax.barh(range(len(names)), vals, color=[GREY, "#9fb8e0", BLUE])
    for i, v in enumerate(vals):
        ax.text(v + 0.001, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(min(vals) - 0.03, max(vals) + 0.02)
    ax.set_xlabel("ROC-AUC on the last 46 days (never seen in training)")
    ax.set_title("What each layer of features adds (IEEE-CIS, time-based test)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "ablation.png", dpi=140)
    plt.close(fig)

    wk = report["weekly"]
    if wk:
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        x = [w["week_start_day"] for w in wk]
        ax.plot(x, [w["auc_frozen_model"] for w in wk], marker="o", color=GREY, label="model frozen at day 120")
        if "auc_retrained_weekly" in wk[0]:
            ax.plot(x, [w["auc_retrained_weekly"] for w in wk], marker="o", color=BLUE,
                    label="retrained weekly (labels 7 days late)")
        ax.set_xlabel("test week (day of data)")
        ax.set_ylabel("ROC-AUC that week")
        ax.legend(frameon=False, fontsize=8)
        ax.set_title("Performance over time: does weekly retraining pay off?", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "weekly_auc.png", dpi=140)
        plt.close(fig)
