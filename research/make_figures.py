"""Figures and LaTeX tables for the final report, from research/results/*.

    ./.venv/bin/python research/make_figures.py
Writes PDFs and .tex fragments into reports/final_report/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, RESULTS  # noqa: E402

OUT = REPO / "reports" / "final_report"
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, INK2 = "#0b0b0b", "#52514e"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def save(fig, name):
    """PDF for the paper, PNG for inline display in the notebook."""
    fig.savefig(OUT / f"{name}.pdf")
    (OUT / "png").mkdir(exist_ok=True)
    fig.savefig(OUT / "png" / f"{name}.png", dpi=200)
    plt.close(fig)
    print(name)


def J(name):
    p = RESULTS / name
    return json.load(open(p)) if p.exists() else None


def panel(ax, letter, x=-0.14):
    ax.text(x, 1.06, letter, transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="bottom", ha="left", color=INK)


# ---------------------------------------------------------------------------
def fig_eda():
    eda = J("eda.json")
    clips = RESULTS / "eda_clips.csv"
    diag = J("diagnosis_v2_c2c.json")
    if not (eda and clips.exists() and diag):
        print("skip eda"); return
    df = pd.read_csv(clips).dropna(subset=["loss_old", "loss_new"])
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.1), gridspec_kw={"width_ratios": [1.15, 1, 1.1]})
    ax = axes[0]
    bins = np.logspace(-3, 2.2, 40)
    ax.hist(np.clip(df.loss_old, 1e-3, None), bins=bins, color=ORANGE, alpha=0.85, label="cleaned Uthmani target")
    ax.hist(np.clip(df.loss_new, 1e-3, None), bins=bins, color=BLUE, alpha=0.85, label="model-spelling target")
    ax.set_xscale("log")
    ax.set_xlabel("CTC loss of the labelled verse (nats per token)")
    ax.set_ylabel("clips")
    ax.legend(frameon=False, loc="upper left")
    panel(ax, "A")

    ax = axes[1]
    allc = pd.read_csv(clips)
    order = ["set_a", "set_b", "set_c", "neana", "personal193", "stress_test"]
    names = {"set_a": "Set A", "set_b": "Set B", "set_c": "Set C", "neana": "Neana", "personal193": "Personal",
             "stress_test": "Stress-test"}
    vals = [100 * (allc[allc.corpus == c].vowel_frac >= 0.25).mean() for c in order]
    y = np.arange(len(order))
    ax.barh(y, vals, color=BLUE, height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v + 1.5, yi, f"{v:.0f}%", va="center", fontsize=7, color=INK)
    ax.set_yticks(y, [names[c] for c in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("clips decoded with vowel marks (%)")
    ax.grid(axis="y", visible=False)
    panel(ax, "B")

    ax = axes[2]
    summ = diag["summary"]
    corp = ["set_a", "set_b", "set_c", "neana", "personal193"]
    bins_ = [("gate", "accepted wrong text match", ORANGE), ("absent", "answer not in shortlist", GREY),
             ("ranked", "ranked below a wrong one", AQUA)]
    left = np.zeros(len(corp))
    for key, lab, col in bins_:
        v = np.array([summ.get(c, {}).get(key, 0) for c in corp])
        ax.barh(np.arange(len(corp)), v, left=left, color=col, height=0.6, label=lab,
                edgecolor="white", linewidth=0.8)
        left += v
    for i, t in enumerate(left):
        ax.text(t + 0.3, i, f"{int(t)}", va="center", fontsize=7, color=INK)
    ax.set_yticks(np.arange(len(corp)), ["Set A", "Set B", "Set C", "Neana", "Personal"])
    ax.invert_yaxis()
    ax.set_xlabel("misses of v2-c2c")
    ax.legend(frameon=False, loc="upper right", fontsize=6.3, handlelength=1, borderaxespad=0.1)
    ax.set_xlim(0, max(left) * 1.25)
    ax.grid(axis="y", visible=False)
    panel(ax, "C")
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig_eda")


# ---------------------------------------------------------------------------
def fig_stress():
    ab = J("ablation_test.json")
    if not ab:
        print("skip stress"); return
    from configs import FINAL
    cats = [("single", "Full verse"), ("degraded", "Phone-like\nchannel"),
            ("boundary", "Mid-verse\nstart and stop"), ("long", "7-12 verses"),
            ("long_cut", "7-12 verses,\ncut mid-verse")]
    o = ab["summary"]["v2_c2c"]["by_category"]
    f = ab["summary"][FINAL]["by_category"]
    fig, ax = plt.subplots(figsize=(3.5, 2.15))
    x = np.arange(len(cats))
    w = 0.36
    vo = [100 * o[f"stress_test/{c}"]["seq"] for c, _ in cats]
    vf = [100 * f[f"stress_test/{c}"]["seq"] for c, _ in cats]
    ax.bar(x - w / 2 - 0.01, vo, w, color=ORANGE, label="TrueVerse v2-c2c")
    ax.bar(x + w / 2 + 0.01, vf, w, color=BLUE, label="TrueVerse v3-passage")
    for xi, a, b in zip(x, vo, vf):
        ax.text(xi - w / 2, a + 1.5, f"{a:.0f}", ha="center", fontsize=6.5, color=INK)
        ax.text(xi + w / 2, b + 1.5, f"{b:.0f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(x, [l for _, l in cats], fontsize=6.8)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("exact sequence accuracy (%)")
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.13))
    ax.grid(axis="x", visible=False)
    save(fig, "fig_stress")


# ---------------------------------------------------------------------------
def fig_verifier():
    rep, cur = J("verifier_report.json"), J("verifier_curves.json")
    if not (rep and cur):
        print("skip verifier"); return
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.15), gridspec_kw={"width_ratios": [1.15, 1, 1.15]})
    ax = axes[0]
    rows = [(k, v["test_average_precision"], v["test_roc_auc"]) for k, v in rep["models"].items()]
    rows += [(f"{k}\n(single signal)", v["test_average_precision"], v["test_roc_auc"])
             for k, v in rep["baselines"].items()]
    y = np.arange(len(rows))
    h = 0.36
    ax.barh(y - h / 2, [r[1] for r in rows], h, color=BLUE, label="average precision")
    ax.barh(y + h / 2, [r[2] for r in rows], h, color=AQUA, label="ROC-AUC")
    for yi, r in zip(y, rows):
        ax.text(r[1] + 0.01, yi - h / 2, f"{r[1]:.2f}", va="center", fontsize=6.5, color=INK)
        ax.text(r[2] + 0.01, yi + h / 2, f"{r[2]:.2f}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("test score (error class)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.5,
              handlelength=1.2, columnspacing=1.0)
    ax.grid(axis="y", visible=False)
    panel(ax, "A", x=-0.62)

    ax = axes[1]
    ax.plot(np.array(cur["coverage_baseline"]) * 100, np.array(cur["risk_baseline"]) * 100,
            color=ORANGE, lw=1.6, label="CTC loss per token")
    ax.plot(np.array(cur["coverage"]) * 100, np.array(cur["risk"]) * 100, color=BLUE, lw=1.6,
            label=f"{rep['selected'].lower()}")
    ax.set_xlabel("answers shown (%)")
    ax.set_ylabel("wrong among shown (%)")
    ax.set_xlim(50, 100)
    ax.set_ylim(0, None)
    ax.legend(frameon=False, loc="upper left")
    panel(ax, "B")

    ax = axes[2]
    pi = rep["permutation_importance"][:8]
    nice = {
        "transcript_vs_answer": "transcript vs answer similarity",
        "chosen_loss_per_token": "CTC loss per token",
        "chosen_loss_per_frame": "CTC loss per frame",
        "same_text_locations": "identical-text locations",
        "base_score": "text match score", "text_margin": "text match margin",
        "ctc_margin": "CTC margin to runner-up", "len_ratio": "transcript/answer length",
        "conf_nonblank": "mean frame confidence", "conf_min_decile": "low-decile confidence",
        "blank_frac": "blank fraction", "entropy_mean": "frame entropy",
        "tokens_per_frame": "tokens per frame", "chars_per_sec": "characters per second",
        "duration_s": "duration", "pred_span": "verses in answer", "gate_open": "gate opened",
        "passage": "passage answer", "base_span": "verses in text match",
        "log_candidates": "candidates (log)", "transcript_words": "transcript words",
    }
    y = np.arange(len(pi))
    ax.barh(y, [p["mean"] for p in pi], xerr=[p["std"] for p in pi], color=BLUE, height=0.6,
            error_kw={"elinewidth": 0.8, "ecolor": INK2, "capsize": 1.5})
    ax.set_yticks(y, [nice.get(p["feature"], p["feature"]) for p in pi], fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlabel("drop in test AP")
    ax.grid(axis="y", visible=False)
    panel(ax, "C")
    fig.tight_layout(w_pad=1.4)
    save(fig, "fig_verifier")


# ---------------------------------------------------------------------------
def fig_live():
    live = J("live_sim.json")
    if not live:
        print("skip live"); return
    s = live["summary"]
    pols = [("fixed", "fixed"), ("backoff", "backoff"), ("follow", "follow")]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75))
    ax = axes[0]
    v = [s[p]["audio_encoded_per_audio_s"] for p, _ in pols]
    ax.bar(range(3), v, color=[ORANGE, GREY, BLUE], width=0.6)
    for i, x in enumerate(v):
        ax.text(i, x + 0.3, f"{x:.1f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(range(3), [l for _, l in pols], fontsize=7)
    ax.set_ylabel("audio encoded per\nsecond recited (s)", fontsize=7)
    ax.grid(axis="x", visible=False)
    panel(ax, "A")
    ax = axes[1]
    tot_min = live["n_sessions"] * live["mean_duration_s"] / 60
    v = [s[p]["previews"] / tot_min for p, _ in pols]
    ax.bar(range(3), v, color=[ORANGE, GREY, BLUE], width=0.6)
    for i, x in enumerate(v):
        ax.text(i, x + 0.6, f"{x:.0f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(range(3), [l for _, l in pols], fontsize=7)
    ax.set_ylabel("previews per minute", fontsize=7)
    ax.grid(axis="x", visible=False)
    panel(ax, "B")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_live")


if __name__ == "__main__":
    fig_eda(); fig_stress(); fig_verifier(); fig_live()
