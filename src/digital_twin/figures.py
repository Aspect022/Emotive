"""
src/digital_twin/figures.py
Paper-style figures for the digital-twin chapter (white background, colour-blind-safe).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from src.xai.topomap_generator import _get_channel_xy
from .data import TASKS, TASK_LABELS, EEG_CH

BLUE, ORANGE, GREY, GREEN, RED = "#2a6fdb", "#e08a1e", "#8a94a0", "#1f9d6b", "#c43d5a"
TASK_COL = dict(zip(TASKS, ["#2a6fdb", "#e08a1e", "#1f9d6b", "#8e5bd0", "#c43d5a"]))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def topo(ax, values, vlim=4.0, cmap="RdBu_r", title=None, mark=None):
    """Inverse-distance-weighted scalp map. IDW never exceeds the measured values, which
    matters for the EPOC X: it has no central electrodes, and spline/cubic interpolation
    invents large effects in that gap. `mark` = boolean mask of electrodes to ring."""
    xs, ys = _get_channel_xy()
    gx, gy = np.mgrid[-1:1:160j, -1:1:160j]
    d = np.hypot(gx[..., None] - xs, gy[..., None] - ys) + 1e-6
    w = d ** -2.5
    z = (w * np.asarray(values)).sum(-1) / w.sum(-1)
    z = np.ma.masked_where(np.hypot(gx, gy) > 0.98, z)
    im = ax.contourf(gx, gy, z, levels=np.linspace(-vlim, vlim, 21), cmap=cmap, extend="both")
    ax.add_patch(Circle((0, 0), 1.0, fill=False, lw=1.2, color="#333"))
    ax.plot([-0.12, 0, 0.12], [0.99, 1.12, 0.99], color="#333", lw=1.2)
    ax.scatter(xs, ys, s=10, c="k", zorder=3)
    if mark is not None and np.any(mark):
        ax.scatter(xs[mark], ys[mark], s=60, facecolors="none", edgecolors="k", lw=1.2, zorder=4)
    ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.1, 1.18); ax.set_aspect("equal"); ax.axis("off")
    if title:
        ax.set_title(title, fontsize=8)
    return im


def fig_signatures(cohort, path: Path, bands=("theta", "alpha", "beta")):
    sig = cohort["signatures"]
    fig, axes = plt.subplots(len(bands), len(TASKS), figsize=(10, 6.2))
    for j, t in enumerate(TASKS):
        for i, b in enumerate(bands):
            im = topo(axes[i, j], np.array(sig[t]["bands"][b]["t"]),
                      mark=np.array(sig[t]["bands"][b]["q"]) < 0.05)
            if i == 0:
                axes[i, j].set_title(f"{TASK_LABELS[t]}\n(n={sig[t]['n']})", fontsize=8.5)
            if j == 0:
                axes[i, j].text(-1.45, 0, b, rotation=90, va="center", fontsize=9)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label("t across participants (task vs own mean)")
    n_sig = sum(sig[t]["n_fdr05"] for t in TASKS)
    fig.suptitle("Task-specific spectral signatures (log relative band power, within-person)\n"
                 f"ringed = FDR q < 0.05 (Benjamini-Hochberg per task); {n_sig} electrode-bands survive",
                 fontsize=10, y=1.02)
    fig.savefig(path); plt.close(fig)


def fig_connectivity(cohort, path: Path):
    xs, ys = _get_channel_xy()
    pos = {c: (x, y) for c, x, y in zip(EEG_CH, xs, ys)}
    fig, axes = plt.subplots(1, len(TASKS), figsize=(11, 2.6))
    for ax, t in zip(axes, TASKS):
        ax.add_patch(Circle((0, 0), 1.0, fill=False, lw=1.2, color="#333"))
        ax.plot([-0.12, 0, 0.12], [0.99, 1.12, 0.99], color="#333", lw=1.2)
        for a, b, m, tt, *_ in cohort["connectivity"][t]["edges"][:10]:
            (x1, y1), (x2, y2) = pos[a], pos[b]
            ax.plot([x1, x2], [y1, y2], color=RED if tt > 0 else BLUE,
                    lw=0.6 + min(abs(tt), 6) * 0.45, alpha=0.75)
        ax.scatter(xs, ys, s=12, c="k", zorder=3)
        for c, x, y in zip(EEG_CH, xs, ys):
            ax.text(x, y + 0.09, c, fontsize=5.5, ha="center")
        ax.set_title(TASK_LABELS[t], fontsize=8.5)
        ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.1, 1.2); ax.set_aspect("equal"); ax.axis("off")
    fig.suptitle("Ten strongest task-specific coupling changes (red = stronger, blue = weaker "
                 "than the person's own average; width = |t|)", fontsize=9)
    fig.savefig(path); plt.close(fig)


def fig_validation(v, path: Path):
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.1))
    a = v["A_next_answer"]
    models = ["population", "elo", "twin_general", "twin"]
    names = ["Cohort rate", "Elo", "Twin (g only)", "Twin (g + tasks)"]
    x = np.arange(len(models))
    for k, (part, col) in enumerate((("all", GREY), ("second_half", BLUE))):
        ax[0].bar(x + (k - 0.5) * 0.38, [a[part][m]["log_loss"] for m in models], 0.38,
                  color=col, label="all answers" if part == "all" else "2nd half of visit")
    ax[0].set_xticks(x, names, rotation=20, ha="right")
    lo = min(a[p][m]["log_loss"] for p in ("all", "second_half") for m in models)
    ax[0].set_ylim(lo - 0.04, None)
    ax[0].set_ylabel("log-loss (lower is better)")
    ax[0].set_title("A. Predicting the next answer", fontsize=9); ax[0].legend(frameon=False, fontsize=7)

    rel = np.array(v["A_reliability"]["bins"])
    ax[1].plot([0, 1], [0, 1], ls="--", color=GREY, lw=1)
    ax[1].scatter(rel[:, 0], rel[:, 1], s=8 + rel[:, 2] / 6, color=BLUE)
    ax[1].plot(rel[:, 0], rel[:, 1], color=BLUE, lw=1)
    ax[1].set_xlabel("twin's predicted P(correct)"); ax[1].set_ylabel("observed rate")
    ax[1].set_title(f"A. Calibration (ECE {v['A_reliability']['ece']:.3f})", fontsize=9)

    pairs = v["B_pairs"]
    act = np.array([r["actual"] for r in pairs])
    for m, col, lab in (("population", GREY, "cohort"), ("twin", BLUE, "twin")):
        pr = np.array([r[m] for r in pairs])
        ax[2].scatter(pr, act + np.random.default_rng(0).normal(0, 0.08, len(act)), s=10,
                      color=col, alpha=0.7, label=f"{lab}  MAE {v['B_unseen_task'][m]['mae']:.2f}")
    ax[2].plot([2, 10], [2, 10], ls="--", color=GREY, lw=1)
    ax[2].set_xlabel("predicted score /10"); ax[2].set_ylabel("actual score /10")
    ax[2].set_title("B. Score on a task never seen", fontsize=9); ax[2].legend(frameon=False, fontsize=7)

    c = v["C_engagement"]
    vals = [c["marginal"], c["population"], c["personal"]]
    ax[3].bar(range(3), vals, color=[GREY, ORANGE, BLUE])
    ax[3].set_xticks(range(3), ["no dynamics", "cohort chain", "personal chain"], rotation=20, ha="right")
    ax[3].set_ylim(min(vals) - 0.05, max(vals) + 0.03)
    ax[3].set_ylabel("next-state log-loss")
    ax[3].set_title("C. Engagement dynamics", fontsize=9)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_twin_example(tw, path: Path):
    hist = tw["history"]
    n = np.arange(1, len(hist) + 1)
    fig, ax = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1]})
    for t in TASKS:
        mu = np.array([h["ability"][t][0] for h in hist])
        sd = np.array([h["ability"][t][1] for h in hist])
        ax[0].plot(n, mu, color=TASK_COL[t], lw=1.6, label=TASK_LABELS[t])
        ax[0].fill_between(n, mu - 1.645 * sd, mu + 1.645 * sd, color=TASK_COL[t], alpha=0.08)
    ax[0].axhline(0, color=GREY, lw=0.8, ls=":")
    ax[0].set_ylabel("ability (cohort = 0)")
    ax[0].legend(ncol=5, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    p = np.array([h["p_pred"] for h in hist]); y = np.array([h["correct"] for h in hist])
    cols = [TASK_COL[h["task"]] for h in hist]
    ax[1].bar(n, p, color=cols, alpha=0.35, width=0.8)
    ax[1].scatter(n, y, c=cols, s=14, marker="o", edgecolor="k", linewidth=0.3)
    ax[1].set_ylabel("P(correct)\n• = actual"); ax[1].set_xlabel("question in visit")
    fig.suptitle(f"Twin {tw['code']}: posterior abilities (90% band) evolving answer by answer\n"
                 "(task lines move together: with ~10 questions per task the data supports one "
                 "general ability plus small task offsets)", fontsize=9.5)
    fig.savefig(path); plt.close(fig)


def fig_engagement(cohort, twins, path: Path):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [1, 1.6]})
    T = np.array(cohort["markov"]["T"])
    im = ax[0].imshow(T, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax[0].text(j, i, f"{T[i, j]:.2f}", ha="center", va="center",
                       color="w" if T[i, j] > 0.5 else "k", fontsize=9)
    ax[0].set_xticks(range(3), ["low", "med", "high"]); ax[0].set_yticks(range(3), ["low", "med", "high"])
    ax[0].set_xlabel("next 4-s trial"); ax[0].set_ylabel("current trial")
    ax[0].set_title("Cohort engagement transition matrix", fontsize=9)
    for k, tw in enumerate(twins):
        e = tw["engagement"]
        ax[1].scatter(np.array(e["times"]) / 60, np.full(len(e["times"]), k), c=e["states"],
                      cmap="RdYlBu", vmin=0, vmax=2, s=4, marker="s")
    ax[1].set_yticks(range(len(twins)), [tw["code"] for tw in twins], fontsize=5)
    ax[1].set_xlabel("minutes into visit")
    ax[1].set_title("Engagement state per trial (red low · yellow medium · blue high)", fontsize=9)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def make_all(report, dash, fig_dir: Path):
    cohort = dash["cohort"]
    fig_signatures(cohort, fig_dir / "dt_task_signatures.png")
    fig_connectivity(cohort, fig_dir / "dt_task_connectivity.png")
    twins = dash["twins"]
    ex = max(twins, key=lambda t: len(t["history"]))
    fig_twin_example(ex, fig_dir / "dt_twin_example.png")
    fig_engagement(cohort, twins, fig_dir / "dt_engagement.png")
    if report.get("validation"):
        fig_validation(report["validation"], fig_dir / "dt_validation.png")
