"""
benchmark/calibration.py — Is CogProfile-Net's uncertainty u = K/S worth anything?
(paper, Sect. 7: "reliability diagrams, the Brier score and expected calibration error,
and whether u rises on windows the model gets wrong").

    python -m benchmark.run --archs C --save_oof           # on the GPU machine
    python -m benchmark.calibration bench_out/oof_C.npz     # anywhere

Reports
  accuracy, NLL, multi-class Brier, ECE (15 bins, top-label), MCE
  AUROC of u for separating wrong from right predictions (0.5 = useless)
  selective accuracy: keep the most certain 100/90/80/.../50% of windows
  the same after temperature scaling fitted on the other folds (fair recalibration)
and saves a reliability + risk-coverage figure next to the input file.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def ece(prob: np.ndarray, y: np.ndarray, bins: int = 15):
    conf, pred = prob.max(1), prob.argmax(1)
    hit = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    rows, e, m = [], 0.0, 0.0
    for b in range(bins):
        s = idx == b
        if s.any():
            gap = abs(conf[s].mean() - hit[s].mean())
            e += s.mean() * gap
            m = max(m, gap)
            rows.append((float(conf[s].mean()), float(hit[s].mean()), int(s.sum())))
    return float(e), float(m), rows


def metrics(prob, y, u) -> dict:
    n, k = prob.shape
    p = np.clip(prob, 1e-9, 1)
    wrong = prob.argmax(1) != y
    e, m, rows = ece(prob, y)
    order = np.argsort(u)                          # most certain first
    sel = {}
    for keep in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
        s = order[: int(round(keep * n))]
        sel[f"{int(keep * 100)}%"] = float(1 - wrong[s].mean())
    return {
        "n": int(n), "accuracy": float(1 - wrong.mean()),
        "nll": float(-np.log(p[np.arange(n), y]).mean()),
        "brier": float(((prob - np.eye(k)[y]) ** 2).sum(1).mean()),
        "ece": e, "mce": m, "reliability": rows,
        "u_auroc_for_errors": float(roc_auc_score(wrong, u)) if 0 < wrong.mean() < 1 else None,
        "u_mean_right": float(u[~wrong].mean()), "u_mean_wrong": float(u[wrong].mean()),
        "selective_accuracy": sel,
    }


def temperature_scale(prob, y, fold):
    """Fit one temperature per fold on the *other* folds (no peeking), return rescaled probs."""
    logp = np.log(np.clip(prob, 1e-9, 1))
    out = np.empty_like(prob)
    grid = np.exp(np.linspace(np.log(0.25), np.log(4), 61))
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        def nll(T):
            z = logp[tr] / T
            z = z - z.max(1, keepdims=True)
            return -(z[np.arange(tr.sum()), y[tr]] - np.log(np.exp(z).sum(1))).mean()
        T = min(grid, key=nll)
        z = logp[te] / T
        z = np.exp(z - z.max(1, keepdims=True))
        out[te] = z / z.sum(1, keepdims=True)
    return out


def plot(res, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.4))
    for key, col in (("raw", "#2a6fdb"), ("temperature_scaled", "#e08a1e")):
        r = np.array(res[key]["reliability"])
        ax[0].plot(r[:, 0], r[:, 1], "o-", ms=3, color=col, label=f"{key.replace('_', ' ')} (ECE {res[key]['ece']:.3f})")
    ax[0].plot([0, 1], [0, 1], "--", color="#999")
    ax[0].set_xlabel("confidence (max p)"); ax[0].set_ylabel("accuracy"); ax[0].legend(fontsize=7, frameon=False)
    ax[0].set_title("Reliability diagram", fontsize=9)
    sel = res["raw"]["selective_accuracy"]
    ax[1].plot([int(k[:-1]) for k in sel], list(sel.values()), "o-", color="#2a6fdb")
    ax[1].invert_xaxis(); ax[1].set_xlabel("% of windows kept (lowest u first)"); ax[1].set_ylabel("accuracy")
    ax[1].set_title(f"Selective prediction by u (AUROC for errors {res['raw']['u_auroc_for_errors']:.3f})", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oof", type=Path)
    a = ap.parse_args()
    d = np.load(a.oof)
    prob, u, y = d["prob"], d["uncertainty"].reshape(-1), d["label"]
    res = {"raw": metrics(prob, y, u)}
    if "fold" in d:
        ts = temperature_scale(prob, y, d["fold"])
        res["temperature_scaled"] = metrics(ts, y, u)
    out = a.oof.with_name(a.oof.stem + "_calibration")
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    if "temperature_scaled" in res:
        plot(res, out.with_suffix(".png"))
    r = res["raw"]
    print(f"acc {r['accuracy']:.4f}  NLL {r['nll']:.4f}  Brier {r['brier']:.4f}  "
          f"ECE {r['ece']:.4f}  MCE {r['mce']:.4f}")
    print(f"u: right {r['u_mean_right']:.3f}  wrong {r['u_mean_wrong']:.3f}  "
          f"AUROC(errors) {r['u_auroc_for_errors']:.3f}")
    print("selective accuracy:", r["selective_accuracy"])
    if "temperature_scaled" in res:
        print(f"after temperature scaling: ECE {res['temperature_scaled']['ece']:.4f}  "
              f"NLL {res['temperature_scaled']['nll']:.4f}")
    print(f"saved {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
