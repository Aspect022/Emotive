"""
build_digital_twin.py — Phase 2: the data-driven Cognitive Digital Twin.

    python build_digital_twin.py                      # full run (~3-5 min on CPU)
    python build_digital_twin.py --skip-validation    # twins + XAI only
    python build_digital_twin.py --decoder-preds bench_out/oof_C.npz

Outputs
    results/digital_twin/twin_report.json   validation + cohort findings (numbers for the report)
    results/digital_twin/twin_data.js       everything the dashboard (index.html) shows
    figures/dt_*.png                        figures for the report / slides

Nothing in the outputs identifies a participant: twins are labelled P01..P25 in order of
their visit, and names, e-mails and file names are never written.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.digital_twin import markov
from src.digital_twin.ability import fit_population
from src.digital_twin.cohort import (task_signatures, task_connectivity, visit_trends,
                                     reliability)
from src.digital_twin.data import load_twin_data, TASKS, TASK_LABELS, EEG_CH, LEVELS
from src.digital_twin.features import (band_powers, state_features, connectivity,
                                       within_subject_z, STATE_FEATURES, BAND_NAMES)
from src.digital_twin.twin import CognitiveTwin
from src.digital_twin import validation as V

OUT = ROOT / "results" / "digital_twin"
FIG = ROOT / "figures"


def _clean(o):
    """Make numpy / pandas objects JSON-serialisable."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 5)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def decoder_summary(path: Path, trials: pd.DataFrame) -> dict[str, dict]:
    """Aggregate CogProfile-Net out-of-fold window outputs to participant x task."""
    d = np.load(path)
    prob, unc = d["prob"], d["uncertainty"].reshape(-1)
    tid = d["trial_ids"] if "trial_ids" in d else \
        np.load(ROOT / "Data/processed/scalograms/trial_ids.npy")[d["index"]]
    df = pd.DataFrame({"trial": tid, "u": unc})
    df["p_true"] = prob[np.arange(len(prob)), trials.task_label.values[tid]]
    df["hit"] = prob.argmax(1) == trials.task_label.values[tid]
    df = df.join(trials[["participant_id", "task"]], on="trial")
    out = {}
    for (pid, t), g in df.groupby(["participant_id", "task"]):
        out.setdefault(pid, {})[t] = {"p_true": float(g.p_true.mean()),
                                      "accuracy": float(g.hit.mean()),
                                      "uncertainty": float(g.u.mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-validation", action="store_true")
    ap.add_argument("--decoder-preds", type=Path, default=None,
                    help="npz from `python -m benchmark.run --save_oof` (prob, uncertainty, index)")
    args = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)

    print("[1/6] Loading and aligning data ...")
    D = load_twin_data(ROOT)
    trials, q = D.trials, D.questions
    print(f"      {len(trials):,} trials, {len(q):,} questions, {len(D.participants)} participants")
    print(f"      trials inside a question span: {(trials.q_index >= 0).mean():.0%}")

    print("[2/6] EEG state features ...")
    rel = band_powers(D.X)
    sf = state_features(rel)
    for f in STATE_FEATURES:
        trials[f + "_raw"] = sf[f]
        trials[f] = within_subject_z(sf[f], trials.participant_id.values)
    conn = connectivity(D.X)
    # visit order inside each participant; the index still points into X / rel / conn
    trials = trials.sort_values(["participant_id", "visit_time"])

    print("[3/6] Cohort analyses (data-derived XAI) ...")
    pop_all, grid_scores = fit_population(q)
    cohort = {
        "signatures": task_signatures(rel, trials),
        "connectivity": task_connectivity(conn, trials),
        "trends": visit_trends(trials, q, pop_all),
    }

    report = {"generated": datetime.now().isoformat(timespec="seconds"),
              "n_participants": len(D.participants), "n_trials": int(len(trials)),
              "n_questions": int(len(q)),
              "population": pop_all.to_dict(), "cohort": cohort}

    if not args.skip_validation:
        print("[4/6] Validation (leave-one-participant-out) ...")
        A = V.protocol_a(q)
        B = V.protocol_b(q, A["fitted"])
        C = V.protocol_c(trials)
        Dv = V.protocol_d(q, trials, A)
        y = np.concatenate([v["y"] for v in A["per_participant"].values()])
        p = np.concatenate([v["twin"] for v in A["per_participant"].values()])
        report["validation"] = {
            "A_next_answer": {k: A[k] for k in ("all", "second_half",
                                                "twin_vs_population", "twin_vs_elo")},
            "A_reliability": reliability(y, p),
            "A_hyperparameters": A["chosen"],
            "B_unseen_task": {k: v for k, v in B.items() if k != "table"},
            "B_pairs": B["table"].drop(columns="participant_id")
                                 .assign(participant=B["table"].participant_id.map(D.codes))
                                 .to_dict("records"),
            "C_engagement": {k: v for k, v in C.items() if k != "table"},
            "D_eeg": Dv,
        }
        kappa = C["kappa_median"]
    else:
        print("[4/6] Validation skipped")
        kappa = 10.0

    print("[5/6] Building one twin per participant ...")
    cuts = markov.cutpoints(trials.engagement_raw.values)
    pairs = np.concatenate([
        markov.transitions(markov.discretise(g.engagement_raw.values, cuts), g.visit_time.values)
        for _, g in trials.groupby("participant_id")])
    T_pop = markov.normalise(markov.count_matrix(pairs), kappa=1.0)
    dec = decoder_summary(args.decoder_preds, trials) if args.decoder_preds else {}

    twins = []
    for pid in D.participants:
        tw = CognitiveTwin.build(D.codes[pid], pop_all,
                                 q[q.participant_id == pid],
                                 trials[trials.participant_id == pid],
                                 T_pop, kappa, cuts, dec.get(pid))
        twins.append(tw.snapshot())

    # cohort percentile of each ability
    for t in TASKS:
        vals = np.array([tw["ability"][t]["mean"] for tw in twins])
        for tw in twins:
            tw["ability"][t]["percentile"] = float((vals < tw["ability"][t]["mean"]).mean() * 100)

    cohort["markov"] = {"T": T_pop, "stationary": markov.stationary(T_pop),
                        "dwell_s": markov.dwell_seconds(T_pop), "cuts": cuts,
                        "kappa": kappa, "n_transitions": int(len(pairs))}
    report["kappa"] = kappa

    print("[6/6] Writing outputs ...")
    with open(OUT / "twin_report.json", "w", encoding="utf-8") as f:
        json.dump(_clean(report), f, indent=1)
    dash = {
        "meta": {"generated": report["generated"], "tasks": TASKS, "labels": TASK_LABELS,
                 "levels": LEVELS, "channels": EEG_CH, "bands": BAND_NAMES,
                 "states": markov.STATES, "n_participants": len(D.participants),
                 "n_trials": int(len(trials)), "n_questions": int(len(q)),
                 "has_decoder": bool(dec)},
        "population": pop_all.to_dict(),
        "cohort": cohort,
        "validation": report.get("validation"),
        "twins": twins,
    }
    js = "window.TWIN_DATA = " + json.dumps(_clean(dash), separators=(",", ":")) + ";\n"
    (OUT / "twin_data.js").write_text(js, encoding="utf-8")
    print(f"      twin_data.js: {len(js) / 1e6:.2f} MB")

    from src.digital_twin.figures import make_all
    make_all(report, dash, FIG)
    print(f"Done in {time.time() - t0:.0f}s")
    if "validation" in report:
        _print_summary(report["validation"])


def _print_summary(v):
    a = v["A_next_answer"]
    print("\n  A. Next-answer forecasting (LOPO, all answers / second half of visit)")
    for m in ("population", "elo", "twin_general", "twin"):
        print(f"     {m:13s} logloss {a['all'][m]['log_loss']:.4f} / {a['second_half'][m]['log_loss']:.4f}"
              f"   AUC {a['all'][m]['auc']:.3f} / {a['second_half'][m]['auc']:.3f}")
    d = a["twin_vs_population"]
    print(f"     twin - population logloss {d['mean']:+.4f}  95% CI {d['ci95'][0]:+.4f}..{d['ci95'][1]:+.4f}")
    print(f"     reliability ECE {v['A_reliability']['ece']:.3f}")
    b = v["B_unseen_task"]
    print(f"\n  B. Unseen-task score (out of 10), {b['n_pairs']} pairs")
    for m in ("population", "elo", "twin"):
        print(f"     {m:11s} MAE {b[m]['mae']:.2f}  r={b[m]['corr']:.2f}")
    c = v["C_engagement"]
    print(f"\n  C. Engagement next-state log-loss: marginal {c['marginal']:.3f}  "
          f"population {c['population']:.3f}  personal {c['personal']:.3f}")
    print(f"     accuracy: marginal {c['acc_marginal']:.3f}  population {c['acc_population']:.3f}"
          f"  personal {c['acc_personal']:.3f}")
    dd = v["D_eeg"]
    print(f"\n  D. Answer prediction: twin {dd['twin']['log_loss']:.4f} / AUC {dd['twin']['auc']:.3f}"
          f"   twin+EEG {dd['twin_eeg']['log_loss']:.4f} / AUC {dd['twin_eeg']['auc']:.3f}")
    e = dd["eeg_vs_no_eeg"]
    print(f"     EEG - no EEG logloss {e['mean']:+.4f}  95% CI {e['ci95'][0]:+.4f}..{e['ci95'][1]:+.4f}")


if __name__ == "__main__":
    main()
