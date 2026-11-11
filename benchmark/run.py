"""
benchmark/run.py  — Entry point.
Run from project root as: python -m benchmark.run  [args]

Data expected at --data_dir (default: ./data/processed/scalograms):
  scalograms.npy    (N, 14, 64, 128)  float16  — precomputed CWT (memory-mapped)
  windows_raw.npy   (N, 14, 128)      float32  — sub-windowed raw EEG
  labels.npy        (N,)              int64    — class labels 0-4
  subject_ids.npy   (N,)              str      — UUID participant IDs
"""
import sys, os, gc, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from sklearn.model_selection import GroupKFold

from benchmark.config import get_args, FREQS_ASC
from benchmark.data.loader import load_dataset
from benchmark.data.dataset import (
    ArchADataset, ArchBDataset, ArchCDataset, ArchDDataset
)
from benchmark.features.erds        import get_erds
from benchmark.features.nonlinear   import get_nonlinear
from benchmark.features.graph_nodes import get_node_feats
from benchmark.features.riemannian  import get_riemannian
from benchmark.models.arch_a import ArchA
from benchmark.models.arch_b import ArchB
from benchmark.models.arch_c import ArchC
from benchmark.models.arch_d import ArchD
from benchmark.training.trainer     import run_fold
from benchmark.training.leaderboard import save_and_print, ARCH_DESC


ARCH_MODEL = {"A": ArchA, "B": ArchB, "C": ArchC, "D": ArchD}

DATASET_FACTORY = {
    "A": lambda idx, X, y, sc, **kw: ArchADataset(idx, X, y, sc),
    "B": lambda idx, X, y, sc, **kw: ArchBDataset(idx, X, y, sc, kw["nf"], kw["nl"], FREQS_ASC),
    "C": lambda idx, X, y, sc, **kw: ArchCDataset(idx, X, y, sc, kw["nf"], kw["rf"], FREQS_ASC),
    "D": lambda idx, X, y, sc, **kw: ArchDDataset(idx, X, y, sc, FREQS_ASC),
}


def main():
    args = get_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*65}")
    print(f"  CogProfile-Net  —  Overnight Benchmark")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Device : {DEVICE}")
    if torch.cuda.is_available():
        print(f"  GPU    : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    print(f"  Archs  : {args.archs}   Folds: {args.folds}   Epochs: {args.epochs}")
    print(f"  Data   : {args.data_dir}")
    print(f"{'='*65}\n")

    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    print("Loading dataset ...")
    scalograms, X_raw, y, subj_ids = load_dataset(args.data_dir)
    N = len(y)

    # ── Precompute secondary features (cached) ────────────────────────────────
    print("\nPreparing secondary features ...")
    get_erds(args.cache_dir, scalograms, subj_ids)

    needed_b_c  = any(a in args.archs for a in ["B","C"])
    node_feats  = get_node_feats(args.cache_dir, X_raw)   if needed_b_c         else None
    nonlin_feats= get_nonlinear (args.cache_dir, X_raw)   if "B" in args.archs  else None
    riem_feats  = get_riemannian(args.cache_dir, X_raw)   if "C" in args.archs  else None

    ds_kw = dict(nf=node_feats, nl=nonlin_feats, rf=riem_feats)

    # ── Fold splits (GroupKFold — no subject leakage) ─────────────────────────
    gkf    = GroupKFold(n_splits=args.folds)
    splits = []
    for trn, te in gkf.split(np.arange(N), y, groups=subj_ids):
        n_val  = max(1, int(len(np.unique(subj_ids[trn])) * 0.2))
        val_s  = set(np.unique(subj_ids[trn])[:n_val])
        vm     = np.array([subj_ids[i] in val_s for i in trn])
        splits.append((trn[~vm], trn[vm], te))

    # ── Main benchmark loop ───────────────────────────────────────────────────
    all_results = {}
    for arch in args.archs:
        if arch not in ARCH_MODEL:
            print(f"  Unknown arch '{arch}' — skipping"); continue
        print(f"\n{'='*65}")
        print(f"  ARCHITECTURE {arch}: {ARCH_DESC.get(arch,'')}")
        print(f"{'='*65}")

        fold_results = []
        oof = []
        t0 = time.time()

        for fi, (trn_idx, val_idx, te_idx) in enumerate(splits):
            print(f"\n  Fold {fi+1}/{args.folds}  "
                  f"(trn={len(trn_idx):,}  val={len(val_idx):,}  te={len(te_idx):,})")

            ds_trn = DATASET_FACTORY[arch](trn_idx, X_raw, y, scalograms, **ds_kw)
            ds_val = DATASET_FACTORY[arch](val_idx, X_raw, y, scalograms, **ds_kw)
            ds_te  = DATASET_FACTORY[arch](te_idx,  X_raw, y, scalograms, **ds_kw)

            model = (ArchC(args.ablation) if arch == "C" else ARCH_MODEL[arch]()).to(DEVICE)
            m = run_fold(arch, model, ds_trn, ds_val, ds_te, args, DEVICE)
            if "outputs" in m:
                o = m.pop("outputs")
                oof.append({**o, "index": te_idx, "fold": np.full(len(te_idx), fi)})
            fold_results.append(m)

            print(f"\n    Fold {fi+1} result: "
                  f"acc={m['acc']*100:.2f}%  f1={m['f1']:.4f}  kappa={m['kappa']:.4f}")

            del model; gc.collect(); torch.cuda.empty_cache()

        if oof:
            tag = arch if args.ablation == "none" else f"{arch}_{args.ablation}"
            path = Path(args.out_dir) / f"oof_{tag}.npz"
            np.savez(path, **{k: np.concatenate([o[k] for o in oof]) for k in oof[0]})
            print(f"  Saved out-of-fold outputs -> {path}")

        accs = [r["acc"] for r in fold_results]
        all_results[arch] = {
            "description":  ARCH_DESC.get(arch, ""),
            "folds":        fold_results,
            "mean_acc":     float(np.mean(accs)),
            "std_acc":      float(np.std(accs)),
            "mean_f1":      float(np.mean([r["f1"]    for r in fold_results])),
            "mean_kappa":   float(np.mean([r["kappa"] for r in fold_results])),
            "elapsed_h":    (time.time() - t0) / 3600.,
        }
        print(f"\n  Arch {arch} DONE: "
              f"{np.mean(accs)*100:.2f}% ± {np.std(accs)*100:.2f}%")

    save_and_print(all_results, args.out_dir)


if __name__ == "__main__":
    main()
