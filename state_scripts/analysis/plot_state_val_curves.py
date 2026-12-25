#!/usr/bin/env python
"""Validation curves for the STATE shared-split runs, with the plateau marked.

val_loss here is the energy distance over cell sets, which the collapse analysis showed can
be minimised by a GENERIC response -- so read these as a compute-budget guide, not as
evidence of perturbation specificity.
"""
import argparse
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
# tahoe_best lost on every metric and its run was deleted; its metrics.csv survives at
# results/cd4_perturb/analysis/state/archive_tahoebest/version_0/ if the curve is needed again.
RUNS = {
    "state (1/1 enc-dec, 768)": "state_cd4_perturb_shared_1e-4_shared_state",
    "protected axis (10,362 genes, batch 16)": "state_cd4_perturb_prot_cs_1e-4_protbatch16",
}
COL = {"state (1/1 enc-dec, 768)": "#2f6f9f",
       "protected axis (10,362 genes, batch 16)": "#c2522d"}


def load(run):
    f = glob.glob(str(ROOT / f"results/cd4_perturb/state/{run}/*/version_0/metrics.csv"))
    if not f:
        return None
    d = pd.read_csv(f[0])
    if "val_loss" not in d.columns:
        return None
    return d[["step", "val_loss"]].dropna().reset_index(drop=True)


def last_improvement(v, rel=0.005):
    best, step = np.inf, None
    for _, r in v.iterrows():
        if r.val_loss < best * (1 - rel):
            best, step = r.val_loss, int(r.step)
    return step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/cd4_perturb/analysis/state/val_curves.png"))
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)

    data = {k: load(v) for k, v in RUNS.items()}
    data = {k: v for k, v in data.items() if v is not None and len(v)}
    if not data:
        raise SystemExit("no metrics.csv found for either run")

    fig, ax = plt.subplots(1, 1, figsize=(7.5, 4.8))
    for k, v in data.items():
        c = COL[k]
        ax.plot(v.step, v.val_loss, lw=1.1, color=c, alpha=.85, label=k)
        i = int(v.val_loss.idxmin())
        ax.scatter([v.step[i]], [v.val_loss[i]], s=55, color=c, zorder=5,
                   edgecolor="white", linewidth=1.2)
        ax.annotate(f"min {v.val_loss[i]:.4f}\n@ {int(v.step[i]):,}",
                    (v.step[i], v.val_loss[i]), textcoords="offset points",
                    xytext=(8, 10), fontsize=8, color=c)
        li = last_improvement(v)
        if li:
            ax.axvline(li, color=c, ls=":", lw=1, alpha=.65)
    ax.set(xlabel="step", ylabel="val_loss (energy distance)",
           title="STATE validation loss, shared 70-15-15 split")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.18, lw=.6)
    fig.text(.5, -.02, "dotted line = last >0.5% improvement. val_loss is a distributional "
             "loss and can be minimised by a generic response; it is a budget guide, not "
             "evidence of perturbation specificity.", ha="center", fontsize=7.5, color="#555")
    fig.tight_layout()
    fig.savefig(out, dpi=165, bbox_inches="tight")
    print(f"wrote {out}")
    for k, v in data.items():
        i = int(v.val_loss.idxmin())
        print(f"  {k}: min {v.val_loss[i]:.4f} @ {int(v.step[i]):,}; "
              f"last >0.5% improvement @ {last_improvement(v):,}; "
              f"end {v.val_loss.iloc[-1]:.4f} @ {int(v.step.iloc[-1]):,}")


if __name__ == "__main__":
    main()
