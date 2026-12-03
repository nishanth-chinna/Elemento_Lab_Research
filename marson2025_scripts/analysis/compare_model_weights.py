"""
Compare two fine-tuned checkpoints tensor by tensor.

Answers how reproducible fine-tuning is under a fixed seed. set_seed(42) covers random,
numpy, torch and cudnn, but torch.use_deterministic_algorithms is never set, so the
scatter/index_add kernels torch_geometric uses accumulate in nondeterministic order on GPU.
Bitwise identity is therefore not expected; what matters is whether the differences are at
float-noise level or large enough to move a ranking.

  python3 compare_model_weights.py --a <run_a>/models/best_model.pt --b <run_b>/...
"""
import argparse
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, type=Path)
    ap.add_argument("--b", required=True, type=Path)
    ap.add_argument("--show", type=int, default=15, help="worst N tensors to print")
    args = ap.parse_args()

    sa = torch.load(args.a, map_location="cpu")
    sb = torch.load(args.b, map_location="cpu")
    print(f"A {args.a}\nB {args.b}\n")

    only_a, only_b = sorted(set(sa) - set(sb)), sorted(set(sb) - set(sa))
    if only_a or only_b:
        print(f"key mismatch: {len(only_a)} only in A, {len(only_b)} only in B")
        for k in (only_a + only_b)[:10]:
            print(f"  {k}")
    shared = [k for k in sa if k in sb]

    rows, identical, n_params = [], 0, 0
    for k in shared:
        x, y = sa[k], sb[k]
        if x.shape != y.shape:
            rows.append((k, float("inf"), float("inf"), x.numel(), "SHAPE MISMATCH"))
            continue
        xf, yf = x.float().flatten(), y.float().flatten()
        n_params += xf.numel()
        if torch.equal(x, y):
            identical += 1
            continue
        diff = (xf - yf).abs()
        scale = xf.abs().mean().item()
        rel = diff.mean().item() / scale if scale > 0 else float("nan")
        rows.append((k, diff.max().item(), rel, xf.numel(), ""))

    print(f"tensors: {len(shared)} shared, {identical} bitwise identical, "
          f"{len(rows)} differing")
    print(f"parameters compared: {n_params:,}")

    if not rows:
        print("\nCheckpoints are bitwise identical. Fine-tuning is fully reproducible here.")
        return

    rows.sort(key=lambda r: -r[1])
    print(f"\nworst {min(args.show, len(rows))} tensors by max |diff|:")
    print(f"  {'tensor':<52} {'max|diff|':>11} {'mean rel':>10} {'params':>12}")
    for k, mx, rel, n, note in rows[:args.show]:
        print(f"  {k:<52} {mx:>11.3e} {rel:>10.3e} {n:>12,} {note}")

    all_max = np.array([r[1] for r in rows])
    all_rel = np.array([r[2] for r in rows])
    print(f"\nacross differing tensors:")
    print(f"  max |diff|  : median {np.median(all_max):.3e}  worst {all_max.max():.3e}")
    print(f"  mean relative difference: median {np.nanmedian(all_rel):.3e}  "
          f"worst {np.nanmax(all_rel):.3e}")

    worst = all_max.max()
    if worst < 1e-6:
        verdict = "float-noise level: reproducible for practical purposes"
    elif worst < 1e-3:
        verdict = "small but above float noise: predictions will shift slightly"
    else:
        verdict = "LARGE: the two runs learned materially different weights"
    print(f"\nverdict: {verdict}")


if __name__ == "__main__":
    main()
