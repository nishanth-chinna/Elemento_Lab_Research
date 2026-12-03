"""
Positive control: does the model predict the MEASURED signature shift of a knockout?

Every accuracy number so far has been scored against EXPECTED_DIRECTION, a literature
table. When that comes out at chance, three explanations are indistinguishable:

  1. the model does not predict signature-level effects,
  2. EXPECTED_DIRECTION is unreliable,
  3. the two-signature contrast discards the signal before it is scored.

This separates them by replacing the literature with measurement. For each held-out
test perturbation the screen itself says what happened: compare the perturbed cells
with the control cells in the SAME dataset and read off the shift. That is ground
truth, not annotation, and it exists for all ~59 test perturbations rather than the
handful of candidates that were actually screened.

    measured(g) = [mean(mem_eff) - mean(exhaust)] in cells of condition "g+ctrl"
                - [mean(mem_eff) - mean(exhaust)] in ctrl cells

    predicted(g) = the model's net z-score for g, from the Marson-ctrl scoring
                   (in-distribution: the model applies g to Marson control cells)

Read the result as:
    strong rank agreement  -> the model works; EXPECTED_DIRECTION is the weak link
    no agreement, but sign accuracy above chance -> partial signal, lossy readout
    neither                -> the model does not predict this quantity, full stop

Leave-one-out is applied to BOTH sides. A knockout drives its own transcript toward
zero, so if the perturbed gene sits in a panel it shifts that panel's mean for purely
arithmetic reasons -- on the measured side as much as the predicted one. Not removing
it would manufacture agreement out of an artefact.

Usage:
    python measured_vs_predicted_direction.py --condition rest
    python measured_vs_predicted_direction.py --condition rest --run rest_5e-6
"""
import argparse, ast, glob, os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/athena/cayuga_0014/scratch/nic4030"


def panels_and_directions():
    """
    Signature panels and the expected-direction table, imported from evaluate_runs.py.

    Parsed rather than copied: a fourth copy of these lists is exactly the drift the
    gene-list preflight exists to catch.
    """
    src = open(os.path.join(HERE, "evaluate_runs.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in ("SIGS", "EXPECTED_DIRECTION"):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out["SIGS"], out["EXPECTED_DIRECTION"]


def measured_shift(adata, sigs, fav_key, unfav_key, test_perts):
    """
    Observed net signature shift per perturbation, from the screen itself.
    """
    genes = pd.Index(adata.var["gene_name"].astype(str))
    idx = {k: [genes.get_loc(g) for g in v if g in genes] for k, v in sigs.items()}
    cond = adata.obs["condition"].astype(str).values
    X = adata.X
    dense = lambda m: np.asarray(m.todense()) if hasattr(m, "todense") else np.asarray(m)

    ctrl_rows = np.where(cond == "ctrl")[0]
    ctrl_mat = dense(X[ctrl_rows]).mean(axis=0)

    rows = []
    for p in test_perts:
        sel = np.where(cond == p)[0]
        if len(sel) < 10:
            continue
        pert_mat = dense(X[sel]).mean(axis=0)
        gene = p.split("+")[0]
        drop = genes.get_loc(gene) if gene in genes else None
        f = [i for i in idx[fav_key] if i != drop]
        u = [i for i in idx[unfav_key] if i != drop]
        if not f or not u:
            continue
        net_p = pert_mat[f].mean() - pert_mat[u].mean()
        net_c = ctrl_mat[f].mean() - ctrl_mat[u].mean()
        rows.append({"perturbation": p, "gene": gene, "n_cells": len(sel),
                     "measured_delta": float(net_p - net_c),
                     "in_panel": drop is not None and (drop in idx[fav_key] or drop in idx[unfav_key])})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", default="rest", choices=["rest", "stim8hr", "stim48hr"])
    ap.add_argument("--run", default=None,
                    help="results dir suffix, e.g. rest_5e-6. Default: every scored run of the condition.")
    ap.add_argument("--axis", default="mem_eff_minus_exhaust")
    ap.add_argument("--outdir", default=HERE)
    a = ap.parse_args()

    sigs, expected = panels_and_directions()
    fav, unfav = a.axis.replace("_minus_", "|").split("|")

    import scanpy as sc
    h5 = f"{ROOT}/data/marson2025_data/marson2025_{a.condition}/perturb_processed.h5ad"
    print(f"loading {h5}")
    adata = sc.read_h5ad(h5)

    runs = ([a.run] if a.run else
            sorted(os.path.basename(d).replace("marson2025_", "").replace("perturbation_results_", "")
                   for d in glob.glob(f"{ROOT}/results/marson2025_{a.condition}_*perturbation_results_*")
                   if os.path.exists(f"{d}/marson2025_ctrl/signature_pert_results/Marson_ctrl_signature_scores_zscore.csv")))
    if not runs:
        sys.exit(f"no scored runs found for condition {a.condition}")

    # the split labels are identical across runs of a condition, so read them once
    first = runs[0]
    sgp = "scgenept_" if "scgenept" in first else ""
    lr = first.split("_")[-1]
    pred0 = pd.read_csv(f"{ROOT}/results/marson2025_{a.condition}_{sgp}perturbation_results_{lr}"
                        f"/marson2025_ctrl/signature_pert_results/Marson_ctrl_signature_scores_zscore.csv")
    test_perts = pred0.loc[pred0["split"] == "test", "perturbation"].tolist()
    print(f"test perturbations: {len(test_perts)}")

    meas = measured_shift(adata, sigs, fav, unfav, test_perts)
    print(f"measured shift computed for {len(meas)} perturbations "
          f"(median {int(meas.n_cells.median())} cells each)\n")

    zcol = f"{a.axis}_zscore"
    results, merged_all = [], []
    for r in runs:
        sgp = "scgenept_" if "scgenept" in r else ""
        lr = r.split("_")[-1]
        f = (f"{ROOT}/results/marson2025_{a.condition}_{sgp}perturbation_results_{lr}"
             f"/marson2025_ctrl/signature_pert_results/Marson_ctrl_signature_scores_zscore.csv")
        pred = pd.read_csv(f)
        if zcol not in pred.columns:
            continue
        m = meas.merge(pred[["perturbation", zcol]], on="perturbation", how="inner")
        if len(m) < 20:
            continue
        m = m.rename(columns={zcol: "predicted"})
        rho, p_rho = spearmanr(m.measured_delta, m.predicted)
        # sign agreement: predicted is a z-score centred on the perturbation mean, so
        # compare against its own median rather than against zero
        pred_pos = m.predicted > m.predicted.median()
        meas_pos = m.measured_delta > 0
        ok = int((pred_pos == meas_pos).sum())
        p_bin = binomtest(ok, len(m), 0.5).pvalue
        results.append({"run": r, "n": len(m), "spearman": rho, "p_spearman": p_rho,
                        "sign_correct": ok, "sign_acc": 100 * ok / len(m), "p_sign": p_bin})
        m["run"] = r
        merged_all.append(m)

    R = pd.DataFrame(results).sort_values("spearman", ascending=False)
    print(f"{'run':26s} {'n':>4s} {'spearman':>9s} {'p':>9s} {'sign acc':>9s} {'p':>9s}")
    for _, x in R.iterrows():
        print(f"{x['run']:26s} {int(x['n']):>4d} {x['spearman']:>+9.3f} {x['p_spearman']:>9.3g} "
              f"{x['sign_acc']:>8.1f}% {x['p_sign']:>9.3g}")

    out = os.path.join(a.outdir, f"measured_vs_predicted_{a.condition}.csv")
    pd.concat(merged_all).to_csv(out, index=False)
    R.to_csv(os.path.join(a.outdir, f"measured_vs_predicted_{a.condition}_summary.csv"), index=False)
    print(f"\nwrote {out}")
    print(f"      {os.path.join(a.outdir, f'measured_vs_predicted_{a.condition}_summary.csv')}")
    print(f"\nreference: {len(meas)} test perturbations, "
          f"{int(meas.in_panel.sum())} of which sit inside a scored panel (leave-one-out applied)")


if __name__ == "__main__":
    main()
