"""
Score a trained STATE model on the LUAD CD4 TILs, using the same readout as scGPT.

STATE does its own inference: `state tx infer` takes an AnnData plus a trained run
directory and writes a predicted AnnData. So this script does not reimplement prediction
-- it shells out to STATE, then hands the predicted expression to the SAME scoring code
the scGPT pipeline uses (state_scripts/luad/scoring.py, verified equivalent to
perturbation_predict_cd4_perturb.py to float precision).

That shared readout is the point. The whole comparison is "does STATE rank the LUAD
regulators better than scGPT", and that question is only answerable if the scoring is
byte-identical between them. Reimplementing it per backend is how the two results would
quietly stop being comparable.

One real difference from the scGPT path, worth stating rather than hiding: STATE models
SETS of cells (cell_set_len=128) with a distributional loss, not one cell at a time. Its
prediction for a perturbation is a shifted population, so the per-perturbation vector
scored here is the mean over that predicted population. The scGPT path averages over a
fixed pool of control cells. Both reduce to a mean expression vector, but they are not
the same estimator.

Usage:
    python state_predict_cd4_perturb.py --condition rest --lr 1e-4
"""
import argparse
import os
import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
sys.path.insert(0, str(HERE))
from scoring import SignatureScorer, write_baseline_tables, candidates_only  # noqa: E402

CONTRASTS = [("cyto", "exhaust"), ("mem_eff", "exhaust"),
             ("naive_cm", "exhaust"), ("mem_eff", "treg"), ("naive_cm", "treg")]
BASELINE_GENES = {"reep5": "REEP5", "emc7": "EMC7"}


def panels_and_candidates():
    """
    Signature panels and candidate list, read from the scGPT predict script.

    Parsed, not copied: these must be identical across backends or the two models are
    being scored on different gene sets. The gene-list preflight in evaluate_runs.py
    checks preprocess/predict/SIGS agree; this keeps STATE inside that same contract.
    """
    src = (ROOT / "scripts/cd4_perturb_scripts/perturbation_predict"
           / "perturbation_predict_cd4_perturb.py").read_text(encoding="utf-8")
    want = {"cytotoxicity_signature", "mem_eff_signature", "exhaustion_signature",
            "naive_cm_signature", "treg_signature", "candidate_genes"}
    got = {}
    for node in ast.parse(src).body:
        if not (isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in want):
            continue
        name = node.targets[0].id
        if name in got:
            continue          # candidate_genes is rebound as list(dict.fromkeys(...));
        try:                  # keep the first, literal binding
            got[name] = ast.literal_eval(node.value)
        except ValueError:
            continue
    panels = {"cyto": got["cytotoxicity_signature"], "mem_eff": got["mem_eff_signature"],
              "exhaust": got["exhaustion_signature"], "naive_cm": got["naive_cm_signature"],
              "treg": got["treg_signature"]}
    return panels, got["candidate_genes"]


def run_state_infer(model_dir, adata_in, adata_out, pert_col="gene",
                    control="non-targeting", celltype_col="cell_type",
                    embed_key=None, batch_col=None):
    """
    Invoke `state tx infer` and return the path it wrote.
    """
    # envs/state_env has transformers 5.15.0, which cannot even construct the pretrained
    # checkpoints' 328-dim / 12-head backbone (validate_architecture rejects hidden_size %
    # num_attention_heads != 0 regardless of head_dim). envs/state_conda pins
    # transformers<5 and pandas<3 and is the working env. Overridable via STATE_ENV.
    exe = ROOT / "envs" / os.environ.get("STATE_ENV", "state_conda") / "bin" / "state"
    if not exe.exists():
        raise SystemExit(f"state CLI not found at {exe} (STATE_ENV="
                         f"{os.environ.get('STATE_ENV','state_conda')!r})")
    cmd = [str(exe), "tx", "infer",
           "--model-dir", str(model_dir),
           "--adata", str(adata_in),
           "--pert-col", pert_col,
           "--control-pert", control,
           "--celltype-col", celltype_col,
           "--output", str(adata_out)]
    # an X_hvg model reads obsm/X_hvg, not .X; without this it gets 18,130 dims for a
    # 2,014-dim input. batch_col is explicit because infer maps unknown donors to index 0
    # with only a printed warning.
    if embed_key:
        cmd += ["--embed-key", embed_key]
    if batch_col:
        cmd += ["--batch-col", batch_col]
    print("  " + " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-3000:])
        print(res.stderr[-3000:], file=sys.stderr)
        raise SystemExit(f"state tx infer failed (exit {res.returncode})")
    return Path(adata_out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", default="rest", choices=["rest", "stim8hr", "stim48hr"])
    ap.add_argument("--lr", default="1e-4")
    ap.add_argument("--data-tag", default=os.environ.get("DATA_TAG", ""),
                    help="must match the DATA_TAG the train stage used (e.g. v2)")
    ap.add_argument("--run-suffix", default=os.environ.get("RUN_SUFFIX", ""),
                    help="must match the RUN_SUFFIX the train stage used (e.g. _SMOKE)")
    ap.add_argument("--skip-infer", action="store_true",
                    help="reuse an existing *_simulated.h5ad instead of rerunning inference")
    ap.add_argument("--run-dir", default=None,
                    help="explicit trained run dir; the default path assumes the old "
                         "state_cd4_perturb_<cond> layout and cannot find a cd4_perturb run")
    ap.add_argument("--luad", default=None,
                    help="LUAD h5ad; use the _xhvg build for an embed_key=X_hvg model")
    ap.add_argument("--embed-key", default=None, help="e.g. X_hvg")
    ap.add_argument("--batch-col", default=None, help="e.g. donor")
    a = ap.parse_args()

    import scanpy as sc

    # Mirror the submit script's RUN construction exactly:
    #   results/cd4_perturb/state/state_cd4_perturb_<cond>[_<DATA_TAG>]_<lr>[<RUN_SUFFIX>]
    # Without this the predict stage looks only for the untagged v1 path and cannot score a
    # v2 run or a _SMOKE run at all.
    dsfx = f"_{a.data_tag}" if a.data_tag else ""
    run_dir = (Path(a.run_dir) if a.run_dir else
               ROOT / "results" / f"state_cd4_perturb_{a.condition}{dsfx}_{a.lr}{a.run_suffix}")
    if not run_dir.exists():
        raise SystemExit(f"no trained run at {run_dir}; run the train stage first")
    out_root = run_dir / "CD4_LUAD" / "signature_pert_results"
    out_root.mkdir(parents=True, exist_ok=True)

    panels, candidate_genes = panels_and_candidates()
    candidate_perts = [f"{g}+ctrl" for g in candidate_genes]

    luad = Path(a.luad) if a.luad else ROOT / "data" / "CD4_LUAD_data" / "CD4_raw_data.h5ad"
    sim = run_dir / f"LUAD_{a.condition}_simulated.h5ad"
    if not a.skip_infer or not sim.exists():
        print(f"running STATE inference on {luad}"
              f"{f' (embed_key={a.embed_key})' if a.embed_key else ''}")
        run_state_infer(run_dir, luad, sim, embed_key=a.embed_key, batch_col=a.batch_col)
    print(f"reading predictions from {sim}")
    pred = sc.read_h5ad(sim)

    gene_names = (pred.var["gene_name"] if "gene_name" in pred.var.columns
                  else pred.var_names).astype(str)
    scorer = SignatureScorer(gene_names, panels)
    scorer.report_coverage()

    dense = lambda m: np.asarray(m.todense()) if hasattr(m, "todense") else np.asarray(m)
    pert_col = "gene" if "gene" in pred.obs.columns else "condition"
    labels = pred.obs[pert_col].astype(str)

    # one mean expression vector per predicted perturbation population
    cache = {}
    for g in labels.unique():
        rows = np.where(labels.values == g)[0]
        if len(rows) == 0:
            continue
        key = g if g.endswith("+ctrl") or g == "non-targeting" else f"{g}+ctrl"
        cache[key] = dense(pred.X[rows]).mean(axis=0)
    print(f"  {len(cache)} predicted perturbation populations")

    ctrl_key = next((k for k in ("non-targeting", "ctrl") if k in cache), None)
    if ctrl_key is None:
        raise SystemExit("no control population in the STATE output; cannot form deltas")
    raw_ctrl = cache[ctrl_key]

    baselines = {"raw": raw_ctrl}
    for tag, gene in BASELINE_GENES.items():
        k = f"{gene}+ctrl"
        baselines[tag] = cache[k] if k in cache else raw_ctrl
        if k not in cache:
            print(f"  WARNING: {gene} baseline absent from the STATE output, "
                  f"falling back to the raw control mean (its table will equal *_raw)")

    splits = {k: "candidate" if k in candidate_perts else "external" for k in cache}
    frames = {}
    for tag, ctrl_vec in baselines.items():
        rows = []
        for k, vec in cache.items():
            if k == ctrl_key:
                continue
            r = {"perturbation": k, "split": splits.get(k, "?")}
            r.update(scorer.score(vec, ctrl_vec, k.split("+")[0], CONTRASTS))
            rows.append(r)
        frames[tag] = pd.DataFrame(rows)

    write_baseline_tables(frames, out_root, f"LUAD_signature_scores_{a.condition}",
                          "mem_eff_minus_exhaust_delta", candidate_perts)

    z = scorer.zscore_table({k: v for k, v in cache.items() if k != ctrl_key},
                            splits, CONTRASTS)
    if not z.empty:
        zp = out_root / f"LUAD_signature_scores_{a.condition}_zscore.csv"
        z.sort_values("mem_eff_minus_exhaust_zscore", ascending=False).to_csv(zp, index=False)
        print(f"Saved z-score scores to {zp}")
        zc = candidates_only(z, candidate_perts)
        if not zc.empty:
            zcp = out_root / f"LUAD_signature_scores_{a.condition}_zscore_candidate.csv"
            zc.to_csv(zcp, index=False)
            print(f"Saved z-score candidate scores ({len(zc)} genes) to {zcp}")

    print(f"\nDone. Results in {out_root}")


if __name__ == "__main__":
    main()
