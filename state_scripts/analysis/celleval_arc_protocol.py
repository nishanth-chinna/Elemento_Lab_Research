#!/usr/bin/env python
"""Evaluate a STATE prediction dir exactly as Arc's own `state tx predict` does.

Replicates state/_cli/_tx/_predict.py:809-852 verbatim: split by cell type, one
MetricsEvaluator per cell type, pdex_kwargs=dict(exp_post_agg=True, is_log1p=True),
skip pearson_edistance + clustering_agreement.

The cell-eval CLI cannot express this: `cell-eval run` forwards only cpm_filter and
epsilon to pdex and never sets exp_post_agg/is_log1p, so a CLI run computes DE differently
from the published protocol. metric_configs is {} because embed_key is X_hvg, which is the
branch Arc takes for that key.
"""
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dir")
    ap.add_argument("--pert-col", default="gene")
    ap.add_argument("--control-pert", default="non-targeting")
    ap.add_argument("--celltype-col", default="cell_type")
    ap.add_argument("--profile", default="full")
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()

    import anndata as ad
    from cell_eval import MetricsEvaluator
    from cell_eval.utils import split_anndata_on_celltype

    ev = Path(a.eval_dir)
    out = Path(a.outdir or ev / "arc_protocol_eval")
    out.mkdir(parents=True, exist_ok=True)

    print(f"reading {ev}/adata_real.h5ad", flush=True)
    real = ad.read_h5ad(ev / "adata_real.h5ad")
    print(f"reading {ev}/adata_pred.h5ad", flush=True)
    pred = ad.read_h5ad(ev / "adata_pred.h5ad")
    print(f"real {real.shape}  pred {pred.shape}", flush=True)

    ct_real = split_anndata_on_celltype(adata=real, celltype_col=a.celltype_col)
    ct_pred = split_anndata_on_celltype(adata=pred, celltype_col=a.celltype_col)
    assert len(ct_real) == len(ct_pred), f"{len(ct_real)} != {len(ct_pred)}"
    print(f"cell types: {sorted(ct_real)}", flush=True)

    pdex_kwargs = dict(exp_post_agg=True, is_log1p=True)   # Arc's values

    for ct in ct_real.keys():
        print(f"\n=== {ct}: real {ct_real[ct].shape} pred {ct_pred[ct].shape} ===", flush=True)
        MetricsEvaluator(
            adata_pred=ct_pred[ct],
            adata_real=ct_real[ct],
            control_pert=a.control_pert,
            pert_col=a.pert_col,
            outdir=str(out),
            prefix=ct,
            pdex_kwargs=pdex_kwargs,
            num_threads=a.threads,
        ).compute(
            profile=a.profile,
            metric_configs={},   # embed_key is X_hvg -> Arc takes the empty branch
            skip_metrics=["pearson_edistance", "clustering_agreement"],
        )
        print(f"  wrote {ct} results to {out}", flush=True)
    print(f"\ndone -> {out}")


if __name__ == "__main__":
    main()
