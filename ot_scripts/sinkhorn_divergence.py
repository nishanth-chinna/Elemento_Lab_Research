#!/usr/bin/env python
"""Debiased Sinkhorn divergence between transported cells and the LUAD target.

    S_e(a,b) = OT_e(a,b) - 0.5*OT_e(a,a) - 0.5*OT_e(b,b)

The self-terms are what make it a divergence: raw entropic OT does not vanish when the two
distributions are identical, so OT_e(a,b) alone confounds "far apart" with "diffuse".

Why this rather than W2: empirical W2 converges at n^(-1/d) and at d~4875 that is hopeless.
Measured on synthetic data at this exact dimension and n=1500, W2 returns ~0.977 whether
the true distance is zero or large -- the whole observed range across the ten OT runs
(0.922-1.056) sits inside that noise. Sinkhorn divergence at moderate eps inherits the
n^(-1/2) sample complexity of an MMD while still being geometry-aware.
"""
import glob, json, os, time
import anndata as ad, numpy as np, scanpy as sc, scipy.sparse as sp, ot

ROOT="/athena/cayuga_0014/scratch/nic4030"
N, EPS, ITER = 700, 0.5, 2000
rng=np.random.default_rng(0)

def ote(A,B,scale):
    M=ot.dist(A,B,metric="sqeuclidean")/scale
    return float(ot.bregman.sinkhorn2(np.ones(len(A))/len(A), np.ones(len(B))/len(B),
                                      M, reg=EPS, numItermax=ITER, method="sinkhorn_log"))

def sdiv(X,Y,s): return ote(X,Y,s)-0.5*ote(X,X,s)-0.5*ote(Y,Y,s)

luad_raw=sc.read_h5ad(f"{ROOT}/data/CD4_LUAD_data/CD4_raw_data.h5ad"); cache={}
def target(genes):
    k=len(genes)
    if k not in cache:
        l=luad_raw[:,[g for g in genes if g in set(luad_raw.var_names)]].copy()
        l.X=l.layers["counts"].copy(); sc.pp.normalize_total(l,target_sum=1e4); sc.pp.log1p(l)
        X=l.X; X=np.asarray(X.todense() if sp.issparse(X) else X, dtype=np.float32)
        Z=(X-X.mean(0))/(X.std(0)+1e-8)
        s=rng.choice(len(Z),3000,replace=False)
        cache[k]=(Z,float(np.median(ot.dist(Z[s[:1500]],Z[s[1500:]],metric="sqeuclidean"))))
    return cache[k]

out={}; t0=time.time()
for f in sorted(glob.glob(f"{ROOT}/results/ot_nopca_*/transported_stim8hr_ctrl_to_luad.h5ad")):
    d=os.path.dirname(f); r=os.path.basename(d).replace("ot_nopca_","")
    t=ad.read_h5ad(f); Z,S=target(list(t.var_names))
    zi=Z[rng.choice(len(Z),N,replace=False)]
    b=sdiv(t.obsm["X_pca_source"][rng.choice(t.n_obs,N,replace=False)],zi,S)
    a=sdiv(t.obsm["X_pca_transported"][rng.choice(t.n_obs,N,replace=False)],zi,S)
    out[r]=(b,a); print(f"  {r:16s} {b:>8.4f} -> {a:>8.4f}   [{time.time()-t0:.0f}s]", flush=True)
json.dump(out, open(f"{ROOT}/results/ot_sinkhorn_div.json","w"))
print("done")
