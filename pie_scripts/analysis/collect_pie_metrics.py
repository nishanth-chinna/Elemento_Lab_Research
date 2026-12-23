#!/usr/bin/env python3
"""Collect PIE training/eval metrics for the lr sweep into one table.

PIE has no CSV logger and Lightning overwrites its progress bar, so per-step curves do not
survive. What does: the ModelCheckpoint callback inside best_auprc.ckpt carries the monitored
best val/binary_auprc, and the job log keeps the final train/val loss line.

Reads the ckpt metadata WITHOUT loading 893MB of weights: unpickles only data.pkl from the
zip with tensor rebuilds stubbed out.
"""
from __future__ import annotations
import os
import argparse, io, json, pickle, re, zipfile
from pathlib import Path

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
RUNS = ROOT / "results/cd4_perturb/pie"
LOGS = ROOT / "logs/train"
OUT  = ROOT / "results/cd4_perturb/analysis/pie/training"


class _Stub:
    def __init__(self, *a, **k): pass
    def __repr__(self): return "<stub>"


class _StorageRef:
    """Marker for a torch storage class, so persistent_load knows the dtype."""
    def __init__(self, name): self.name = name


_FMT = {"FloatStorage": ("f", 4), "DoubleStorage": ("d", 8), "HalfStorage": ("e", 2),
        "LongStorage": ("q", 8), "IntStorage": ("i", 4)}


def ckpt_meta(p: Path) -> dict:
    """Read epoch/global_step/monitor/best_score from the ckpt WITHOUT loading the weights.

    Unpickles only data.pkl and, for persistent storage ids, reads just that storage's bytes
    out of the zip -- a 0-d monitored score is 4 bytes, not 893MB.
    """
    import io, pickle, struct, zipfile

    zf = zipfile.ZipFile(p)
    names = zf.namelist()
    pkl = next((n for n in names if n.endswith("data.pkl")), None)
    if not pkl:
        return {}
    prefix = pkl[: -len("data.pkl")]

    def read_storage(key, dtype_name, numel):
        fmt = _FMT.get(dtype_name)
        if fmt is None or numel is None or numel > 64:
            return None                       # only small scalars are worth fetching
        cand = [f"{prefix}data/{key}", f"{prefix}{key}"]
        for c in cand:
            if c in names:
                raw = zf.read(c)
                code, size = fmt
                n = min(numel, len(raw) // size)
                return list(struct.unpack("<" + code * n, raw[: n * size]))
        return None

    class U(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith("torch"):
                if name.endswith("Storage"):
                    return _StorageRef(name)
                if name in ("_rebuild_tensor_v2", "_rebuild_tensor", "_rebuild_parameter"):
                    def rebuild(storage, storage_offset=0, size=(), *a, **k):
                        if isinstance(storage, list) and storage:
                            try: return storage[storage_offset]
                            except Exception: return storage[0]
                        return None
                    return rebuild
                return _Stub
            try: return super().find_class(module, name)
            except Exception: return _Stub
        def persistent_load(self, pid):
            try:
                tag, stype, key, _loc, numel = pid[0], pid[1], pid[2], pid[3], pid[4]
            except Exception:
                return None
            if tag != "storage":
                return None
            dname = stype.name if isinstance(stype, _StorageRef) else str(stype)
            return read_storage(key, dname, numel)

    try:
        obj = U(io.BytesIO(zf.read(pkl))).load()
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    finally:
        zf.close()

    if not isinstance(obj, dict):
        return {}
    out = {"epoch": obj.get("epoch"), "global_step": obj.get("global_step")}
    for k, v in (obj.get("callbacks") or {}).items():
        if "ModelCheckpoint" not in str(k) or not isinstance(v, dict):
            continue
        if not v.get("monitor"):
            continue
        out["monitor"] = v["monitor"]
        s = v.get("best_model_score")
        if not isinstance(s, (int, float)):
            for _path, score in (v.get("best_k_models") or {}).items():
                if isinstance(score, (int, float)): s = score; break
        out["best_score"] = float(s) if isinstance(s, (int, float)) else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--out", default=str(OUT / "tables" / "pie_lr_sweep.csv"))
    ap.add_argument("--skip", default="smoke", help="substring; runs matching are excluded")
    a = ap.parse_args()

    import pandas as pd
    runs = sorted(d for d in Path(a.runs).iterdir() if d.is_dir() and a.skip not in d.name)
    rows = []
    for d in runs:
        cfg = {}
        cy = d / "config.yaml"
        if cy.exists():
            for line in cy.read_text().split("\n"):
                m = re.match(r"\s*(lr|max_steps|steps)\s*:\s*([0-9.eE+-]+)", line)
                if m: cfg[m.group(1)] = float(m.group(2))
        ck = d / "best_auprc.ckpt"
        meta = ckpt_meta(ck) if ck.exists() else {}
        # final loss line from the job log for this run
        tl = vl = None
        tag = d.name.replace("cd4_perturb_", "")
        for lg in LOGS.glob(f"pietrain_pie-{tag}_*.out"):
            txt = lg.read_text(errors="replace")
            t = re.findall(r"train/loss:\s*([0-9.]+)", txt)
            v = re.findall(r"val/loss:\s*([0-9.]+)", txt)
            if t: tl = float(t[-1])
            if v: vl = float(v[-1])
        rows.append({
            "run": d.name, "lr_tag": tag,
            "lr": cfg.get("lr"),
            "steps": cfg.get("max_steps") or cfg.get("steps"),
            "epoch": meta.get("epoch"), "global_step": meta.get("global_step"),
            "monitor": meta.get("monitor"), "best_val_auprc": meta.get("best_score"),
            "final_train_loss": tl, "final_val_loss": vl,
            "has_eval": (d / "eval").is_dir(),
        })
    df = pd.DataFrame(rows).sort_values("lr", na_position="last")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.to_string(index=False))
    print(f"\nwrote {a.out}")
    miss = df[df.best_val_auprc.isna()]
    if len(miss):
        print(f"\nNO best_val_auprc for {len(miss)} run(s): {miss.run.tolist()}")
        print("  -> ckpt metadata unreadable; run `pie eval` on those checkpoints instead")


if __name__ == "__main__":
    main()
