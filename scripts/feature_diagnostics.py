"""Feature-scale diagnostics for CLS vs LaSt (spec 6.3).  TRAINING split only.

Reports mean L2 norms, CLS/LaSt cosine similarity, relative residual size
alpha*|f_last| / |f_cls|, the cosine between f_cls and the fused feature, and NaN/Inf
counts.  Purely descriptive: nothing here changes the experiment formula.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default=str(ROOT / "lists/sit_train.csv"))
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.1])
    ap.add_argument("--out", default=str(ROOT / "results/feature_diagnostics.json"))
    a = ap.parse_args()

    df = pd.read_csv(a.list)
    acc = {"n_frames": 0, "cls_norm": [], "last_norm": [], "cos": [], "nonfinite_cls": 0, "nonfinite_last": 0}
    fused = {al: {"ratio": [], "cos_fused_cls": [], "fused_norm": [], "nonfinite": 0} for al in a.alpha}
    for _, r in df.iterrows():
        c = np.load(r["path"]).astype(np.float64)
        l = np.load(r["last_path"]).astype(np.float64)
        acc["n_frames"] += len(c)
        acc["nonfinite_cls"] += int((~np.isfinite(c)).sum())
        acc["nonfinite_last"] += int((~np.isfinite(l)).sum())
        cn, ln = np.linalg.norm(c, axis=1), np.linalg.norm(l, axis=1)
        acc["cls_norm"].append(cn)
        acc["last_norm"].append(ln)
        acc["cos"].append((c * l).sum(1) / (cn * ln))
        for al in a.alpha:
            f = c + al * l
            fn = np.linalg.norm(f, axis=1)
            fused[al]["ratio"].append(al * ln / cn)
            fused[al]["cos_fused_cls"].append((f * c).sum(1) / (fn * cn))
            fused[al]["fused_norm"].append(fn)
            fused[al]["nonfinite"] += int((~np.isfinite(f)).sum())

    def stats(xs):
        x = np.concatenate(xs)
        return {"mean": float(x.mean()), "std": float(x.std()), "p5": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95))}

    res = {
        "list": a.list, "n_rows": len(df), "n_frames": acc["n_frames"],
        "cls_l2_norm": stats(acc["cls_norm"]), "last_l2_norm": stats(acc["last_norm"]),
        "cos_cls_last": stats(acc["cos"]),
        "nonfinite_cls": acc["nonfinite_cls"], "nonfinite_last": acc["nonfinite_last"],
        "fusion": {str(al): {"alpha_last_over_cls": stats(v["ratio"]), "cos_fused_vs_cls": stats(v["cos_fused_cls"]),
                             "fused_l2_norm": stats(v["fused_norm"]), "nonfinite_fused": v["nonfinite"]}
                   for al, v in fused.items()},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
