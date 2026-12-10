"""Summarise the 5-fold runs (configs/kf<E>_*_f<k>.yaml, scripts/make_kfold.py; --epochs E, default 50).

Per method: every metric per fold + fold mean; per fold the difference to the baseline and the
number of folds where the method's mAP beats the baseline (user criterion: mAP > baseline).
Per-class numbers (normal, f01-f04) come from per_class_exp1.main on each run's own fold GT and
are averaged over folds (video type counts are summed: 15 videos per fall class over 5 folds).

Writes results/kf<E>_runs.csv, _summary.csv, _per_class*.csv, _type_confusion.csv, _summary.md.  Missing runs are listed and skipped.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import per_class_exp1  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
K = 5
SEED = 235
METHODS = {"baseline": "原版", "exp1_classification_fixed": "1A", "exp1_detection_fixed": "1B",
           "exp1_both_fixed": "1C"}
METRICS = ["mAP_avg", "AP1", "AUC1", "AP2", "AUC2"] + [f"mAP@{t}" for t in (0.1, 0.2, 0.3, 0.4, 0.5)] + ["fall_type_acc"]


def main(ep=50):
    P = f"kf{ep}"
    rows, missing = [], []
    for m in METHODS:
        for k in range(K):
            f = ROOT / "results" / f"{P}_{m}_f{k}" / f"seed{SEED}.json"
            if not f.exists():
                missing.append(f.parent.name)
                continue
            js = json.loads(f.read_text())
            rows.append({"method": METHODS[m], "exp": f.parent.name, "fold": k, "best_epoch": js["best_epoch"],
                         "diverged": js.get("diverged"), **{x: js["test"][x] for x in METRICS}})
    runs = pd.DataFrame(rows)
    runs.to_csv(ROOT / "results" / f"{P}_runs.csv", index=False)
    base = runs[runs.method == "原版"].set_index("fold")

    summ = []
    for name, g in runs.groupby("method", sort=False):
        g = g.set_index("fold")
        both = g.index.intersection(base.index)
        d = g.loc[both, "mAP_avg"] - base.loc[both, "mAP_avg"]
        summ.append({"method": name, "n_folds": len(g), **{x: g[x].mean() for x in METRICS},
                     "dmAP_vs_base_mean": d.mean() if name != "原版" else None,
                     "folds_mAP_above_base": int((d > 0).sum()) if name != "原版" else None,
                     "n_diverged": int(g["diverged"].notna().sum())})
    summ = pd.DataFrame(summ)
    summ.to_csv(ROOT / "results" / f"{P}_summary.csv", index=False)

    per_class_exp1.main(exps=list(runs["exp"]), out_stem=P, seeds=[SEED])
    pc = pd.read_csv(ROOT / "results" / f"{P}_per_class_runs.csv")
    pc["method"] = pc["experiment"].map(dict(zip(runs["exp"], runs["method"])))
    pcm = pc.groupby(["method", "class"], sort=False).agg(
        loc_AP=("loc_AP_avg", "mean"), frame_AP=("frame_AP", "mean"), frame_AUC=("frame_AUC", "mean"),
        type_correct=("video_type_correct", "sum"), n_videos=("n_test_videos", "sum")).reset_index()
    pcm.to_csv(ROOT / "results" / f"{P}_per_class_mean.csv", index=False)

    out = [f"# 5-fold, Cosine lr 1e-4, {ep} epochs, seed 235 (checkpoint = best held-out-fold AP1)", ""]
    if missing:
        out += [f"Missing runs ({len(missing)}): " + ", ".join(missing), ""]
    out += ["## Fold mean", "", summ.round(2).to_markdown(index=False), "",
            "## mAP per fold", "", runs.pivot(index="fold", columns="method", values="mAP_avg").round(2).to_markdown(), "",
            "## Selected epoch per fold", "", runs.pivot(index="fold", columns="method", values="best_epoch").to_markdown(), "",
            "## Per class (loc AP / frame AP / frame AUC = fold mean; type = correct videos summed over folds)", "",
            pcm.round(2).to_markdown(index=False), ""]
    (ROOT / "results" / f"{P}_summary.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    main(ap.parse_args().epochs)
