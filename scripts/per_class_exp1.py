"""Per-class (normal, f01-f04) breakdown of the test results, from the saved test scores.

No re-evaluation of models: reads results/<exp>/seed<N>.scores.npz (the 5-class frame
probabilities written by evaluate_exp1.py --save-scores) and the original test GT.

* loc_AP@t: the original getLocMAP restricted to one class.  getLocMAP averages the AP of every
  class that has GT segments and skips the others, so masking the GT labels of all other
  classes gives exactly that class's term of the original mAP (checked: mean over classes ==
  mAP in seed<N>.json).
* frame_AP / frame_AUC: frame-level one-vs-rest on the class probability (frame label = the
  video's class inside its GT segment, normal elsewhere).
* video type prediction (falls only): same rule as fall_type_acc in common.evaluate.

Writes results/exp1_per_class_runs.csv, results/exp1_per_class.csv, results/exp1_type_confusion.csv
(--prefix nv_: the no-validation setting, files results/nv_exp1_*).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LABEL_MAP, ROOT, load_config, load_gt  # noqa: E402
from utils.mvs1_detectionMAP import getLocMAP  # noqa: E402

EXPS = ["baseline", "exp1_classification_fixed", "exp1_detection_fixed",
        "exp1_classification_learnable", "exp1_detection_learnable"]
CLASSES = list(LABEL_MAP)
IOUS = [0.1, 0.2, 0.3, 0.4, 0.5]


def main(prefix="", exps=None, out_stem="exp1", seeds=None):
    """exps / out_stem: reused by summarize_kfold.py (same test GT, same computation).
    seeds: only these seeds (None = every seed*.scores.npz in the run folder)."""
    base_cfg = load_config(ROOT / "configs" / "baseline.yaml")
    rows, conf = [], []
    for exp in (exps if exps is not None else [prefix + e for e in EXPS]):
        # each run's own test GT (differs only for the k-fold runs, configs/kf50_*_f<k>.yaml)
        cfg_path = ROOT / "configs" / f"{exp}.yaml"
        gt, gtseg, gtlab = load_gt(load_config(cfg_path) if cfg_path.exists() else base_cfg, "test")
        vid_cls = [lab[0] for lab in gtlab]
        for f in sorted((ROOT / "results" / exp).glob("seed*.scores.npz")):
            seed = int(f.name[4:].split(".")[0])
            if seeds is not None and seed not in seeds:
                continue
            z = np.load(f)
            probs = [z[f"probs_{i}"] for i in range(len(z["names"]))]
            assert sum(len(p) for p in probs) == len(gt)
            # frame-level class labels
            frame_lab = np.concatenate([np.where(gt[o:o + len(p)] > 0, CLASSES.index(c), 0)
                                        for c, p, o in zip(vid_cls, probs,
                                                           np.cumsum([0] + [len(p) for p in probs[:-1]]))])
            allp = np.concatenate(probs)
            per_cls_loc = {}
            for ci, c in enumerate(CLASSES):
                masked = np.array([[lab if lab == c else "__other__" for lab in labs] for labs in gtlab], dtype=object)
                loc = [getLocMAP(probs, t, gtseg, masked, False, LABEL_MAP) for t in IOUS]
                per_cls_loc[c] = loc
                y = (frame_lab == ci).astype(int)
                r = {"experiment": exp, "seed": seed, "class": c, "n_test_videos": vid_cls.count(c),
                     "loc_AP_avg": float(np.mean(loc)), "frame_AP": 100 * average_precision_score(y, allp[:, ci]),
                     "frame_AUC": 100 * roc_auc_score(y, allp[:, ci])}
                r.update({f"loc_AP@{t}": v for t, v in zip(IOUS, loc)})
                if c != "normal":
                    r["video_type_correct"] = 0
                rows.append(r)
            # sanity: per-class terms average to the reported mAP
            js = json.loads((f.parent / f"seed{seed}.json").read_text())
            mean_cls = np.mean([np.mean(v) for v in per_cls_loc.values()])
            assert abs(mean_cls - js["test"]["mAP_avg"]) < 1e-6, (exp, seed, mean_cls, js["test"]["mAP_avg"])
            # video-level fall-type prediction (same rule as common.evaluate)
            for p, c in zip(probs, vid_cls):
                if c == "normal":
                    continue
                c_s = (-np.sort(-p, axis=0)[: int(p.shape[0] / 256), :]).mean(axis=0)
                pred = CLASSES[1 + int(np.argmax(c_s[1:]))]
                conf.append({"experiment": exp, "seed": seed, "true": c, "pred": pred})
                if pred == c:
                    next(r for r in rows if r["experiment"] == exp and r["seed"] == seed
                         and r["class"] == c)["video_type_correct"] += 1
    runs = pd.DataFrame(rows)
    runs.to_csv(ROOT / "results" / f"{prefix}{out_stem}_per_class_runs.csv", index=False)
    metrics = ["loc_AP_avg"] + [f"loc_AP@{t}" for t in IOUS] + ["frame_AP", "frame_AUC", "video_type_correct"]
    agg = runs.groupby(["experiment", "class"], sort=False)[metrics].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(ROOT / "results" / f"{prefix}{out_stem}_per_class.csv", index=False)
    cm = pd.DataFrame(conf).groupby(["experiment", "true", "pred"], sort=False).size().unstack(fill_value=0)
    cm.to_csv(ROOT / "results" / f"{prefix}{out_stem}_type_confusion.csv")
    pd.set_option("display.width", 200)
    print(agg[["loc_AP_avg_mean", "frame_AP_mean", "frame_AUC_mean", "video_type_correct_mean"]].round(2))
    print(cm)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="")
    main(ap.parse_args().prefix)
