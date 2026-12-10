"""5-fold over ALL sit videos (96 original train + 24 original test = 120) + configs/kf50_*.yaml.

User decision 2026-10-15: Cosine, lr 1e-4, 50 epochs (2026-10-16: also 30, --epochs 30), seed 235, baseline / 1A / 1B / 1C,
2026-10-17: also Cosine 20 (--epochs 20 -> kf20_*) and MultiStep 10 (--sched multistep --epochs 10 -> kfms10_* from sp_*);
for these two, fold 0 = the existing sp_cos20_* / sp_* runs (same config), so only folds 1-4 are trained.

"全部資料 5-fold", checkpoint selected on the held-out fold's AP1 (original DSANet protocol, reload-best).

* Fold 0 = the ORIGINAL split (train lists/sit_trainall.csv, test lists/sit_test*), unchanged.
* The 96 original training videos are dealt into folds 1-4: per class, videos ordered by
  recording day (shuffled within day, RandomState(0)) and dealt round-robin -> every fold has
  12 normal + 3 per fall class (= the original test composition) and days are spread evenly.
* Fold k: test = fold-k videos (crop 5), train = the other 96 videos x 10 crops.
  All crops of a video stay in one fold.
* GT files are built exactly like make_lists.write_gt (frame GT from mvs_full_labels.txt).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_lists import ORIG_LIST, feature_paths, load_gt_lines, write_gt, write_split  # noqa: E402

K = 5
VARS = ["baseline", "exp1_classification_fixed", "exp1_detection_fixed", "exp1_both_fixed"]
HEADER = """# = configs/{src}.yaml except: max_epoch {ep} ({sched}) and fold {k} of the
# 5-fold over all 120 sit videos (scripts/make_kfold.py; fold 0 = original split).
# Checkpoint = best AP1 on the held-out fold (original DSANet protocol, reload-best). User decision 2026-10-15/16.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50, help="configs/kf<epochs>_*_f<k>.yaml")
    ap.add_argument("--sched", choices=["cosine", "multistep"], default="cosine",
                    help="multistep: template sp_* (MultiStep [3,6,10]) -> configs/kfms<epochs>_*")
    a = ap.parse_args()
    EPOCHS = a.epochs
    SRC = {v: (f"sp_cos20_{v}" if a.sched == "cosine" else f"sp_{v}") for v in VARS}
    tag = f"kf{EPOCHS}" if a.sched == "cosine" else f"kfms{EPOCHS}"
    sched = f"CosineAnnealingLR T_max = {EPOCHS}" if a.sched == "cosine" else "MultiStepLR [3,6,10] x0.1, unchanged"
    lists = ROOT / "lists"
    feat_root = ROOT / "features/openai_vitb16"
    tr = pd.read_csv(lists / "sit_trainall.csv").drop_duplicates("video_id")
    te = pd.read_csv(lists / "sit_test.csv")
    label = dict(zip(tr["video_id"], tr["label"])) | dict(zip(te["video_id"], te["label"]))
    assert len(label) == 120 and not set(tr["video_id"]) & set(te["video_id"])

    rng = np.random.RandomState(0)
    fold = {v: 0 for v in te["video_id"]}
    by_class = defaultdict(lambda: defaultdict(list))
    for v in sorted(tr["video_id"]):
        by_class[label[v]][v.split("/")[0]].append(v)
    for lab in sorted(by_class):
        order = []
        for day in sorted(by_class[lab]):
            order += list(rng.permutation(by_class[lab][day]))
        for i, v in enumerate(order):
            fold[v] = 1 + i % (K - 1)

    gt_lines = load_gt_lines(ORIG_LIST / "mvs_full_labels.txt")
    info = {"rule": __doc__.strip().splitlines()[0], "folds": {}}
    for k in range(K):
        test_ids = sorted(v for v in fold if fold[v] == k)
        train_ids = sorted(v for v in fold if fold[v] != k)
        if k == 0:
            files = {"train": "lists/sit_trainall.csv", "test": "lists/sit_test.csv",
                     "gt": "lists/gt_sit_test.npy", "gt_segment": "lists/gt_segment_sit_test.npy",
                     "gt_label": "lists/gt_label_sit_test.npy"}
            assert set(te["video_id"]) == set(test_ids)
        else:
            def row(v, c):
                cls_p, last_p = feature_paths(feat_root, v, c, 98)
                return [cls_p, label[v], last_p, v, c]
            n = f"kf5_f{k}"
            write_split([row(v, c) for v in train_ids for c in range(10)], f"{n}_train", lists)
            df = write_split([row(v, 5) for v in test_ids], f"{n}_test", lists)
            write_gt(df, f"{n}_test", lists, gt_lines)
            files = {"train": f"lists/{n}_train.csv", "test": f"lists/{n}_test.csv",
                     "gt": f"lists/gt_{n}_test.npy", "gt_segment": f"lists/gt_segment_{n}_test.npy",
                     "gt_label": f"lists/gt_label_{n}_test.npy"}
        info["folds"][k] = {"test_videos": test_ids,
                            "test_by_class": {l: sum(label[v] == l for v in test_ids) for l in sorted(set(label.values()))},
                            "n_train_videos": len(train_ids), **files}

        for var, src in SRC.items():
            name = f"{tag}_{var}"
            cfg = yaml.safe_load(open(ROOT / "configs" / f"{src}.yaml"))
            cfg["experiment"]["name"] = f"{name}_f{k}"
            cfg["dsanet"]["max_epoch"] = EPOCHS
            cfg["data"]["train"]["list"] = files["train"]
            test = {"list": files["test"], "gt": files["gt"], "gt_segment": files["gt_segment"], "gt_label": files["gt_label"]}
            cfg["data"]["test"] = dict(test)
            cfg["data"]["val"] = dict(test)
            cfg["training"]["selection_split"] = f"held-out fold {k} (original DSANet protocol)"
            with open(ROOT / "configs" / f"{name}_f{k}.yaml", "w") as f:
                f.write(HEADER.format(src=src, ep=EPOCHS, sched=sched, k=k))
                yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    (lists / "kf5_split_info.json").write_text(json.dumps(info, indent=2))
    for k, d in info["folds"].items():
        print(k, d["test_by_class"], d["n_train_videos"], d["train"])


if __name__ == "__main__":
    main()
