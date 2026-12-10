"""Build train / val / test lists and GT files for Experiment 1.

* Test  = the ORIGINAL DSANet test list (same 24 videos, same crop __5), unchanged.
* Train + val = the ORIGINAL training videos (all 10 crops).  The original project has no
  validation split, so a video-level split is carved out of the training videos:
  - all crops of a video stay on the same side (no crop / flip leakage);
  - stratified by (recording day, class); 2 videos per fall class, 8 normal videos;
  - deterministic (RandomState(seed)); the chosen ids are written to lists/<split>_split_info.json.
  Validation uses crop __5 only, like the original test protocol.
* Train-all = every original training video x 10 crops (= train + val videos), for the
  no-validation setting (train on everything, use the last epoch).
* GT files follow the original list/make_gt_mvs_sit.py and make_gt_mAP_mvs_sit.py:
  frame-level 0/1 vector of length T per video concatenated; segments [[s, e]] with label
  from list/mvs_full_labels.txt for falls, [[0, T]] 'normal' for normal videos.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from extract_features import original_list_to_video  # noqa: E402

ORIG_LIST = Path("/home/user/research/WSVAD/DSANet/list")


def video_key(path):
    day, class_dir, stem, _ = original_list_to_video(path, "/")
    return f"{day}/{class_dir}/{stem}"


def load_gt_lines(labels_txt):
    gt = {}
    for line in open(labels_txt):
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        key = video_key(parts[0])
        segs = [[int(parts[i]), int(parts[i + 1])] for i in range(2, len(parts), 2)]
        gt[key] = (parts[1], segs)
    return gt


def feature_paths(feat_root, key, crop, topk):
    day, class_dir, stem = key.split("/")
    return (str(feat_root / "cls" / day / class_dir / f"{stem}__{crop}.npy"),
            str(feat_root / f"last{topk}" / day / class_dir / f"{stem}__{crop}.npy"))


def write_split(rows, name, out_dir):
    df = pd.DataFrame(rows, columns=["path", "label", "last_path", "video_id", "crop"])
    df.to_csv(out_dir / f"{name}.csv", index=False)
    return df


def write_gt(df, name, out_dir, gt_lines):
    gt, segs, labels = [], [], []
    for _, r in df.iterrows():
        T = int(np.load(r["path"], mmap_mode="r").shape[0])
        vec = np.zeros(T, dtype=np.float32)
        if r["label"] == "normal":
            segs.append([[0, T]])
            labels.append(["normal"])
        else:
            lab, s = gt_lines[r["video_id"]]
            assert lab == r["label"], (r["video_id"], lab, r["label"])
            assert len(s) > 0, r["video_id"]
            for a, b in s:
                vec[a:b] = 1.0
            segs.append(s)
            labels.append([lab] * len(s))
        gt.extend(vec)
    np.save(out_dir / f"gt_{name}.npy", np.array(gt, dtype=np.float32))
    np.save(out_dir / f"gt_segment_{name}.npy", np.array(segs, dtype=object), allow_pickle=True)
    np.save(out_dir / f"gt_label_{name}.npy", np.array(labels, dtype=object), allow_pickle=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="sit")
    ap.add_argument("--feat-root", default=str(ROOT / "features/openai_vitb16"))
    ap.add_argument("--topk", type=int, default=98)
    ap.add_argument("--val-per-fall-class", type=int, default=2)
    ap.add_argument("--val-normal", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "lists"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    feat_root = Path(a.feat_root)
    gt_lines = load_gt_lines(ORIG_LIST / "mvs_full_labels.txt")

    tr = pd.read_csv(ORIG_LIST / f"mvs_{a.split}_train.csv")
    te = pd.read_csv(ORIG_LIST / f"mvs_{a.split}_test.csv")
    train_videos = {}
    for p, lab in zip(tr["path"], tr["label"]):
        train_videos[video_key(p)] = lab
    test_rows = []
    for p, lab in zip(te["path"], te["label"]):
        key = video_key(p)
        crop = int(Path(p).stem.rsplit("__", 1)[1])
        cls_p, last_p = feature_paths(feat_root, key, crop, a.topk)
        test_rows.append([cls_p, lab, last_p, key, crop])
    assert not set(train_videos) & {r[3] for r in test_rows}, "original split leaks videos"

    # ---- video-level stratified validation split ------------------------------------
    rng = np.random.RandomState(a.seed)
    strata = defaultdict(list)
    for key, lab in sorted(train_videos.items()):
        strata[(lab, key.split("/")[0])].append(key)
    val = []
    for lab in sorted({l for l, _ in strata}):
        n_total = a.val_normal if lab == "normal" else a.val_per_fall_class
        days = sorted(d for l, d in strata if l == lab)
        sizes = np.array([len(strata[(lab, d)]) for d in days], dtype=float)
        # proportional allocation across days, at least 1 per day if possible
        alloc = np.maximum(1, np.floor(n_total * sizes / sizes.sum())).astype(int) if n_total >= len(days) else np.zeros(len(days), int)
        while alloc.sum() < n_total:
            alloc[int(np.argmax(sizes - alloc * sizes.sum() / n_total))] += 1
        while alloc.sum() > n_total:
            alloc[int(np.argmax(alloc))] -= 1
        for d, k in zip(days, alloc):
            pool = strata[(lab, d)]
            val += list(rng.choice(pool, size=k, replace=False))
    val = sorted(val)
    train_keys = sorted(set(train_videos) - set(val))

    def row(k, c):
        cls_p, last_p = feature_paths(feat_root, k, c, a.topk)
        return [cls_p, train_videos[k], last_p, k, c]

    train_rows = [row(k, c) for k in train_keys for c in range(10)]
    val_rows = [row(k, 5) for k in val]
    trainall_rows = [row(k, c) for k in sorted(train_videos) for c in range(10)]
    name = a.split
    dfs = {
        f"{name}_train": write_split(train_rows, f"{name}_train", out),
        f"{name}_val": write_split(val_rows, f"{name}_val", out),
        f"{name}_test": write_split(test_rows, f"{name}_test", out),
        f"{name}_trainall": write_split(trainall_rows, f"{name}_trainall", out),
    }
    for n in (f"{name}_val", f"{name}_test"):
        write_gt(dfs[n], n, out, gt_lines)

    info = {
        "split": name, "seed": a.seed, "source": str(ORIG_LIST),
        "n_videos": {k: int(v["video_id"].nunique()) for k, v in dfs.items()},
        "n_rows": {k: len(v) for k, v in dfs.items()},
        "val_videos": val,
        "val_by_label": {l: int(sum(train_videos[k] == l for k in val)) for l in sorted(set(train_videos.values()))},
        "rule": "video-level, stratified by (label, recording day), all crops of a val video removed from training; val uses crop 5",
    }
    (out / f"{name}_split_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
