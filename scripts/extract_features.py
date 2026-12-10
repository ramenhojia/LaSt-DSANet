"""Offline extraction of per-frame CLS and LaSt (K=98) features, 10 crops per video.

Preprocessing is the original MVS/VadCLIP pipeline used for the DSANet features
(third_party/vadclip/preprocess.py, imported unmodified):
  cv2 decode -> YUV2BGR (videos store YUV in 3 channels; preprocess.sh used
  --icolor_space yuv --ocolor_space bgr) -> bicubic resize to 256x340 -> BGR->RGB ->
  crop mode 0..9 (5 crops + flips) -> /255, CLIP mean/std -> CLIP ViT-B/16.
chunk_size=1 in the original, i.e. one feature per decoded frame: row t of every .npy
is frame t of the video.  CLS and LaSt rows come from the same forward pass of the same
preprocessed image, so they are aligned by construction.

Output (same .npy format as the original DSANet features: float32 [T, 512]):
  <out>/cls/<day>/<class_dir>/<stem>__<crop>.npy
  <out>/last98/<day>/<class_dir>/<stem>__<crop>.npy
  <out>/manifest.csv, <out>/meta.json
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PREPROCESS_VERSION = "vadclip_preprocess_v1:yuv2bgr,bicubic256x340,bgr2rgb,crop10,clipnorm,chunk1"


def load_vadclip_preprocess():
    spec = importlib.util.spec_from_file_location("vadclip_preprocess", ROOT / "third_party/vadclip/preprocess.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # also puts third_party/vadclip/src on sys.path (bundled clip)
    return module


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def original_list_to_video(path, video_root):
    """/.../mvs0714bgrclipfeatures/f02/f02-0-000001__0.npy -> (0714, f02, f02-0-000001, mkv path)"""
    p = Path(path)
    day = p.parent.parent.name.replace("mvs", "").replace("bgrclipfeatures", "")
    class_dir = p.parent.name
    stem = p.name.rsplit("__", 1)[0]
    return day, class_dir, stem, Path(video_root) / f"output{day}" / class_dir / f"{stem}.mkv"


def read_frames(video_path, color):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot read video: {video_path}")
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            break
        if color == "bgr":
            frame = cv2.cvtColor(frame, cv2.COLOR_YUV2BGR)
        elif color == "edge":  # original --first_channel variant (luma replicated)
            frame = frame[:, :, 0].copy()
            frame = cv2.merge([frame, frame, frame])
        frames.append(frame)
    cap.release()
    return np.stack(frames, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lists", nargs="+", default=[
        "/home/user/research/WSVAD/DSANet/list/mvs_sit_train.csv",
        "/home/user/research/WSVAD/DSANet/list/mvs_sit_test.csv"])
    ap.add_argument("--video-root", default="/home/user/data/mvs_full/videos")
    ap.add_argument("--out", default=str(ROOT / "features/openai_vitb16"))
    ap.add_argument("--topk", type=int, default=98)
    ap.add_argument("--batch", type=int, default=64, help="frames per CLIP batch (x10 crops)")
    ap.add_argument("--color", choices=["bgr", "edge"], default="bgr")
    ap.add_argument("--no-cls", action="store_true",
                    help="do not write cls/ (identical to features/openai_vitb16/cls); manifest points there")
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N videos")
    args = ap.parse_args()

    pre = load_vadclip_preprocess()
    from clip import clip  # bundled VadCLIP clip, as in the original extraction
    from models.last_feature_extractor import LaStCLIPFeatureExtractor

    device = torch.device("cuda")
    ckpt = Path.home() / ".cache/clip/ViT-B-16.pt"
    clip_model, _ = clip.load(pre.CLIP_MODEL_NAME, device=device)
    clip_model.eval()
    extractor = LaStCLIPFeatureExtractor(clip_model, topk=args.topk).to(device).eval()

    out = Path(args.out)
    last_name = f"last{args.topk}"
    cls_root = ROOT / "features/openai_vitb16" if args.no_cls else out
    kinds = (last_name,) if args.no_cls else ("cls", last_name)
    videos = {}
    for lst in args.lists:
        for p in pd.read_csv(lst)["path"]:
            day, class_dir, stem, vpath = original_list_to_video(p, args.video_root)
            videos[(day, class_dir, stem)] = vpath
    keys = sorted(videos)
    if args.limit:
        keys = keys[: args.limit]

    meta = {
        "clip_model": pre.CLIP_MODEL_NAME,
        "clip_checkpoint": str(ckpt),
        "clip_checkpoint_sha256": sha256(ckpt),
        "clip_dtype": str(next(clip_model.parameters()).dtype),
        "preprocessing_version": PREPROCESS_VERSION,
        "color": args.color,
        "crops": list(pre.CROP_MODES),
        "last_topk": args.topk,
        "last_formula": "official LAST-ViT LASTAggregator(score_formula='repo') on ln_post(patch tokens), then @ visual.proj",
        "feature_dim": 512,
        "feature_dtype": "float32",
        "frame_index": "row t == decoded frame t (chunk_size=1, no temporal subsampling)",
        "source_lists": args.lists,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    rows = []
    manifest_path = out / "manifest.csv"
    t0 = time.time()
    for n, key in enumerate(keys):
        day, class_dir, stem = key
        vpath = videos[key]
        paths = {
            (kind, c): out / kind / day / class_dir / f"{stem}__{c}.npy"
            for kind in kinds for c in pre.CROP_MODES
        }
        cls_paths = {c: cls_root / "cls" / day / class_dir / f"{stem}__{c}.npy" for c in pre.CROP_MODES}
        if not all(p.exists() for p in paths.values()):
            frames = read_frames(vpath, args.color)
            feats = {k: [] for k in paths}
            n_clamped = 0
            for s in range(0, len(frames), args.batch):
                batch = pre._prepare_chunk_tensor(frames[s : s + args.batch], device)
                for c in pre.CROP_MODES:
                    x = pre._normalize_batch(pre._apply_crop(batch, c), device)
                    o = extractor(x)
                    if ("cls", c) in feats:
                        feats[("cls", c)].append(o["cls"].float().cpu().numpy())
                    feats[(last_name, c)].append(o["last"].float().cpu().numpy())
                    n_clamped += o["n_clamped"]
            for k, p in paths.items():
                arr = np.concatenate(feats[k], 0).astype(np.float32)
                assert arr.shape == (len(frames), 512) and np.isfinite(arr).all(), (k, arr.shape)
                p.parent.mkdir(parents=True, exist_ok=True)
                np.save(p, arr)
            n_frames = len(frames)
        else:
            n_frames = int(np.load(paths[(last_name, 0)], mmap_mode="r").shape[0])
            n_clamped = -1  # unknown (resumed)
        for c in pre.CROP_MODES:
            rows.append({
                "video_id": f"{day}/{class_dir}/{stem}", "day": day, "class_dir": class_dir, "stem": stem,
                "crop": c, "n_frames": n_frames, "frame_index_first": 0, "frame_index_last": n_frames - 1,
                "cls_path": str(cls_paths[c]), "last_path": str(paths[(last_name, c)]),
                "shape": f"{n_frames}x512", "dtype": "float32", "last_topk": args.topk,
                "clip_model": meta["clip_model"], "clip_sha256": meta["clip_checkpoint_sha256"],
                "preprocessing_version": PREPROCESS_VERSION, "video_path": str(vpath),
                "n_eps_clamped": n_clamped,
            })
        pd.DataFrame(rows).to_csv(manifest_path, index=False)
        el = time.time() - t0
        print(f"[{n+1}/{len(keys)}] {day}/{class_dir}/{stem} T={n_frames} clamped={n_clamped} "
              f"elapsed={el/60:.1f}m eta={el/(n+1)*(len(keys)-n-1)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
