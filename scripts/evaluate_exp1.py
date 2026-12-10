"""Evaluate a trained Experiment-1 checkpoint on the test split (and val, for the record).

Uses the original DSANet evaluation (dsanet/mvs1_test.py score computation,
utils/mvs1_detectionMAP.getDetectionMAP, IoU 0.1-0.5, no post-processing) for every
variant.  Writes results/<name>/seed<seed>.json in a single schema shared by all variants.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ROOT, text_label_map, build_model, dsanet_args, dump_json, eval_loader, evaluate,  # noqa: E402
                    load_config, load_gt)
from utils.tools import get_prompt_text  # noqa: E402

from models.residual_fusion import load_trainable_state_dict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-scores", action="store_true")
    a = ap.parse_args()

    cfg = load_config(a.config)
    name = cfg["experiment"]["name"]
    ckpt_path = Path(a.ckpt) if a.ckpt else ROOT / "checkpoints" / name / f"seed{a.seed}" / "model.pth"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["experiment"] == cfg["experiment"], "checkpoint was trained with a different experiment config"
    args = dsanet_args(cfg, a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg, args, device)
    load_trainable_state_dict(model, ckpt["model_state_dict"])
    prompt_text = get_prompt_text(text_label_map(cfg))

    result = {
        "experiment": name,
        "fusion_target": cfg["experiment"]["fusion_target"],
        "alpha_mode": cfg["experiment"]["alpha_mode"] if cfg["experiment"]["fusion_target"] != "none" else None,
        "alpha_init": cfg["experiment"]["alpha_init"] if cfg["experiment"]["fusion_target"] != "none" else None,
        "alpha_final": model.alpha_value,
        "extra_projection": False,
        "seed": a.seed,
        "best_epoch": ckpt["best_epoch"],
        "diverged": ckpt.get("diverged"),
        "checkpoint": str(ckpt_path),
    }
    scores = {}
    for split in [s for s in ("val", "test") if s in cfg["data"]]:
        res, sc = evaluate(model, eval_loader(cfg, args, split), prompt_text, *load_gt(cfg, split), args, device,
                           clear_text_cache=True, return_scores=True)
        result[split] = res
        scores[split] = sc
    result["alpha_history"] = [h.get("alpha_after_epoch") for h in ckpt["history"] if "diverged" not in h]
    out = Path(a.out) if a.out else ROOT / "results" / name / f"seed{a.seed}.json"
    dump_json(result, out)
    if a.save_scores and scores["test"] is not None:
        np.savez_compressed(out.with_suffix(".scores.npz"), names=np.array(scores["test"]["names"]),
                            **{f"probs_{i}": p for i, p in enumerate(scores["test"]["probs"])})
    t = result["test"]
    print(f"{name} seed {a.seed}: test AUC1 {t['AUC1']:.2f} AP1 {t['AP1']:.2f} AUC2 {t['AUC2']:.2f} "
          f"AP2 {t['AP2']:.2f} mAP {t['mAP_avg']:.2f} type-acc {t['fall_type_acc']:.1f} alpha {model.alpha_value}")


if __name__ == "__main__":
    main()
