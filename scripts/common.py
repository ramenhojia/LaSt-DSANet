"""Shared helpers for Experiment 1 (config -> DSANet args, data, model, evaluation)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "dsanet"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import mvs1_option  # noqa: E402  original DSANet defaults
from mvs1_test import refine_scores_hierarchical  # noqa: E402
from utils.dataset import XDDataset  # noqa: E402
from utils.mvs1_detectionMAP import getDetectionMAP as dmAP  # noqa: E402
from utils.tools import get_batch_mask  # noqa: E402

from models.paired_dataset import PairedFeatureDataset  # noqa: E402
from models.residual_fusion import BranchFusionDSANet  # noqa: E402

# Same label map as dsanet/mvs1_train.py / mvs1_test.py (__main__).
LABEL_MAP = {
    "normal": "normal",
    "f01": "slipping and falling",
    "f02": "tripping and falling",
    "f03": "fainting and collapsing",
    "f04": "falling during a postural transition",
}


def text_label_map(cfg):
    """Class -> text fed to the CLIP text encoder.  Default = LABEL_MAP; experiment.text_descriptions
    (2026-10-16, user's f01/f02 motion descriptions) replaces the text of the listed classes only.
    Class keys/order are unchanged, so the one-hot labels, mAP and type accuracy are computed as before."""
    return {**LABEL_MAP, **(cfg["experiment"].get("text_descriptions") or {})}


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    exp = cfg["experiment"]
    assert exp["fusion_target"] in ("none", "classification", "detection", "both"), exp
    assert exp["alpha_mode"] in ("fixed", "learnable"), exp
    assert exp["use_extra_projection"] is False, "Experiment 1 never uses an extra projection"
    return cfg


def resolve(path):
    p = Path(path)
    return str(p if p.is_absolute() else ROOT / p)


def dsanet_args(cfg, seed):
    """Original mvs1_option defaults, overridden only by cfg['dsanet'] and the seed."""
    args = mvs1_option.parser.parse_args([])
    for k, v in (cfg.get("dsanet") or {}).items():
        key = k.replace("-", "_")
        if not hasattr(args, key):
            raise KeyError(f"unknown DSANet option {k}")
        setattr(args, key, v)
    args.seed = int(seed)
    return args


def uses_last(cfg):
    return cfg["experiment"]["fusion_target"] != "none"


def make_dataset(cfg, args, list_path, test_mode):
    cls = PairedFeatureDataset if uses_last(cfg) else XDDataset
    return cls(args.visual_length, resolve(list_path), test_mode, LABEL_MAP)


def build_model(cfg, args, device):
    exp = cfg["experiment"]
    return BranchFusionDSANet(
        args.classes_num, args.embed_dim, args.visual_length, args.visual_width,
        args.visual_head, args.visual_layers, args.attn_window, args.prompt_prefix,
        args.prompt_postfix, args, device,
        fusion_target=exp["fusion_target"], alpha_mode=exp["alpha_mode"],
        alpha_init=exp["alpha_init"], use_extra_projection=exp["use_extra_projection"],
    )


def load_gt(cfg, split):
    d = cfg["data"][split]
    return (np.load(resolve(d["gt"])),
            np.load(resolve(d["gt_segment"]), allow_pickle=True),
            np.load(resolve(d["gt_label"]), allow_pickle=True))


def eval_loader(cfg, args, split):
    ds = make_dataset(cfg, args, cfg["data"][split]["list"], True)
    return DataLoader(ds, batch_size=1, shuffle=False)


@torch.no_grad()
def evaluate(model, loader, prompt_text, gt, gtsegments, gtlabels, args, device, clear_text_cache=True,
             return_scores=False):
    """Same computation as dsanet/mvs1_test.test (scores, AUC/AP, mAP via the original
    getDetectionMAP), minus the per-video plots; returns every metric instead of (AUC1, AP1, 0).

    clear_text_cache: the original DSANet caches text features the first time it runs in
    eval mode and never clears the cache, so later evaluations use stale text-adapter
    outputs.  Clearing it before each evaluation fixes evaluation only (training never
    uses the cache).  Set False to reproduce the original behaviour exactly.
    """
    model.to(device)
    model.eval()
    if clear_text_cache:
        model._text_features_cache = None
    maxlen = args.visual_length
    ap1_all, ap2_all, element_logits2_stack, names = [], [], [], []
    for item in loader:
        visual = item[0].squeeze(0)
        length = int(item[2])
        len_cur = length
        if len_cur < maxlen:
            visual = visual.unsqueeze(0)
        visual = visual.to(device)

        lengths = torch.zeros(int(length / maxlen) + 1)
        for j in range(int(length / maxlen) + 1):
            if j == 0 and length < maxlen:
                lengths[j] = length
            elif j == 0 and length > maxlen:
                lengths[j] = maxlen
                length -= maxlen
            elif length > maxlen:
                lengths[j] = maxlen
                length -= maxlen
            else:
                lengths[j] = length
        lengths = lengths.to(int)
        padding_mask = get_batch_mask(lengths, maxlen).to(device)
        out = model(visual, padding_mask, prompt_text, lengths, args.DNP_use)
        logits1, logits2 = out[1], out[2]
        logits1 = logits1.reshape(logits1.shape[0] * logits1.shape[1], logits1.shape[2])
        logits2 = logits2.reshape(logits2.shape[0] * logits2.shape[1], logits2.shape[2])

        optimized_probs = refine_scores_hierarchical(logits1[0:len_cur], logits2[0:len_cur], args.temp)
        ap2_all.append(1 - optimized_probs[:, 0])
        ap1_all.append(torch.sigmoid(logits1[0:len_cur].squeeze(-1)))
        element_logits2_stack.append(optimized_probs.detach().cpu().numpy())
        names.append(item[3][0])

    ap1 = torch.cat(ap1_all).cpu().numpy()
    ap2 = torch.cat(ap2_all).cpu().numpy()
    if not (np.isfinite(ap1).all() and np.isfinite(ap2).all()):
        nan = float("nan")  # e.g. diverged training; sklearn would raise on NaN
        res = {"AUC1": nan, "AP1": nan, "AUC2": nan, "AP2": nan, "mAP_avg": nan, "fall_type_acc": nan,
               "nonfinite_scores": int((~np.isfinite(ap1)).sum() + (~np.isfinite(ap2)).sum())}
        return (res, None) if return_scores else res
    ap1, ap2 = ap1.tolist(), ap2.tolist()
    res = {
        "AUC1": roc_auc_score(gt, ap1) * 100, "AP1": average_precision_score(gt, ap1) * 100,
        "AUC2": roc_auc_score(gt, ap2) * 100, "AP2": average_precision_score(gt, ap2) * 100,
    }
    dmap, iou = dmAP(element_logits2_stack, gtsegments, gtlabels, excludeNormal=False, label_map=LABEL_MAP)
    for th, v in zip(iou, dmap):
        res[f"mAP@{th:.1f}"] = float(v)
    res["mAP_avg"] = float(np.mean(dmap))
    res["nonfinite_scores"] = int(sum((~np.isfinite(p)).sum() for p in element_logits2_stack))

    # Extra diagnostic (not used for selection): video-level fall-type accuracy, using the
    # same per-class video score c_s as getLocMAP (mean of the top T/256 frame probs).
    classes = list(LABEL_MAP)
    correct, total = 0, 0
    for p, labels in zip(element_logits2_stack, gtlabels):
        if labels[0] == "normal":
            continue
        top = -np.sort(-p, axis=0)[: int(p.shape[0] / 256), :]
        c_s = top.mean(axis=0)
        pred = classes[1 + int(np.argmax(c_s[1:]))]
        correct += int(pred == labels[0])
        total += 1
    res["fall_type_acc"] = 100.0 * correct / max(total, 1)
    res = {k: float(v) if isinstance(v, (np.floating, float)) else v for k, v in res.items()}
    if return_scores:
        return res, {"names": names, "probs": element_logits2_stack}
    return res


def dump_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def clone_state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}
