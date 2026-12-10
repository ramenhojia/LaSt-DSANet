"""Reference only: the ORIGINAL DSANet protocol, evaluated like Exp 1.

dsanet/mvs1_train.py (unmodified) trains on all 96 training videos and, after every epoch,
evaluates on TEST, keeps the epoch with the best test AP1 and reloads it before the next epoch.
That uses the test set for model selection, so these numbers are a reference for comparing
with the original single run (seed 235), never a result of Experiment 1.

Per seed: checkpoints/orig_protocol/seed<N>/model.pth (state dict written by mvs1_train.py at
the end).  If the original run crashed (NaN -> CUDA assert in BCE), its last saved best-test-AP1
checkpoint (checkpoint.pth) is evaluated instead and the run is marked crashed.
Writes results/orig_protocol/seed<N>.json + .scores.npz (same schema as evaluate_exp1.py),
then results/orig_protocol_{per_class_runs,per_class,type_confusion}.csv and
results/orig_protocol_summary.md (means only).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LABEL_MAP, ROOT, build_model, dsanet_args, dump_json, eval_loader, evaluate, load_config, load_gt  # noqa: E402
from utils.tools import get_prompt_text  # noqa: E402

NAME = "orig_protocol"
SEEDS = range(234, 244)
METRICS = ["mAP_avg", "AP1", "AUC1", "AP2", "AUC2", "fall_type_acc"]


def evaluate_seed(cfg, seed):
    d = ROOT / "checkpoints" / NAME / f"seed{seed}"
    crashed = not (d / "model.pth").exists()
    if crashed:
        ck = torch.load(d / "checkpoint.pth", map_location="cpu", weights_only=False)
        state, best_epoch = ck["model_state_dict"], ck["epoch"] + 1
    else:
        state = torch.load(d / "model.pth", map_location="cpu", weights_only=False)
        if (d / "checkpoint.pth").exists():
            best_epoch = torch.load(d / "checkpoint.pth", map_location="cpu", weights_only=False)["epoch"] + 1
        else:  # checkpoint.pth (model + optimizer copy) deleted after the first evaluation to save disk
            best_epoch = json.loads((d / "best_epoch.json").read_text())["best_epoch"]
    args = dsanet_args(cfg, seed)
    model = build_model(cfg, args, "cuda")
    res = model.load_state_dict(state, strict=True)
    gt, gtseg, gtlab = load_gt(cfg, "test")
    t, sc = evaluate(model, eval_loader(cfg, args, "test"), get_prompt_text(LABEL_MAP), gt, gtseg, gtlab, args, "cuda",
                     clear_text_cache=True, return_scores=True)
    out = ROOT / "results" / NAME / f"seed{seed}.json"
    dump_json({"experiment": NAME, "seed": seed, "best_epoch": best_epoch, "crashed": crashed,
               "selection": "best TEST AP1 + reload best each epoch (original mvs1_train.py)", "test": t}, out)
    np.savez_compressed(out.with_suffix(".scores.npz"), names=np.array(sc["names"]),
                        **{f"probs_{i}": p for i, p in enumerate(sc["probs"])})
    print(f"seed {seed}: best epoch {best_epoch} crashed {crashed} | mAP {t['mAP_avg']:.2f} AP1 {t['AP1']:.2f} "
          f"type-acc {t['fall_type_acc']:.1f}", flush=True)
    return {"seed": seed, "best_epoch": best_epoch, "crashed": crashed, **{m: t[m] for m in METRICS}}


def print_per_class(seeds):
    """Per-class loc AP / frame AP of single seeds (same computation as per_class_exp1)."""
    from sklearn.metrics import average_precision_score
    from utils.mvs1_detectionMAP import getLocMAP
    cfg = load_config(ROOT / "configs" / "nv_baseline.yaml")
    gt, gtseg, gtlab = load_gt(cfg, "test")
    classes, vid = list(LABEL_MAP), [lab[0] for lab in gtlab]
    for seed in seeds:
        z = np.load(ROOT / "results" / NAME / f"seed{seed}.scores.npz")
        probs = [z[f"probs_{i}"] for i in range(len(z["names"]))]
        offs = np.cumsum([0] + [len(p) for p in probs[:-1]])
        fl = np.concatenate([np.where(gt[o:o + len(p)] > 0, classes.index(c), 0) for c, p, o in zip(vid, probs, offs)])
        allp = np.concatenate(probs)
        for ci, c in enumerate(classes):
            m = np.array([[lab if lab == c else "__other__" for lab in labs] for labs in gtlab], dtype=object)
            loc = np.mean([getLocMAP(probs, t, gtseg, m, False, LABEL_MAP) for t in (0.1, 0.2, 0.3, 0.4, 0.5)])
            fap = 100 * average_precision_score((fl == ci).astype(int), allp[:, ci])
            print(f"seed {seed} {c}: loc AP {loc:.2f}  frame AP {fap:.2f}")
        preds = []
        for p, labs in zip(probs, gtlab):
            if labs[0] != "normal":
                top = -np.sort(-p, axis=0)[: int(p.shape[0] / 256), :]
                preds.append(f"{labs[0]}->{classes[1 + int(np.argmax(top.mean(0)[1:]))]}")
        print(f"seed {seed} fall type predictions: " + " ".join(preds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS),
                    help="subset: evaluate + print per-class for these seeds only, no summary files")
    a = ap.parse_args()
    cfg = load_config(ROOT / "configs" / "nv_baseline.yaml")  # same train/test lists and DSANet options
    runs = pd.DataFrame([evaluate_seed(cfg, s) for s in a.seeds])
    if sorted(a.seeds) != list(SEEDS):
        print_per_class(a.seeds)
        return
    runs.to_csv(ROOT / "results" / f"{NAME}_runs.csv", index=False)
    import per_class_exp1
    per_class_exp1.main(exps=[NAME], out_stem=NAME)
    pc = pd.read_csv(ROOT / "results" / f"{NAME}_per_class.csv").set_index("class")
    lines = ["# Original DSANet protocol (reference only: model selected on TEST AP1)", "",
             f"10 seeds 234-243, sit split (same 960 train rows / 24 test videos as the original DSANet). "
             f"Crashed runs: {int(runs.crashed.sum())} (evaluated at their best-test-AP1 checkpoint).", "",
             "| metric | mean |", "|---|---|"] + [f"| {m} | {runs[m].mean():.2f} |" for m in METRICS] + [
             "", "Per class (loc AP avg over IoU 0.1-0.5, mean of 10 seeds):", "",
             "| class | loc AP | frame AP |", "|---|---|---|"] + [
             f"| {c} | {pc.loc[c, 'loc_AP_avg_mean']:.2f} | {pc.loc[c, 'frame_AP_mean']:.2f} |" for c in LABEL_MAP] + [
             "", "Per seed:", "", runs.round(2).to_markdown(index=False)]
    (ROOT / "results" / f"{NAME}_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:16]))


if __name__ == "__main__":
    main()
