"""Train one Experiment-1 variant (baseline / classification-only / detection-only).

The loop is dsanet/mvs1_train.py:train() line for line (same optimizers, schedulers,
losses, loss weights, data order, per-epoch "reload best checkpoint" behaviour). Only
two things differ:
  * checkpoint selection uses the VALIDATION split (AP1, the original criterion)
    instead of the test split; the test split is never loaded here;
  * the text-feature cache is cleared before each evaluation (see common.evaluate).
Original DSANet protocol (configs/sp_*.yaml): the "val" split points at the TEST files, so selection is
on test AP1 exactly like dsanet/mvs1_train.py (the log then says "test").
Training accuracy (train_det_acc / train_cls_acc / train_type_acc) is counted from the forward
pass already used for the loss; it only reads tensors, so training is unchanged.
Selection mode `training.selection: last` (no-validation setting): no validation split at
all, nothing is evaluated during training, the per-epoch "reload best checkpoint" step is
skipped (there is nothing to compare), and the model after the final epoch is saved.
Divergence guard: the original DSANet occasionally produces NaN/Inf (the original script
then dies with a CUDA assert inside BCE).  Here, as soon as a forward output or the loss
is non-finite, training stops BEFORE that step is applied, the run is flagged
`diverged`, and the best validated checkpoint so far is kept (selection=last: the weights
at the end of the last completed epoch).  For runs that never
produce non-finite values the guard is a no-op (it only reads values).
"""
import argparse
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ROOT, text_label_map, build_model, clone_state, dsanet_args, dump_json, eval_loader,  # noqa: E402
                    evaluate, load_config, load_gt, make_dataset)

from mvs1_train import (CLAS2, CLASM, CLASM_BKG, CLASM_EVENT, WarmCosineScheduler,  # noqa: E402
                        consistency_loss_fn, setup_seed)
from utils.StableAdamW import StableAdamW  # noqa: E402
from utils.tools import get_batch_label, get_prompt_text  # noqa: E402

from models.residual_fusion import trainable_state_dict  # noqa: E402


@torch.no_grad()
def train_accuracy_counts(logits1, logits2, labels_vec, lengths):
    """Training accuracy from the forward pass already computed for the loss (no extra pass, no RNG).

    Video scores are aggregated exactly like the MIL losses: detection = mean sigmoid(logits1) over
    the valid frames (CLAS2), class = mean logits2 over the valid frames (CLASM).
      det : fall (score > 0.5) vs normal          cls : argmax over the 5 classes
      type: fall videos only, argmax over the 4 fall classes (as fall_type_acc on test)
    """
    c = {"det_ok": 0, "cls_ok": 0, "n": 0, "type_ok": 0, "n_fall": 0}
    y = labels_vec.argmax(1)
    for i in range(logits1.shape[0]):
        n = int(lengths[i])
        det = torch.sigmoid(logits1[i, :n]).mean() > 0.5
        cls = logits2[i, :n].mean(0)
        c["det_ok"] += int(bool(det) == bool(y[i] != 0))
        c["cls_ok"] += int(int(cls.argmax()) == int(y[i]))
        c["n"] += 1
        if y[i] != 0:
            c["type_ok"] += int(1 + int(cls[1:].argmax()) == int(y[i]))
            c["n_fall"] += 1
    return c


def train(model, train_loader, val_loader, val_gt, args, cfg, device, log=print):
    model.to(device)
    gt, gtsegments, gtlabels = val_gt
    clear_cache = cfg["training"].get("eval_clear_text_cache", True)
    select_metric = cfg["training"].get("selection_metric", "AP1")
    selection = cfg["training"].get("selection", "best_val")
    split_name = "test" if cfg["data"].get("val") == cfg["data"].get("test") else "val"
    assert selection in ("best_val", "last"), selection

    refiner_params = []
    main_model_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "video_anomaly_refiner" in name:
            refiner_params.append(param)
        else:
            main_model_params.append(param)
    optimizer_refiner = StableAdamW([{"params": refiner_params}], lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4, amsgrad=True, eps=1e-10)
    total_iters_refiner = args.max_epoch * len(train_loader)
    scheduler_refiner = WarmCosineScheduler(
        optimizer_refiner, base_value=args.lr, final_value=args.lr * 0.1, total_iters=total_iters_refiner, warmup_iters=100
    )
    optimizer_main = torch.optim.AdamW([{"params": main_model_params}], lr=args.lr)
    # lr_schedule: "multistep" = original dsanet/mvs1_train.py (default); "cosine" = the paper's code
    # (DSANet_github xd_train.py / ucf_train.py: CosineAnnealingLR, T_max = max_epoch).
    if cfg["training"].get("lr_schedule", "multistep") == "cosine":
        scheduler_main = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_main, T_max=args.max_epoch)
    else:
        scheduler_main = torch.optim.lr_scheduler.MultiStepLR(optimizer_main, args.scheduler_milestones, args.scheduler_rate)

    text_map = text_label_map(cfg)
    prompt_text = get_prompt_text(text_map)
    ap_best = 0
    best_state, best_epoch = None, -1
    history = []
    diverged = None

    for e in range(args.max_epoch):
        DNP_use = args.DNP_use
        model.train()
        sums = {k: 0.0 for k in ("loss1", "loss2", "loss3", "loss4", "loss5", "consistency", "g_loss", "total")}
        n_nonfinite = 0
        acc = {"det_ok": 0, "cls_ok": 0, "n": 0, "type_ok": 0, "n_fall": 0}
        t0 = time.time()
        for i, item in enumerate(train_loader):
            visual_feat, text_labels, feat_lengths = item
            visual_feat = visual_feat.to(device)
            feat_lengths = feat_lengths.to(device)
            text_labels = get_batch_label(text_labels, prompt_text, text_map).to(device)

            if DNP_use == True:
                text_features, logits1, logits2, logits3, logits4, DNP = model(visual_feat, None, prompt_text, feat_lengths, DNP_use)
            else:
                text_features, logits1, logits2, logits3, logits4 = model(visual_feat, None, prompt_text, feat_lengths, DNP_use)

            if not (torch.isfinite(logits1).all() and torch.isfinite(logits2).all()):
                diverged = {"epoch": e + 1, "step": i, "where": "forward (logits1/logits2)"}
                break

            loss1 = CLAS2(logits1, text_labels, feat_lengths, device)
            loss2 = CLASM(logits2, text_labels, feat_lengths, device)
            if DNP_use == True:
                consistency_loss = consistency_loss_fn(
                    logits1=logits1,
                    original_features=DNP["original_features"],
                    reconstructed_features=DNP["reconstructed_features"],
                    lengths=feat_lengths,
                )
                g_loss = DNP["g_loss"]
            loss4 = CLASM_EVENT(logits3, text_labels, feat_lengths, device)
            loss5 = CLASM_BKG(logits4, text_labels, feat_lengths, device)

            loss3 = torch.zeros(1).to(device)
            text_feature_normal = text_features[0] / text_features[0].norm(dim=-1, keepdim=True)
            for j in range(1, text_features.shape[0]):
                text_feature_abr = text_features[j] / text_features[j].norm(dim=-1, keepdim=True)
                loss3 += torch.abs(text_feature_normal @ text_feature_abr)
            loss3 = loss3 / (text_features.shape[0] - 1)
            if DNP_use == True:
                loss = loss1 + loss2 * args.loss2_weight + loss3 + loss4 + loss5 + consistency_loss + g_loss
            else:
                loss = loss1 + loss2 + loss3 + loss4 + loss5

            if not torch.isfinite(loss).all():
                parts = {"loss1": loss1, "loss2": loss2, "loss3": loss3, "loss4": loss4, "loss5": loss5}
                if DNP_use:
                    parts.update(consistency=consistency_loss, g_loss=g_loss)
                diverged = {"epoch": e + 1, "step": i, "where": "loss",
                            "nonfinite_terms": [k for k, v in parts.items() if not torch.isfinite(v).all()]}
                break

            optimizer_main.zero_grad()
            optimizer_refiner.zero_grad()
            loss.backward()
            optimizer_main.step()
            optimizer_refiner.step()
            scheduler_refiner.step()

            for k, v in train_accuracy_counts(logits1, logits2, text_labels, feat_lengths).items():
                acc[k] += v
            if not math.isfinite(loss.item()):
                n_nonfinite += 1
            for k, v in (("loss1", loss1), ("loss2", loss2), ("loss3", loss3), ("loss4", loss4), ("loss5", loss5), ("total", loss)):
                sums[k] += v.item()
            if DNP_use:
                sums["consistency"] += consistency_loss.item()
                sums["g_loss"] += g_loss.item()

        if diverged is not None:
            history.append({"epoch": e + 1, "diverged": diverged})
            kept = "last completed epoch" if selection == "last" else "best validated checkpoint"
            log(f"DIVERGED: {diverged} -> stop, keep {kept} (epoch {best_epoch + 1})")
            break

        scheduler_main.step()
        if selection == "last":
            best_state, best_epoch = clone_state(model), e
            rec = {"epoch": e + 1, "time_s": time.time() - t0, "nonfinite_loss_steps": n_nonfinite,
                   "alpha_after_epoch": model.alpha_value,
                   **{f"train_{k}": v / len(train_loader) for k, v in sums.items()},
                   "train_det_acc": 100 * acc["det_ok"] / max(acc["n"], 1), "train_cls_acc": 100 * acc["cls_ok"] / max(acc["n"], 1),
                   "train_type_acc": 100 * acc["type_ok"] / max(acc["n_fall"], 1)}
            history.append(rec)
            log(f"epoch {e+1:2d} | loss {rec['train_total']:.4f} | train acc det {rec['train_det_acc']:.1f} "
                f"cls {rec['train_cls_acc']:.1f} type {rec['train_type_acc']:.1f} | alpha {model.alpha_value}")
            continue
        val = evaluate(model, val_loader, prompt_text, gt, gtsegments, gtlabels, args, device, clear_text_cache=clear_cache)
        AP = val[select_metric]
        alpha_trained = model.alpha_value
        improved = AP > ap_best  # NaN never improves
        if improved:
            ap_best = AP
            best_state, best_epoch = clone_state(model), e
        # original: the best checkpoint is reloaded after every epoch
        if best_state is not None:
            model.load_state_dict(best_state)

        rec = {"epoch": e + 1, "time_s": time.time() - t0, "nonfinite_loss_steps": n_nonfinite,
               "alpha_after_epoch": alpha_trained, "alpha_after_reload": model.alpha_value,
               **{f"train_{k}": v / len(train_loader) for k, v in sums.items()},
                   "train_det_acc": 100 * acc["det_ok"] / max(acc["n"], 1), "train_cls_acc": 100 * acc["cls_ok"] / max(acc["n"], 1),
                   "train_type_acc": 100 * acc["type_ok"] / max(acc["n_fall"], 1),
               **{f"val_{k}": v for k, v in val.items()}, "selected": improved}
        history.append(rec)
        log(f"epoch {e+1:2d} | loss {rec['train_total']:.4f} | train acc det {rec['train_det_acc']:.1f} "
            f"cls {rec['train_cls_acc']:.1f} type {rec['train_type_acc']:.1f} | {split_name} AUC1 {val['AUC1']:.2f} AP1 {val['AP1']:.2f} "
            f"mAP {val['mAP_avg']:.2f} type {val['fall_type_acc']:.1f} | alpha {alpha_trained} | {'*' if improved else ''}")

    if best_state is None:
        raise RuntimeError("no epoch completed" if selection == "last" else "no epoch produced a finite validation score")
    model.load_state_dict(best_state)
    return best_epoch, (float("nan") if selection == "last" else ap_best), history, diverged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default=None, help="checkpoint dir (default checkpoints/<name>/seed<seed>)")
    ap.add_argument("--max-epoch", type=int, default=None, help="debug override")
    a = ap.parse_args()

    cfg = load_config(a.config)
    name = cfg["experiment"]["name"]
    args = dsanet_args(cfg, a.seed)
    if a.max_epoch is not None:
        args.max_epoch = a.max_epoch
    out = Path(a.out) if a.out else ROOT / "checkpoints" / name / f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Same order as mvs1_train.py __main__: seed -> datasets/loaders -> model -> train.
    setup_seed(args.seed)
    train_dataset = make_dataset(cfg, args, cfg["data"]["train"]["list"], False)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    has_val = "val" in cfg["data"]
    val_loader = eval_loader(cfg, args, "val") if has_val else None
    model = build_model(cfg, args, device)

    logf = open(out / "train.log", "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    log(f"{name} seed={args.seed} fusion={cfg['experiment']['fusion_target']} alpha_mode={cfg['experiment']['alpha_mode']} "
        f"alpha0={model.alpha_value} train={len(train_dataset)} val={len(val_loader.dataset) if has_val else 0} "
        f"selection={cfg['training'].get('selection', 'best_val')}")
    best_epoch, best_val, history, diverged = train(model, train_loader, val_loader,
                                                    load_gt(cfg, "val") if has_val else (None, None, None),
                                                    args, cfg, device, log)

    torch.save({
        "model_state_dict": trainable_state_dict(model),
        "experiment": cfg["experiment"], "config": cfg, "dsanet_args": vars(args),
        "best_epoch": best_epoch + 1, "best_val": best_val, "alpha": model.alpha_value,
        "history": history, "diverged": diverged,
    }, out / "model.pth")
    dump_json({"experiment": cfg["experiment"], "seed": args.seed, "best_epoch": best_epoch + 1,
               "best_val_" + cfg["training"].get("selection_metric", "AP1"): best_val,
               "alpha_final": model.alpha_value, "diverged": diverged, "history": history}, out / "train_history.json")
    log(f"saved {out/'model.pth'} (epoch {best_epoch+1}, val {best_val:.2f})")


if __name__ == "__main__":
    main()
