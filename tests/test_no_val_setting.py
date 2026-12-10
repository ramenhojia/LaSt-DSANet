"""No-validation setting (configs/nv_*.yaml): train on all training videos, use the last epoch."""
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml
from conftest import CONFIGS, DEVICE, ROOT

LISTS = ROOT / "lists"
needs_lists = pytest.mark.skipif(not (LISTS / "sit_trainall.csv").exists(), reason="lists not built")


def nv_path(p):
    return p.parent / f"nv_{p.name}"


@pytest.mark.parametrize("key", [k for k in CONFIGS if k != "both"])  # "both" exists only as sp_ (original DSANet protocol)
def test_nv_configs_differ_only_in_split_and_selection(key):
    ref = yaml.safe_load(open(CONFIGS[key]))
    nv = yaml.safe_load(open(nv_path(CONFIGS[key])))
    assert nv["experiment"] == {**ref["experiment"], "name": "nv_" + ref["experiment"]["name"]}
    assert nv["data"]["train"] == {"list": "lists/sit_trainall.csv"}
    assert "val" not in nv["data"] and nv["data"]["test"] == ref["data"]["test"]
    assert nv["training"] == {**{k: v for k, v in ref["training"].items() if k != "selection_metric"}, "selection": "last"}
    for section in ref:
        if section not in ("experiment", "data", "training"):
            assert nv[section] == ref[section], section


@needs_lists
def test_trainall_is_every_original_training_video():
    tr, va, te, al = (pd.read_csv(LISTS / f"sit_{s}.csv") for s in ("train", "val", "test", "trainall"))
    assert len(al) == 960 and al.video_id.nunique() == 96
    assert (al.groupby("video_id")["crop"].nunique() == 10).all()
    assert set(al.video_id) == set(tr.video_id) | set(va.video_id)
    assert not set(al.video_id) & set(te.video_id)
    # rows shared with the validated-setting train list are identical (same feature files, labels)
    m = tr.merge(al, on=["video_id", "crop"], suffixes=("_a", "_b"))
    assert len(m) == len(tr) and (m.path_a == m.path_b).all() and (m.label_a == m.label_b).all()


def _setup(key, selection, tmp_path, n_rows=32):
    from common import build_model, dsanet_args, load_config, make_dataset
    from mvs1_train import setup_seed
    from torch.utils.data import DataLoader

    cfg = load_config(nv_path(CONFIGS[key]) if selection == "last" else CONFIGS[key])
    sub = pd.read_csv(LISTS / "sit_train.csv").sample(n=n_rows, random_state=0)
    sub.to_csv(tmp_path / "train_sub.csv", index=False)
    args = dsanet_args(cfg, 234)
    setup_seed(234)
    tr = DataLoader(make_dataset(cfg, args, str(tmp_path / "train_sub.csv"), False), batch_size=args.batch_size, shuffle=True)
    return cfg, args, tr, build_model(cfg, args, DEVICE)


@needs_lists
@pytest.mark.parametrize("key", ["none", "detection_learnable"])
def test_last_selection_keeps_final_weights_without_reload(key, tmp_path):
    from train_exp1 import train

    cfg, args, tr, model = _setup(key, "last", tmp_path)
    args.max_epoch = 2
    calls = []
    orig_load = model.load_state_dict
    model.load_state_dict = lambda sd, *a, **k: (calls.append(1), orig_load(sd, *a, **k))[1]
    snapshots = []

    best_epoch, best_val, history, diverged = train(model, tr, None, (None, None, None), args, cfg, DEVICE,
                                                    log=lambda *_: snapshots.append(
                                                        {k: v.detach().clone() for k, v in model.state_dict().items()}))
    assert diverged is None and best_epoch == 1 and len(history) == 2
    assert all(not any(k.startswith("val_") for k in h) for h in history)
    assert len(calls) == 1  # only the final (no-op) load; no per-epoch reload-best
    final = model.state_dict()
    assert all(torch.equal(final[k], snapshots[-1][k]) for k in final)  # = weights right after epoch 2
    assert not all(torch.equal(snapshots[0][k], snapshots[-1][k]) for k in final)  # epoch 2 really trained
    if key == "detection_learnable":
        assert [h["alpha_after_epoch"] for h in history][-1] == pytest.approx(model.alpha_value)


@needs_lists
def test_first_epoch_identical_to_validated_setting(tmp_path):
    """After epoch 1 the validated setting reloads its best (= epoch-1) weights, so one epoch
    must give the same weights in both settings: the only difference is selection."""
    from common import load_gt
    from torch.utils.data import DataLoader
    from common import make_dataset
    from train_exp1 import train

    states = []
    for selection in ("best_val", "last"):
        cfg, args, tr, model = _setup("none", selection, tmp_path)
        args.max_epoch = 1
        if selection == "best_val":
            va = DataLoader(make_dataset(cfg, args, cfg["data"]["val"]["list"], True), batch_size=1, shuffle=False)
            train(model, tr, va, load_gt(cfg, "val"), args, cfg, DEVICE, log=lambda *_: None)
        else:
            train(model, tr, None, (None, None, None), args, cfg, DEVICE, log=lambda *_: None)
        states.append({k: v.detach().cpu() for k, v in model.state_dict().items()})
    a, b = states
    assert all(torch.equal(a[k], b[k]) for k in a)
