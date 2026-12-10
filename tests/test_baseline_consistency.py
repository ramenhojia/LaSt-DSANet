"""Baseline == original DSANet; data adapters; configs; split hygiene."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from conftest import CONFIGS, DEVICE, ROOT, build

LISTS = ROOT / "lists"
needs_lists = pytest.mark.skipif(not (LISTS / "sit_test.csv").exists(), reason="lists not built")


def test_none_forward_is_original_dsanet(toy_batch, prompt_text):
    """fusion_target=none must be the original DSANet: same init (same seed) and the
    original forward."""
    from model import DSANet
    from mvs1_train import setup_seed

    cls, _, lengths, _ = toy_batch
    ours, _, args = build("none", seed=234)
    setup_seed(234)
    orig = DSANet(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head,
                  args.visual_layers, args.attn_window, args.prompt_prefix, args.prompt_postfix, args, DEVICE).to(DEVICE)
    so, sr = ours.state_dict(), orig.state_dict()
    assert set(so) == set(sr) and all(torch.equal(so[k], sr[k]) for k in sr)
    for mode in ("train", "eval"):
        getattr(ours, mode)(), getattr(orig, mode)()
        with torch.no_grad():
            a = ours(cls, None, prompt_text, lengths, True)
            b = orig(cls, None, prompt_text, lengths, True)
        assert all(torch.equal(x, y) for x, y in zip(a[:5], b[:5]))


def test_configs_differ_only_in_fusion():
    import mvs1_option

    cfgs = {k: yaml.safe_load(open(p)) for k, p in CONFIGS.items() if k != "both"}  # "both" = sp_ config, below
    ref = cfgs["none"]
    for k, c in cfgs.items():
        for section in c:
            if section == "experiment":
                assert set(c[section]) == set(ref[section])
                assert c[section]["alpha_init"] == 0.1 and c[section]["use_extra_projection"] is False
            else:
                assert c[section] == ref[section], (k, section)
    defaults = vars(mvs1_option.parser.parse_args([]))
    for key, v in ref["dsanet"].items():
        assert defaults[key] == v, (key, defaults[key], v)


@needs_lists
@pytest.mark.parametrize("list_name,test_mode", [("sit_train", False), ("sit_test", True)])
def test_paired_dataset_cls_part_equals_original_dataset(list_name, test_mode):
    from common import LABEL_MAP
    from models.paired_dataset import PairedFeatureDataset
    from utils.dataset import XDDataset

    orig = XDDataset(256, str(LISTS / f"{list_name}.csv"), test_mode, LABEL_MAP)
    paired = PairedFeatureDataset(256, str(LISTS / f"{list_name}.csv"), test_mode, LABEL_MAP)
    assert len(orig) == len(paired)
    for i in np.linspace(0, len(orig) - 1, 12).astype(int):
        a, b = orig[i], paired[i]
        assert torch.equal(a[0], b[0][..., :512]) and a[1:] == b[1:]
        # the LaSt half is the same frames / crop processed identically
        last = np.load(paired.df.loc[i]["last_path"])
        import utils.tools as tools
        ref = (tools.process_split if test_mode else tools.process_feat)(last, 256)[0]
        assert np.array_equal(b[0][..., 512:].numpy(), ref)


@needs_lists
def test_split_hygiene():
    tr, va, te = (pd.read_csv(LISTS / f"sit_{s}.csv") for s in ("train", "val", "test"))
    vtr, vva, vte = set(tr.video_id), set(va.video_id), set(te.video_id)
    assert not (vtr & vva) and not (vtr & vte) and not (vva & vte)
    assert (tr.groupby("video_id")["crop"].nunique() == 10).all()
    assert set(va.crop) == {5} and set(te.crop) == {5}
    # test list is exactly the original DSANet test list (same videos, same crop, same order)
    sys.path.insert(0, str(ROOT / "scripts"))
    from make_lists import ORIG_LIST, video_key

    orig = pd.read_csv(ORIG_LIST / "mvs_sit_test.csv")
    assert [video_key(p) for p in orig.path] == list(te.video_id)
    assert list(orig.label) == list(te.label)
    assert [int(Path(p).stem.rsplit("__", 1)[1]) for p in orig.path] == list(te.crop)
    orig_train = {video_key(p) for p in pd.read_csv(ORIG_LIST / "mvs_sit_train.csv").path}
    assert vtr | vva == orig_train


@needs_lists
@pytest.mark.parametrize("split", ["val", "test"])
def test_gt_files_match_lists(split):
    df = pd.read_csv(LISTS / f"sit_{split}.csv")
    gt = np.load(LISTS / f"gt_sit_{split}.npy")
    segs = np.load(LISTS / f"gt_segment_sit_{split}.npy", allow_pickle=True)
    labels = np.load(LISTS / f"gt_label_sit_{split}.npy", allow_pickle=True)
    T = [np.load(p, mmap_mode="r").shape[0] for p in df.path]
    assert len(gt) == sum(T) and len(segs) == len(labels) == len(df)
    for t, s, l, lab in zip(T, segs, labels, df.label):
        assert all(x == lab for x in l)
        if lab == "normal":
            assert [list(x) for x in s] == [[0, t]]
        else:
            assert all(0 <= a < b <= t for a, b in s)


@pytest.mark.slow
@needs_lists
def test_training_loop_reproduces_original_mvs1_train(tmp_path, monkeypatch):
    """Two epochs of the ORIGINAL mvs1_train.train() vs scripts/train_exp1.train() with
    fusion_target=none, on a 160-row subset, selecting on the same validation split.
    With the original (stale) text-cache behaviour both must produce identical weights."""
    import mvs1_train
    from common import LABEL_MAP, build_model, dsanet_args, load_config, load_gt, make_dataset
    from mvs1_train import setup_seed
    from torch.utils.data import DataLoader
    from train_exp1 import train as our_train

    sub = pd.read_csv(LISTS / "sit_train.csv").sample(n=160, random_state=0)
    sub.to_csv(tmp_path / "train_sub.csv", index=False)
    cfg = load_config(CONFIGS["none"])
    cfg["training"]["eval_clear_text_cache"] = False
    monkeypatch.chdir(tmp_path)  # original test() writes plots to ./results

    # torch>=2.6 defaults to weights_only=True, which rejects the numpy scalar the
    # original loop stores in its checkpoint ("ap"); allow it for the original code.
    import functools
    monkeypatch.setattr(torch, "load", functools.partial(torch.load, weights_only=False))

    def run(original):
        args = dsanet_args(cfg, 234)
        args.max_epoch = 2
        args.gt_path, args.gt_segment_path, args.gt_label_path = (str(ROOT / cfg["data"]["val"][k]) for k in ("gt", "gt_segment", "gt_label"))
        args.checkpoint_path, args.model_path = str(tmp_path / "ckpt.pth"), str(tmp_path / "model.pth")
        # same order as mvs1_train.py __main__ and train_exp1.py: seed -> loaders -> model
        setup_seed(234)
        tr = DataLoader(make_dataset(cfg, args, str(tmp_path / "train_sub.csv"), False), batch_size=args.batch_size, shuffle=True)
        va = DataLoader(make_dataset(cfg, args, cfg["data"]["val"]["list"], True), batch_size=1, shuffle=False)
        model = build_model(cfg, args, DEVICE)
        if original:
            mvs1_train.train(model, tr, va, args, LABEL_MAP, DEVICE)
        else:
            our_train(model, tr, va, load_gt(cfg, "val"), args, cfg, DEVICE, log=lambda *_: None)
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}

    a, b = run(True), run(False)
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_sp_configs_original_protocol():
    """configs/sp_*.yaml: = nv_* except data.val (= the TEST files), training (seed 235, best test AP1)."""
    names = ["sp_baseline", "sp_exp1_classification_fixed", "sp_exp1_detection_fixed", "sp_exp1_both_fixed"]
    cfgs = {n: yaml.safe_load(open(ROOT / "configs" / f"{n}.yaml")) for n in names}
    nv = yaml.safe_load(open(ROOT / "configs/nv_baseline.yaml"))
    targets = {"sp_baseline": "none", "sp_exp1_classification_fixed": "classification",
               "sp_exp1_detection_fixed": "detection", "sp_exp1_both_fixed": "both"}
    for n, c in cfgs.items():
        assert c["experiment"]["fusion_target"] == targets[n] and c["experiment"]["alpha_mode"] == "fixed"
        assert c["experiment"]["alpha_init"] == 0.1 and c["experiment"]["use_extra_projection"] is False
        assert c["data"]["val"] == c["data"]["test"] == nv["data"]["test"]
        assert c["data"]["train"] == nv["data"]["train"] and c["dsanet"] == nv["dsanet"] and c["features"] == nv["features"]
        assert c["training"]["seeds"] == [235] and c["training"]["selection"] == "best_val"
        assert c["training"]["selection_metric"] == "AP1"
