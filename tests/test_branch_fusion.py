"""Branch routing, alpha handling, projection / CLIP freezing, checkpoints."""
import pytest
import torch
from conftest import DEVICE, build

from mvs1_train import CLAS2, CLASM, CLASM_BKG, CLASM_EVENT, consistency_loss_fn


def run(model, cls, last, lengths, prompt_text, with_last=True):
    x = torch.cat([cls, last], -1) if with_last else cls
    return model(x, None, prompt_text, lengths, True)


def total_loss(out, labels_vec, lengths, args):
    text_features, logits1, logits2, logits3, logits4, DNP = out
    loss1 = CLAS2(logits1, labels_vec, lengths, DEVICE)
    loss2 = CLASM(logits2, labels_vec, lengths, DEVICE)
    cons = consistency_loss_fn(logits1=logits1, original_features=DNP["original_features"],
                               reconstructed_features=DNP["reconstructed_features"], lengths=lengths)
    loss4 = CLASM_EVENT(logits3, labels_vec, lengths, DEVICE)
    loss5 = CLASM_BKG(logits4, labels_vec, lengths, DEVICE)
    return loss1 + loss2 * args.loss2_weight + loss4 + loss5 + cons + DNP["g_loss"]


def labels_vec(labels, prompt_text):
    from common import LABEL_MAP
    from utils.tools import get_batch_label

    return get_batch_label(labels, prompt_text, LABEL_MAP).to(DEVICE)


def same(x, y):
    # bit-exact; NaN == NaN (the original DSANet yields 0/0 in logits3/4 when every frame
    # is saturated, which happens for perturbed toy weights)
    return x.shape == y.shape and torch.allclose(x, y, rtol=0, atol=0, equal_nan=True)


def outputs_equal(a, b):
    for x, y in zip(a[:5], b[:5]):
        if not same(x, y):
            return False
    return all(same(a[5][k], b[5][k]) for k in ("reconstructed_features", "g_loss", "original_features"))


@pytest.fixture(scope="module")
def baseline():
    return build("none")[0]


@pytest.mark.parametrize("target", ["classification", "detection"])
def test_alpha_zero_equals_baseline(target, baseline, toy_batch, prompt_text):
    cls, last, lengths, _ = toy_batch
    model, _, _ = build(target, alpha_init=0.0)
    model.load_state_dict(baseline.state_dict(), strict=False)
    for mode in ("train", "eval"):
        getattr(model, mode)(), getattr(baseline, mode)()
        model._text_features_cache = baseline._text_features_cache = None
        with torch.no_grad():
            a = run(baseline, cls, last, lengths, prompt_text, with_last=False)
            b = run(model, cls, last, lengths, prompt_text)
        assert outputs_equal(a, b), f"{target}/{mode}: alpha=0 differs from baseline"


def test_same_seed_same_init(toy_batch):
    """Fusion variants start from exactly the baseline's DSANet weights."""
    base = build("none")[0].state_dict()
    for key in ("classification", "detection", "classification_learnable", "detection_learnable"):
        sd = build(key)[0].state_dict()
        assert set(sd) - set(base) == {"fusion.alpha"}
        assert all(torch.equal(sd[k], base[k]) for k in base), key


@pytest.mark.parametrize("target", ["classification", "detection"])
def test_branch_direct_inputs(target, toy_batch, prompt_text):
    cls, last, lengths, _ = toy_batch
    model, _, _ = build(target)
    model.eval()
    model.record_branch_inputs = True
    with torch.no_grad():
        run(model, cls, last, lengths, prompt_text)
    bi = model.branch_inputs
    fused = cls + 0.1 * last
    if target == "classification":
        assert torch.equal(bi["det"], cls) and torch.equal(bi["class"], fused)
    else:
        assert torch.equal(bi["det"], fused) and torch.equal(bi["class"], cls)
    assert not torch.equal(bi["det_features"], bi["class_features"])


@pytest.mark.parametrize("target", ["classification", "detection"])
def test_last_reaches_only_the_target_branch(target, toy_batch, prompt_text):
    """Gradients of each branch's own losses w.r.t. f_last.

    classification-only: classification losses depend on f_last, the detection loss
                         (CLAS2 on logits1) and SGNM outputs do not.
    detection-only     : the detection loss depends on f_last; in the classification
                         branch f_last only enters through logits1 (original
                         det->cls interaction), never through the branch's own features.
    """
    cls, last, lengths, labels = toy_batch
    model, _, args = build(target)
    model.train()
    model.record_branch_inputs = True
    last = last.clone().requires_grad_(True)
    out = run(model, cls, last, lengths, prompt_text)
    text_features, logits1, logits2, logits3, logits4, DNP = out
    lv = labels_vec(labels, prompt_text)

    def grad_of(t):
        g = torch.autograd.grad(t, last, retain_graph=True, allow_unused=True)[0]
        return 0.0 if g is None else g.abs().sum().item()

    det_loss = CLAS2(logits1, lv, lengths, DEVICE)
    cls_loss = CLASM(logits2, lv, lengths, DEVICE) + CLASM_EVENT(logits3, lv, lengths, DEVICE)
    sgnm = DNP["reconstructed_features"].sum() + DNP["g_loss"]
    # direct dependence of the classification branch features
    class_feat = model.branch_inputs["class_features"].sum()
    det_feat = model.branch_inputs["det_features"].sum()
    if target == "classification":
        assert grad_of(det_loss) == 0.0 and grad_of(sgnm) == 0.0 and grad_of(det_feat) == 0.0
        assert grad_of(cls_loss) > 0 and grad_of(class_feat) > 0
    else:
        assert grad_of(det_loss) > 0 and grad_of(sgnm) > 0 and grad_of(det_feat) > 0
        assert grad_of(class_feat) == 0.0


def test_classification_fusion_changes_type_scores(toy_batch, prompt_text):
    """Perturbing f_last changes logits2 (used for the class probabilities at test time)
    in classification-only mode, while logits1 stays bit-identical."""
    cls, last, lengths, _ = toy_batch
    model, _, _ = build("classification")
    model.eval()
    with torch.no_grad():
        a = run(model, cls, last, lengths, prompt_text)
        b = run(model, cls, last * 1.5, lengths, prompt_text)
    assert torch.equal(a[1], b[1])
    assert not torch.allclose(a[2], b[2])


def test_detection_fusion_changes_anomaly_scores(toy_batch, prompt_text):
    cls, last, lengths, _ = toy_batch
    model, _, _ = build("detection")
    model.eval()
    with torch.no_grad():
        a = run(model, cls, last, lengths, prompt_text)
        b = run(model, cls, last * 1.5, lengths, prompt_text)
    assert not torch.allclose(a[1], b[1])


def test_fixed_alpha_has_no_gradient(toy_batch, prompt_text):
    cls, last, lengths, labels = toy_batch
    model, _, args = build("classification")
    names = {n for n, _ in model.named_parameters()}
    assert "fusion.alpha" not in names
    assert "fusion.alpha" in dict(model.named_buffers())
    assert not model.fusion.alpha.requires_grad
    model.train()
    total_loss(run(model, cls, last, lengths, prompt_text), labels_vec(labels, prompt_text), lengths, args).backward()
    assert model.fusion.alpha.grad is None and model.alpha_value == pytest.approx(0.1)


@pytest.mark.parametrize("key", ["classification_learnable", "detection_learnable"])
def test_learnable_alpha_gets_gradient(key, toy_batch, prompt_text):
    cls, last, lengths, labels = toy_batch
    model, _, args = build(key)
    assert isinstance(model.fusion.alpha, torch.nn.Parameter) and model.fusion.alpha.numel() == 1
    model.train()
    total_loss(run(model, cls, last, lengths, prompt_text), labels_vec(labels, prompt_text), lengths, args).backward()
    g = model.fusion.alpha.grad
    assert g is not None and torch.isfinite(g) and g.abs().item() > 0
    opt = torch.optim.AdamW([model.fusion.alpha], lr=1e-4)
    opt.step()
    assert model.alpha_value != pytest.approx(0.1, abs=0)


def test_no_extra_projection():
    base = build("none")[0]
    base_trainable = {n for n, p in base.named_parameters() if p.requires_grad}
    base_modules = {n for n, _ in base.named_modules()}
    for key, expected in (("classification", set()), ("detection", set()),
                          ("classification_learnable", {"fusion.alpha"}), ("detection_learnable", {"fusion.alpha"})):
        m = build(key)[0]
        trainable = {n for n, p in m.named_parameters() if p.requires_grad}
        assert trainable - base_trainable == expected, key
        new_modules = {n for n, _ in m.named_modules()} - base_modules
        assert new_modules == {"fusion"}, new_modules
        assert sum(p.numel() for n, p in m.named_parameters() if n.startswith("fusion")) == len(expected)
    from models.residual_fusion import BranchFusionDSANet

    with pytest.raises(ValueError):
        BranchFusionDSANet.__init__(object.__new__(BranchFusionDSANet), use_extra_projection=True)


def test_clip_and_projection_frozen_during_training(toy_batch, prompt_text):
    cls, last, lengths, labels = toy_batch
    model, _, args = build("detection_learnable")
    clip_params = {n: p for n, p in model.named_parameters() if "clipmodel" in n}
    assert clip_params and not any(p.requires_grad for p in clip_params.values())
    before = {n: p.detach().clone() for n, p in clip_params.items()}
    proj_before = model.clipmodel.visual.proj.detach().clone()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    model.train()
    for _ in range(2):
        opt.zero_grad()
        total_loss(run(model, cls, last, lengths, prompt_text), labels_vec(labels, prompt_text), lengths, args).backward()
        opt.step()
    assert all(torch.equal(before[n], p) for n, p in clip_params.items())
    assert torch.equal(proj_before, model.clipmodel.visual.proj)


@pytest.mark.parametrize("key", ["none", "classification", "detection", "detection_learnable"])
def test_finite_outputs(key, toy_batch, prompt_text):
    cls, last, lengths, _ = toy_batch
    model, _, _ = build(key)
    model.eval()
    with torch.no_grad():
        out = run(model, cls, last, lengths, prompt_text, with_last=(key != "none"))
    assert all(torch.isfinite(t).all() for t in out[:5])


@pytest.mark.parametrize("key", ["none", "classification", "detection_learnable"])
def test_checkpoint_roundtrip(key, toy_batch, prompt_text, tmp_path):
    from models.residual_fusion import load_trainable_state_dict, trainable_state_dict

    cls, last, lengths, _ = toy_batch
    model, _, _ = build(key, seed=1)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(0.01)
    sd = trainable_state_dict(model)
    assert not any(k.startswith(("clipmodel.", "clip_adapter.clipmodel.")) for k in sd)
    torch.save(sd, tmp_path / "m.pth")
    fresh, _, _ = build(key, seed=2)
    load_trainable_state_dict(fresh, torch.load(tmp_path / "m.pth"))
    model.eval(), fresh.eval()
    with torch.no_grad():
        a = run(model, cls, last, lengths, prompt_text, with_last=(key != "none"))
        b = run(fresh, cls, last, lengths, prompt_text, with_last=(key != "none"))
    assert outputs_equal(a, b)


def test_checkpoint_not_interchangeable():
    """A baseline checkpoint cannot be silently loaded into a fusion model (alpha missing)."""
    from models.residual_fusion import load_trainable_state_dict, trainable_state_dict

    sd = trainable_state_dict(build("none")[0])
    with pytest.raises(RuntimeError):
        load_trainable_state_dict(build("classification")[0], sd)


# ---------------------------------------------------------------- 1C: f_cls + a f_last into BOTH branches
def test_both_equals_baseline_on_fused_input(baseline, toy_batch, prompt_text):
    """1C = the original DSANet fed f_cls + 0.1 f_last (same weights, same outputs, bit-exact)."""
    cls, last, lengths, _ = toy_batch
    model, _, _ = build("both")
    assert model.alpha_value == pytest.approx(0.1)
    model.load_state_dict(baseline.state_dict(), strict=False)
    fused = cls.float() + model.fusion.alpha * last.float()
    for mode in ("train", "eval"):
        getattr(model, mode)(), getattr(baseline, mode)()
        model._text_features_cache = baseline._text_features_cache = None
        with torch.no_grad():
            a = baseline(fused, None, prompt_text, lengths, True)
            b = run(model, cls, last, lengths, prompt_text)
        assert outputs_equal(a, b), f"both/{mode}: differs from baseline on the fused input"


def test_both_branch_inputs(toy_batch, prompt_text):
    cls, last, lengths, _ = toy_batch
    model, _, _ = build("both")
    model.eval()
    model.record_branch_inputs = True
    with torch.no_grad():
        run(model, cls, last, lengths, prompt_text)
    fused = cls.float() + 0.1 * last.float()
    assert same(model.branch_inputs["det"], fused) and same(model.branch_inputs["class"], fused)


def test_both_same_init_as_baseline():
    base = build("none")[0].state_dict()
    sd = build("both")[0].state_dict()
    assert set(sd) - set(base) == {"fusion.alpha"}
    assert all(torch.equal(sd[k], base[k]) for k in base)
