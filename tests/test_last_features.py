"""LaSt feature extraction: official formula, shapes, CLIP freezing, stored-feature alignment."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import DEVICE, ROOT

FEAT_ROOT = ROOT / "features/openai_vitb16"
CHECK_VIDEO = ("0714", "f02", "f02-0-000000")


def readme_last(x, k):
    """LAST-ViT README / cls_pretrain/conf.py dense_vit.forward, verbatim except k."""
    kernel_size, sigma = 768, 768 ** 0.5
    gs_k = torch.exp(-0.5 * (torch.arange(-kernel_size // 2 + 1, kernel_size // 2 + 1).float() / sigma) ** 2)
    gs_k = (gs_k / torch.max(gs_k)).to(x.device).unsqueeze(0).unsqueeze(0)
    x_detach = x
    x = torch.fft.fft(x, dim=-1)
    x = torch.fft.fftshift(x, dim=-1)
    x = x * gs_k
    x = torch.fft.ifftshift(x, dim=-1)
    x = torch.fft.ifft(x, dim=-1).real
    diff = x_detach / torch.abs(x - x_detach)
    _, indices = torch.topk(diff, k=k, dim=1, largest=True)
    sel_p = torch.gather(x_detach, 1, indices)
    return torch.mean(sel_p, dim=1), indices


@pytest.fixture(scope="module")
def clip_and_extractor():
    from extract_features import load_vadclip_preprocess

    pre = load_vadclip_preprocess()
    from clip import clip
    from models.last_feature_extractor import LaStCLIPFeatureExtractor

    model, _ = clip.load("ViT-B/16", device=DEVICE)
    model.eval()
    return pre, model, LaStCLIPFeatureExtractor(model, topk=98).to(DEVICE).eval()


@pytest.fixture(scope="module")
def frames():
    from extract_features import read_frames

    day, cdir, stem = CHECK_VIDEO
    return read_frames(Path(f"/home/user/data/mvs_full/videos/output{day}/{cdir}/{stem}.mkv"), "bgr")


def preprocessed(pre, frames, crop, start=0, n=64):
    batch = pre._prepare_chunk_tensor(frames[start:start + n], DEVICE)
    return pre._normalize_batch(pre._apply_crop(batch, crop), DEVICE)


def test_selector_matches_official_training_code(clip_and_extractor, frames):
    pre, model, ex = clip_and_extractor
    from models.last_feature_extractor import clip_visual_tokens

    with torch.no_grad():
        tok = clip_visual_tokens(model.visual, preprocessed(pre, frames, 0, 0, 8))
        patches = model.visual.ln_post(tok[:, 1:].float())
        ours = ex.selector(patches)
        ref, ref_idx = readme_last(patches, 98)
    # identical selections except where the official eps clamp is active (none or a
    # handful of entries per frame); pooled tokens must agree to float precision
    same_idx = (torch.sort(ours["selected_indices"], 1)[0] == torch.sort(ref_idx, 1)[0]).float().mean().item()
    assert same_idx > 0.999
    assert torch.allclose(ours["cls_token"], ref, atol=1e-4)


def test_topk_over_patches_and_raw_feature_pooling(clip_and_extractor):
    _, _, ex = clip_and_extractor
    x = torch.randn(3, 196, 768, device=DEVICE)
    out = ex.selector(x)
    idx = out["selected_indices"]
    assert idx.shape == (3, 98, 768)  # K patches per channel
    assert idx.max() < 196
    torch.testing.assert_close(out["cls_token"], torch.gather(x, 1, idx).mean(1), rtol=0, atol=0)
    # FFT is over the channel dim: each patch is filtered independently of the others
    perm = torch.randperm(196, device=DEVICE)
    torch.testing.assert_close(ex.selector.low_pass_filter(x)[:, perm], ex.selector.low_pass_filter(x[:, perm]))


def test_shapes_and_cls_equals_encode_image(clip_and_extractor, frames):
    pre, model, ex = clip_and_extractor
    x = preprocessed(pre, frames, 5, 100, 4)
    out = ex(x)
    with torch.no_grad():
        ref = model.encode_image(x)
    assert out["cls"].shape == (4, 512) and out["last"].shape == (4, 512) and out["last_hidden"].shape == (4, 768)
    assert torch.equal(out["cls"], ref)
    assert torch.isfinite(out["last"]).all()


def test_last_uses_frozen_clip_projection(clip_and_extractor, frames):
    pre, model, ex = clip_and_extractor
    out = ex(preprocessed(pre, frames, 0, 0, 2))
    torch.testing.assert_close(out["last"], out["last_hidden"] @ model.visual.proj.float())
    assert not any(p.requires_grad for p in ex.parameters())


def test_clip_weights_are_original_openai(clip_and_extractor):
    _, model, _ = clip_and_extractor
    ckpt = torch.jit.load(str(Path.home() / ".cache/clip/ViT-B-16.pt"), map_location="cpu").state_dict()
    sd = model.state_dict()
    for k in ("visual.proj", "visual.ln_post.weight", "visual.transformer.resblocks.11.attn.in_proj_weight", "visual.conv1.weight"):
        assert torch.equal(sd[k].cpu().float(), ckpt[k].float()), k


needs_features = pytest.mark.skipif(not (FEAT_ROOT / "manifest.csv").exists(), reason="features not extracted")


@needs_features
@pytest.mark.parametrize("crop,start", [(0, 0), (5, 0), (9, 1024)])
def test_stored_features_are_frame_and_crop_aligned(clip_and_extractor, frames, crop, start):
    """Recompute frames [start, start+64) (one extraction batch) and compare with the
    stored rows: row t of cls/last must come from frame t and the same crop."""
    pre, model, ex = clip_and_extractor
    day, cdir, stem = CHECK_VIDEO
    out = ex(preprocessed(pre, frames, crop, start, 64))
    for kind, key in (("cls", "cls"), ("last98", "last")):
        stored = np.load(FEAT_ROOT / kind / day / cdir / f"{stem}__{crop}.npy")
        np.testing.assert_allclose(stored[start:start + 64], out[key].cpu().numpy(), atol=1e-4, rtol=0)
        shifted = np.abs(stored[start + 1:start + 65] - out[key].cpu().numpy()).max()
        assert shifted > 1e-2  # a one-frame shift would be detected
    other = 0 if crop != 0 else 5
    assert np.abs(np.load(FEAT_ROOT / "cls" / day / cdir / f"{stem}__{other}.npy")[start:start + 64]
                  - out["cls"].cpu().numpy()).max() > 1e-2  # a crop swap would be detected


@needs_features
def test_manifest_shapes_and_pairs():
    man = pd.read_csv(FEAT_ROOT / "manifest.csv")
    assert (man.groupby("video_id")["crop"].nunique() == 10).all()
    for _, r in man.sample(n=min(60, len(man)), random_state=0).iterrows():
        c = np.load(r["cls_path"], mmap_mode="r")
        l = np.load(r["last_path"], mmap_mode="r")
        assert c.shape == l.shape == (r["n_frames"], 512)
        assert c.dtype == l.dtype == np.float32
        assert np.isfinite(c).all() and np.isfinite(l).all()
