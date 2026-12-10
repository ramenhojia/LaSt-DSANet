"""Frozen OpenAI CLIP ViT-B/16 -> (CLS feature, LaSt feature), both 512-d.

CLS  : exactly ``clip_model.encode_image`` = ln_post(x[:, 0]) @ proj, as in the original
       MVS/VadCLIP feature extraction used by DSANet.  The bundled VadCLIP ``clip`` package
       has ``convert_weights`` disabled, so the whole model runs in fp32.
LaSt : official LAST-ViT token selection applied to the 196 patch tokens of the same
       forward pass, then the frozen CLIP projection:

           X      = ln_post(x[:, 1:])                    [B, 196, 768]
           X_low  = ifft(ifftshift(fftshift(fft(X, dim=-1)) * g)).real
                    g = Gaussian, length 768, sigma = sqrt(768), max-normalised
           S      = X / clamp(|X_low - X|, 1e-6)          (official "repo" score)
           I_c    = TopK_i S[:, i, c], K = 98             (per channel, over patches)
           h_c    = mean_{i in I_c} X[:, i, c]            (raw tokens, not scores)
           f_last = h @ proj                              [B, 512]

The FFT runs over the hidden/channel dimension (dim=-1), as in the official code, not
over the 14x14 spatial grid.  ln_post is applied before selection because the official
LaSt-ViT operates on the encoder output of torchvision's ViT, which already includes the
final LayerNorm (``encoder.ln``); CLIP's ``ln_post`` is the counterpart.

The token selector is the official ``LASTAggregator`` from the LAST-ViT repository
(third_party/last_vit, vendored unmodified).
"""
import importlib.util
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
_OFFICIAL = ROOT / "third_party" / "last_vit" / "visualize_patch_score_distribution.py"


def load_official_aggregator_class():
    name = "last_vit_official"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _OFFICIAL)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].LASTAggregator


def clip_visual_tokens(visual, images):
    """Run CLIP's VisionTransformer up to the transformer output (before ln_post).

    Mirrors clip/model.py VisionTransformer.forward line by line, but keeps all tokens.
    Returns [B, 1 + 196, 768].
    """
    x = images.type(visual.conv1.weight.dtype)
    x = visual.conv1(x)
    x = x.reshape(x.shape[0], x.shape[1], -1)
    x = x.permute(0, 2, 1)
    x = torch.cat([visual.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)
    x = x + visual.positional_embedding.to(x.dtype)
    x = visual.ln_pre(x)
    x = x.permute(1, 0, 2)
    x = visual.transformer(x)
    x = x.permute(1, 0, 2)
    return x


class LaStCLIPFeatureExtractor(nn.Module):
    def __init__(self, clip_model, topk: int = 98):
        super().__init__()
        self.visual = clip_model.visual
        for p in self.visual.parameters():
            p.requires_grad = False
        width = self.visual.conv1.out_channels
        LASTAggregator = load_official_aggregator_class()
        self.selector = LASTAggregator(hidden_dim=width, topk=topk, score_formula="repo")
        self.topk = topk

    @torch.no_grad()
    def forward(self, images):
        tokens = clip_visual_tokens(self.visual, images)
        cls = self.visual.ln_post(tokens[:, 0, :]) @ self.visual.proj

        patches = self.visual.ln_post(tokens[:, 1:, :].float())
        out = self.selector(patches)
        last_hidden = out["cls_token"]
        last = last_hidden @ self.visual.proj.float()

        # how often the official eps clamp is active (0 => identical to the eps-free
        # training formula in cls_pretrain/conf.py)
        low = self.selector.low_pass_filter(patches)
        n_clamped = int(((low - patches).abs() < self.selector.eps).sum())
        return {
            "cls": cls,
            "last": last,
            "last_hidden": last_hidden,
            "votes": out["vote_counts"],
            "n_clamped": n_clamped,
        }
