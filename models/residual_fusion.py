"""Branch-specific residual fusion of LaSt features into the original DSANet.

Original DSANet (dsanet/model.py, unmodified) runs ONE shared video encoder
(`encode_video`: temporal Transformer + GCN) on the frame features and feeds its output to
both branches:

  detection branch      : logits1 = classifier(V + mlp2(V));  SGNM(V, logits1)
                          (losses: CLAS2 on logits1, consistency + gather loss)
  classification branch : logits2 = <V, text + logits1-pooled V> / 0.07
                          logits3/4 = <logits1-weighted abnormal / normal pooled V, text>
                          (losses: CLASM on logits2, CLASM_EVENT / CLASM_BKG on logits3/4)

Because V is shared, "fuse LaSt into one branch only" cannot be done by editing one tensor.
Minimal change used here: the SAME encoder (same weights) is run once per branch,

  V_det   = encode_video(f_det)    -> everything the detection branch consumes
  V_class = encode_video(f_class)  -> everything the classification branch consumes

with (f_det, f_class) = (f_cls, f_cls + a f_last) for "classification" and
(f_cls + a f_last, f_cls) for "detection".  For "none" the original
DSANet.forward is called unchanged (single encoder pass).  For "both" (1C) both branches
get f_cls + a f_last; since the two inputs are identical this is exactly the original
DSANet.forward on the fused feature (single encoder pass).

Interactions kept from the original DSANet (not removed):
  * logits1 (detection) weights the visual pooling inside the classification branch;
  * the encoder / position embeddings are shared, so gradients from both branches
    update the same encoder weights.
Hence "detection-only" still changes classification OUTPUTS indirectly (through logits1
and shared weights), but the classification branch's direct input stays f_cls.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DSANET_SRC = ROOT / "dsanet"
if str(DSANET_SRC) not in sys.path:
    sys.path.insert(0, str(DSANET_SRC))

from model import DSANet  # noqa: E402  (original, unmodified)

FUSION_TARGETS = ("none", "classification", "detection", "both")
ALPHA_MODES = ("fixed", "learnable")
FEAT_DIM = 512


class ResidualFusion(nn.Module):
    """f_fused = f_cls + alpha * f_last.  No projection, no other parameters."""

    def __init__(self, alpha_mode: str, alpha_init: float):
        super().__init__()
        if alpha_mode not in ALPHA_MODES:
            raise ValueError(f"alpha_mode must be one of {ALPHA_MODES}, got {alpha_mode!r}")
        self.alpha_mode = alpha_mode
        alpha = torch.tensor(float(alpha_init), dtype=torch.float32)
        if alpha_mode == "fixed":
            self.register_buffer("alpha", alpha)  # no gradient, not in the optimizer
        else:
            self.alpha = nn.Parameter(alpha)  # single scalar, trained by the DSANet losses

    def forward(self, f_cls, f_last):
        return f_cls + self.alpha * f_last


class BranchFusionDSANet(DSANet):
    def __init__(self, *dsanet_args, fusion_target="none", alpha_mode="fixed", alpha_init=0.1,
                 use_extra_projection=False, **dsanet_kwargs):
        if fusion_target not in FUSION_TARGETS:
            raise ValueError(f"fusion_target must be one of {FUSION_TARGETS}, got {fusion_target!r}")
        if use_extra_projection:
            raise ValueError("Experiment 1 forbids an extra trainable projection (use_extra_projection must be false)")
        super().__init__(*dsanet_args, **dsanet_kwargs)
        self.fusion_target = fusion_target
        # Created after DSANet.__init__ and without random init, so all DSANet weights are
        # initialised identically to the baseline for the same seed.
        self.fusion = None if fusion_target == "none" else ResidualFusion(alpha_mode, alpha_init)
        self.record_branch_inputs = False  # tests: keep the tensors entering each branch
        self.branch_inputs = None

    @property
    def alpha_value(self):
        return None if self.fusion is None else float(self.fusion.alpha.detach())

    def route(self, visual):
        """Split [.., 1024] = [cls | last] into the direct inputs of the two branches."""
        if self.fusion is None:
            return visual, visual
        if visual.shape[-1] != 2 * FEAT_DIM:
            raise ValueError(f"fusion '{self.fusion_target}' expects [cls|last] features of width {2 * FEAT_DIM}, got {visual.shape[-1]}")
        f_cls, f_last = visual[..., :FEAT_DIM], visual[..., FEAT_DIM:]
        fused = self.fusion(f_cls.float(), f_last.float())
        if self.fusion_target == "classification":
            return f_cls, fused
        if self.fusion_target == "both":
            return fused, fused
        return fused, f_cls

    def forward(self, visual, padding_mask, text, lengths, DNP_use, scale=10):
        if self.fusion is None:
            if self.record_branch_inputs:
                self.branch_inputs = {"det": visual, "class": visual}
            return super().forward(visual, padding_mask, text, lengths, DNP_use, scale)

        f_det, f_class = self.route(visual)
        if self.fusion_target == "both":
            if self.record_branch_inputs:
                self.branch_inputs = {"det": f_det, "class": f_class}
            return super().forward(f_det, padding_mask, text, lengths, DNP_use, scale)
        # Shared encoder, one pass per branch input.
        det_features = self.encode_video(f_det, padding_mask, lengths)
        class_features = self.encode_video(f_class, padding_mask, lengths)
        if self.record_branch_inputs:
            self.branch_inputs = {"det": f_det, "class": f_class,
                                  "det_features": det_features, "class_features": class_features}

        # ---- detection branch (model.py l.417) --------------------------------------
        logits1 = self.classifier(det_features + self.mlp2(det_features))

        # ---- classification branch (model.py l.420-459), visual_features -> class_features
        text_features_ori = self.get_text_features(text)

        text_features = text_features_ori
        logits_attn = logits1.permute(0, 2, 1)
        visual_attn = logits_attn @ class_features
        visual_attn = visual_attn / visual_attn.norm(dim=-1, keepdim=True)
        visual_attn = visual_attn.expand(visual_attn.shape[0], text_features_ori.shape[0], visual_attn.shape[2])
        text_features = text_features_ori.unsqueeze(0)
        text_features = text_features.expand(visual_attn.shape[0], text_features.shape[1], text_features.shape[2])
        text_features = text_features + visual_attn
        text_features = text_features + self.mlp1(text_features)

        visual_features_norm = class_features / class_features.norm(dim=-1, keepdim=True)
        text_features_norm = text_features / text_features.norm(dim=-1, keepdim=True)
        text_features_norm = text_features_norm.permute(0, 2, 1)
        logits2 = visual_features_norm @ text_features_norm.type(visual_features_norm.dtype) / 0.07

        logits = torch.sigmoid(logits1)
        abn_logits = (scale * logits).exp() - 1
        abn_logits = F.normalize(abn_logits, p=1, dim=1)
        nor_logits = (scale * (1. - logits)).exp() - 1
        nor_logits = F.normalize(nor_logits, p=1, dim=1)

        abn_feat = torch.matmul(abn_logits.permute(0, 2, 1), class_features)
        abn_feat_ori = abn_feat
        nor_feat = torch.matmul(nor_logits.permute(0, 2, 1), class_features)
        nor_feat_ori = nor_feat

        nor_text_features = text_features_ori.unsqueeze(0)
        nor_text_features = nor_text_features.expand(abn_feat.shape[0], nor_text_features.shape[1], nor_text_features.shape[2])

        nor_text_features_norm = nor_text_features / nor_text_features.norm(dim=-1, keepdim=True)
        nor_text_features_norm = nor_text_features_norm.permute(0, 2, 1)
        nor_visual_features_norm = nor_feat_ori / nor_feat_ori.norm(dim=-1, keepdim=True)
        abn_visual_features_norm = abn_feat_ori / abn_feat_ori.norm(dim=-1, keepdim=True)
        logits3 = abn_visual_features_norm @ nor_text_features_norm.type(abn_visual_features_norm.dtype) / 0.07
        logits4 = nor_visual_features_norm @ nor_text_features_norm.type(nor_visual_features_norm.dtype) / 0.07

        # ---- detection branch: SGNM normality modelling (model.py l.462-468) ------------
        if DNP_use:
            DNP = {}
            reconstructed_features, g_loss = self.video_anomaly_refiner(det_features, logits1)
            DNP['reconstructed_features'] = reconstructed_features
            DNP['g_loss'] = g_loss
            DNP['original_features'] = det_features
            return text_features_ori, logits1, logits2, logits3, logits4, DNP
        else:
            return text_features_ori, logits1, logits2, logits3, logits4


CLIP_PREFIXES = ("clipmodel.", "clip_adapter.clipmodel.")


def trainable_state_dict(model):
    """State dict without the frozen OpenAI CLIP weights (they are reloaded from the
    official checkpoint by DSANet.__init__)."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith(CLIP_PREFIXES)}


def load_trainable_state_dict(model, state):
    res = model.load_state_dict(state, strict=False)
    bad_missing = [k for k in res.missing_keys if not k.startswith(CLIP_PREFIXES)]
    if bad_missing or res.unexpected_keys:
        raise RuntimeError(f"checkpoint mismatch: missing={bad_missing} unexpected={res.unexpected_keys}")
