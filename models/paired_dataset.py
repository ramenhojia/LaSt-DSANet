"""Dataset adapter returning [cls | last] features (width 1024) for one list row.

The list CSV keeps the original DSANet columns (path,label) — `path` is the CLS feature,
so the original XDDataset can read the same CSV for the baseline — plus `last_path`.
CLS and LaSt are concatenated BEFORE the original temporal processing
(tools.process_feat / process_split), so both go through exactly the same frame
selection, averaging and padding.  Because process_feat's uniform averaging is linear,
fusing after it equals fusing per frame.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "dsanet") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsanet"))

import utils.tools as tools  # noqa: E402
from utils.dataset import XDDataset, _resolve_label  # noqa: E402


class PairedFeatureDataset(XDDataset):
    def __getitem__(self, index):
        row = self.df.loc[index]
        path = row["path"]
        label = _resolve_label(path, row["label"])
        cls = np.load(path)
        last = np.load(row["last_path"])
        if cls.shape != last.shape or cls.shape[1] != 512:
            raise ValueError(f"CLS/LaSt misaligned for {path}: {cls.shape} vs {last.shape}")
        clip_feature = np.concatenate([cls, last], axis=1)
        if self.test_mode == False:
            clip_feature, clip_length = tools.process_feat(clip_feature, self.clip_dim)
        else:
            clip_feature, clip_length = tools.process_split(clip_feature, self.clip_dim)

        clip_feature = torch.tensor(clip_feature)
        clip_label = row["label"]
        if self.test_mode == False:
            return clip_feature, clip_label, clip_length
        else:
            return clip_feature, clip_label, clip_length, path, label
