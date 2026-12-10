import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "dsanet", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONFIGS = {
    "none": ROOT / "configs/baseline.yaml",
    "classification": ROOT / "configs/exp1_classification_fixed.yaml",
    "detection": ROOT / "configs/exp1_detection_fixed.yaml",
    "classification_learnable": ROOT / "configs/exp1_classification_learnable.yaml",
    "detection_learnable": ROOT / "configs/exp1_detection_learnable.yaml",
    "both": ROOT / "configs/sp_exp1_both_fixed.yaml",  # 1C, original DSANet protocol
}


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: real-data integration tests (minutes)")
    torch.backends.cudnn.deterministic = True


def build(key, seed=234, alpha_init=None):
    from common import build_model, dsanet_args, load_config
    from mvs1_train import setup_seed

    cfg = load_config(CONFIGS[key])
    if alpha_init is not None:
        cfg["experiment"]["alpha_init"] = alpha_init
    args = dsanet_args(cfg, seed)
    setup_seed(seed)
    model = build_model(cfg, args, DEVICE).to(DEVICE)
    return model, cfg, args


@pytest.fixture(scope="session")
def prompt_text():
    from common import LABEL_MAP
    from utils.tools import get_prompt_text

    return get_prompt_text(LABEL_MAP)


@pytest.fixture(scope="session")
def toy_batch():
    """Random [B, T, 512] CLS + LaSt features with CLIP-like norms (|f| ~ 10)."""
    g = torch.Generator().manual_seed(0)
    B, T = 4, 256
    cls = torch.randn(B, T, 512, generator=g) * 10 / 512 ** 0.5
    last = torch.randn(B, T, 512, generator=g) * 9 / 512 ** 0.5
    lengths = torch.tensor([256, 200, 256, 120])
    labels = ["normal", "f01", "f03", "normal"]
    return cls.to(DEVICE), last.to(DEVICE), lengths.to(DEVICE), labels
