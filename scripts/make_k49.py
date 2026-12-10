"""LaSt K = 49（196 個小方塊選 49 個）重做 10/14 之後的實驗一（使用者決定 2026-10-17）。

5 組設定：ms10 (sp_*)、cos10 (sp_cos_*)、cos20 (sp_cos20_*)、kf30 (kf30_*_f0-4)、desc (kf30desc_*_f0-4)；
2026-10-17（之後）：加 kfms10（MultiStep 10 ep 5-fold）、kf20（Cosine 20 ep 5-fold）的 fold 1–4（fold 0 = k49_sp_*、k49_sp_cos20_*）。
不做 kf50、kf30descf02。只重跑 1A / 1B / 1C：原版 fusion_target none 只讀 CLS（common.py），結果和 K = 98 相同，沿用。
* 特徵：scripts/extract_features.py --topk 49 --out features/openai_vitb16_k49（原本的 features/openai_vitb16 不動）
* 清單：lists/k49_<原清單>.csv = 原清單只把 last_path 換成 openai_vitb16_k49/last49；CLS 路徑、GT 檔不變
* config：configs/k49_<原 config>.yaml = 原 config 只改 experiment.name、data.*.list、features.root / last_topk
Usage: python scripts/make_k49.py  -> 印出要跑的 config 名稱（給 run_sp.sh 的 CONFIGS）
"""
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
OLD, NEW = "/features/openai_vitb16/last98/", "/features/openai_vitb16_k49/last49/"
GROUPS = ["exp1_classification_fixed", "exp1_detection_fixed", "exp1_both_fixed"]
SRC = ([f"sp_{v}" for v in GROUPS] + [f"sp_cos_{v}" for v in GROUPS] + [f"sp_cos20_{v}" for v in GROUPS]
       + [f"kf30_{v}_f{k}" for k in range(5) for v in GROUPS] + [f"kf30desc_{v}_f{k}" for k in range(5) for v in GROUPS]
       + [f"{p}_{v}_f{k}" for p in ("kfms10", "kf20") for k in range(1, 5) for v in GROUPS])
HEADER = "# = configs/{src}.yaml except LaSt K = 49 (features/openai_vitb16_k49/last49, lists/k49_*).\n" \
         "# scripts/make_k49.py; user decision 2026-10-17.\n"


def k49_list(rel):
    src, dst = ROOT / rel, ROOT / Path(rel).with_name("k49_" + Path(rel).name)
    if not dst.exists():
        df = pd.read_csv(src)
        assert df.last_path.str.contains(OLD, regex=False).all(), rel
        df["last_path"] = df.last_path.str.replace(OLD, NEW, regex=False)
        missing = [p for p in df.last_path.unique() if not Path(p).exists()]
        assert not missing, (rel, len(missing), missing[:2])
        df.to_csv(dst, index=False)
    return str(dst.relative_to(ROOT))


if __name__ == "__main__":
    names = []
    for src in SRC:
        cfg = yaml.safe_load(open(ROOT / "configs" / f"{src}.yaml"))
        assert cfg["experiment"]["fusion_target"] != "none" and cfg["features"]["last_topk"] == 98, src
        cfg["experiment"]["name"] = f"k49_{src}"
        cfg["features"]["root"] = "features/openai_vitb16_k49"
        cfg["features"]["last_topk"] = 49
        for split in ("train", "test", "val"):
            cfg["data"][split]["list"] = k49_list(cfg["data"][split]["list"])
        with open(ROOT / "configs" / f"k49_{src}.yaml", "w") as f:
            f.write(HEADER.format(src=src))
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
        names.append(f"k49_{src}")
    print(" ".join(names))
