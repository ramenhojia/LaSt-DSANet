# LaSt-DSANet

把 **LaSt-ViT** 的前景 feature 以殘差方式加進 **DSANet**，做 MVS 跌倒資料集上的弱監督影片異常偵測（WSVAD）。

```
f = f_cls + α · f_last        (α = 0.1, fixed)
```

- `f_cls`：OpenAI CLIP ViT-B/16 的 CLS feature（原本 DSANet 的輸入）
- `f_last`：同一次 forward 的 patch tokens → 官方 LaSt-ViT aggregator（top-K = 98）→ 凍結的 CLIP `visual.proj` → 512 維
- 不加任何新的 Linear / MLP；CLIP 全部凍結

| 方法 | `f_last` 加到哪裡 | config 名稱 |
|---|---|---|
| 原版 | 不加（只用 CLS） | `baseline` |
| 1A | classification branch | `exp1_classification_fixed` |
| 1B | detection branch | `exp1_detection_fixed` |
| 1C | 兩個 branch | `exp1_both_fixed` |

## 目錄

```
models/        方法本體：LaSt feature extractor、residual fusion、dataset
scripts/       特徵抽取、清單 / config 產生、訓練、評估、彙整
configs/       基礎 config（kf*/k49_* 由 scripts/make_*.py 產生，不進 git）
tests/         pytest
dsanet/        DSANet（MVS 版）原始碼，未修改
third_party/   last_vit：官方 LaSt-ViT aggregator；vadclip：原始 MVS 特徵前處理 + CLIP，皆未修改
```

`dsanet/`、`third_party/` 都是原封不動複製，sha256 記在 `VENDORED_SHA256.txt`，授權見各資料夾內的 `LICENSE`。

## 環境

```bash
conda create -n last-vit python=3.11 -y && conda activate last-vit
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu129
pip install -r requirements.txt
```

CLIP 權重（OpenAI ViT-B/16）第一次執行時會自動下載到 `~/.cache/clip/ViT-B-16.pt`。

## 資料

以下路徑目前寫死在程式中，換機器時要改：

| 用途 | 路徑 | 位置 |
|---|---|---|
| MVS 影片 | `~/data/mvs_full/videos/output<day>/<class>/*.mkv` | `scripts/extract_features.py --video-root` |
| 原始 split 與標註 | `~/research/WSVAD/DSANet/list/`（`mvs_sit_{train,test}.csv`、`mvs_full_labels.txt`） | `scripts/make_lists.py` 的 `ORIG_LIST` |

產出（`features/`、`lists/`、`checkpoints/`、`results/`、`logs/`）都寫在 repo 內，已被 `.gitignore` 排除。

## 執行

所有 `run_*.sh` 都會先 `conda activate last-vit`；`PARALLEL` 預設 2（RTX 4090 上 >2 個同時跑會當機）。

**1. 抽特徵、建清單**

```bash
python scripts/extract_features.py            # -> features/openai_vitb16/{cls,last98}
python scripts/make_lists.py --split sit      # -> lists/sit_*.csv + GT
```

**2. 實驗一（主設定：5-fold、Cosine 30 ep、lr 1e-4、seed 235、held-out fold AP1 選 checkpoint）**

```bash
python scripts/make_kfold.py --epochs 30      # -> lists/kf5_*、configs/kf30_*_f{0..4}.yaml
CONFIGS="$(ls configs/kf30_*_f?.yaml | xargs -n1 basename | sed 's/\.yaml$//')" bash run_sp.sh
python scripts/summarize_kfold.py --epochs 30 # -> results/kf30_*.csv / _summary.md
```

每個 run 由 `train_exp1.py` 訓練、`evaluate_exp1.py` 評估，結果在 `results/<config>/seed235.json`。

**其他**

| 指令 | 內容 |
|---|---|
| `bash run_sp.sh` | 原始 DSANet protocol（全部 96 支訓練、10 epochs、test AP1 選 checkpoint），configs `sp_*` |
| `bash run_exp1.sh` | 最早的設定（sit split + validation），configs `baseline.yaml`、`exp1_*.yaml` |
| `bash run_orig_protocol.sh` | 未修改的 `dsanet/mvs1_train.py`，10 個 seed，當參考 |
| `python scripts/make_kfold.py --sched multistep --epochs 10` | MultiStep 10 ep 的 5-fold（`kfms10_*`） |
| `python scripts/extract_features.py --topk 49 --out features/openai_vitb16_k49` + `make_k49.py` | LaSt top-K = 49 |
| `python scripts/make_desc_configs.py` | f01/f02 加動作描述文字的版本（`kf30desc_*`） |

## 測試

```bash
python -m pytest tests -q
```

部分測試會讀 `~/data/mvs_full` 的影片和已抽好的特徵。
