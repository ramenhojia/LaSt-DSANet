from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from clip import clip

CLIP_MODEL_NAME = "ViT-B/16"
CROP_MODES = tuple(range(10))
CLIP_MEAN = torch.tensor((0.48145466, 0.4578275, 0.40821073), dtype=torch.float32)
CLIP_STD = torch.tensor((0.26862954, 0.26130258, 0.27577711), dtype=torch.float32)

VIDEO_BATCH = 10


# 依據不同 crop mode 定義要截取的 row/column 範圍，並決定是否水平翻轉。
# 這些模式用來模擬不同視角的影片裁切，以提高 CLIP 特徵抽取的穩定性。
def _build_crop_slice(crop_mode: int) -> tuple[slice, slice, bool]:
    if crop_mode == 0:
        return slice(16, 240), slice(58, 282), False
    if crop_mode == 1:
        return slice(0, 224), slice(0, 224), False
    if crop_mode == 2:
        return slice(0, 224), slice(-224, None), False
    if crop_mode == 3:
        return slice(-224, None), slice(0, 224), False
    if crop_mode == 4:
        return slice(-224, None), slice(-224, None), False
    if crop_mode == 5:
        return slice(16, 240), slice(58, 282), True
    if crop_mode == 6:
        return slice(0, 224), slice(0, 224), True
    if crop_mode == 7:
        return slice(0, 224), slice(-224, None), True
    if crop_mode == 8:
        return slice(-224, None), slice(0, 224), True
    if crop_mode == 9:
        return slice(-224, None), slice(-224, None), True

    raise ValueError(f"invalid crop mode: {crop_mode}")


# 將一批影格整理成 CLIP 可直接處理的張量格式。
# 先由 NHWC 轉成 NCHW，接著將影像大小調整到 CLIP 期望的解析度，最後轉成 RGB 順序。
def _prepare_chunk_tensor(frames: np.ndarray, device: torch.device) -> torch.Tensor:
    batch = torch.from_numpy(np.ascontiguousarray(frames)).to(device=device, dtype=torch.float32)
    batch = batch.permute(0, 3, 1, 2)
    batch = F.interpolate(batch, size=(256, 340), mode="bicubic", align_corners=False)
    batch = batch[:, [2, 1, 0], :, :]
    return batch


# 依照 crop mode 取出感興趣區域，並在需要時水平翻轉。
def _apply_crop(batch: torch.Tensor, crop_mode: int) -> torch.Tensor:
    row_slice, col_slice, flip = _build_crop_slice(crop_mode)
    batch = batch[:, :, row_slice, col_slice]
    if flip:
        batch = torch.flip(batch, dims=(-1,))
    return batch


# 依照 CLIP 預訓練時使用的 ImageNet 平均值與標準差做標準化。
def _normalize_batch(batch: torch.Tensor, device: torch.device) -> torch.Tensor:
    mean = CLIP_MEAN.to(device=device).view(1, 3, 1, 1)
    std = CLIP_STD.to(device=device).view(1, 3, 1, 1)
    return (batch / 255.0 - mean) / std


# 逐一讀取影片，將其拆成多個批次，便於後續 CLIP 特徵抽取。
# 這個函式支援原始影片色彩空間轉換，以及可選的單通道處理。
def iter_video_batches(video_path: Path, batch_size: int, yuv: bool = False, first_channel: bool = False):
    # 如果想支援從資料夾逐張讀取圖片，可使用下列原本註解掉的邏輯；
    # 但目前這份腳本主要處理影片檔案，因此直接使用 OpenCV VideoCapture。
    # if video_path.is_dir():
    #     batch: list[np.ndarray] = []
    #     for frame_path in sorted(video_path.glob("*")):
    #         if frame_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
    #             continue

    #         frame = cv2.imread(str(frame_path))
    #         if frame is None:
    #             continue

    #         batch.append(frame)
    #         if len(batch) >= batch_size:
    #             yield batch
    #             batch = []

    #     if batch:
    #         yield batch
    #     return

    capture = cv2.VideoCapture(str(video_path))
    print(f"Reading video: {video_path}")
    if not capture.isOpened():
        raise RuntimeError(f"cannot read video: {video_path}")

    batch: list[np.ndarray] = []
    try:
        while True:
            success, frame = capture.read()
            if not success or frame is None or frame.size == 0:
                break

            # 若需要將影片從原始色彩空間轉換成另一種色彩空間，則在讀取幀後執行轉換。
            if args.icolor_space != args.ocolor_space:
                if args.icolor_space == "bgr" and args.ocolor_space == "yuv":
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
                elif args.icolor_space == "yuv" and args.ocolor_space == "bgr":
                    frame = cv2.cvtColor(frame, cv2.COLOR_YUV2BGR)
                else:
                    raise ValueError(f"invalid color space conversion: {args.icolor_space} to {args.ocolor_space}")

            # 若指定使用單一通道，則複製第一個 channel 並擴展成 3 通道，方便後續統一處理。
            if first_channel:
                frame = frame[:, :, 0].copy()
                frame = cv2.merge([frame, frame, frame])

            batch.append(frame)
            if len(batch) >= batch_size:
                yield batch
                batch = []
    finally:
        capture.release()

    if batch:
        yield batch


# 將一個 chunk（多張影格）送進 CLIP，得到每個 crop mode 的特徵表示。
# 這裡取每張影格的特徵向量平均值，作為該 chunk 的代表性特徵。
def encode_chunk_features(
    clip_model: torch.nn.Module,
    device: torch.device,
    frames: np.ndarray,
    crop_mode: int,
) -> np.ndarray:
    batch = _prepare_chunk_tensor(frames, device)
    batch = _apply_crop(batch, crop_mode)
    batch = _normalize_batch(batch, device)

    with torch.no_grad():
        features = clip_model.encode_image(batch).float().cpu().numpy()

    return features.mean(axis=0).astype(np.float32)


# 依據原始影片路徑與 crop mode 建立對應的輸出檔名。
# 例如：原始路徑 a/b/video.mp4 + crop_mode=3 會輸出 a/b/video__3.npy
# 這樣可以讓每個不同裁切視角的特徵分開存成獨立檔案。
def build_output_path(output_root: Path, source_line: str, crop_mode: int) -> Path:
    source_path = Path(source_line)
    if source_path.is_absolute():
        relative_path = Path(source_path.parent.name) / source_path.name
    else:
        relative_path = source_path

    base_path = output_root / relative_path.with_suffix("")
    return base_path.parent / f"{base_path.name}__{crop_mode}.npy"


# 處理單一影片：逐段抽取特徵、依各 crop mode 保存成 .npy 檔案。
# 若目標檔案已存在，則直接跳過，避免重複運算。
def process_video(
    video_path: Path,
    output_root: Path,
    clip_model: torch.nn.Module,
    chunk_size: int,
    batch_size: int,
    device: torch.device,
    source_line: str,
) -> None:
    output_paths = {crop_mode: build_output_path(output_root, source_line, crop_mode) for crop_mode in CROP_MODES}
    if all(output_path.exists() for output_path in output_paths.values()):
        print(f"[skip] {video_path} already exists")
        return

    crop_outputs: dict[int, list[np.ndarray]] = {crop_mode: [] for crop_mode in CROP_MODES}
    pending_frames: list[np.ndarray] = []
    has_frames = False

    for frame_batch in iter_video_batches(video_path, batch_size):
        has_frames = True
        pending_frames.extend(frame_batch)

        while len(pending_frames) >= chunk_size:
            chunk = np.stack(pending_frames[:chunk_size], axis=0)
            pending_frames = pending_frames[chunk_size:]

            for crop_mode in CROP_MODES:
                crop_outputs[crop_mode].append(encode_chunk_features(clip_model, device, chunk, crop_mode))

    if not has_frames:
        raise RuntimeError(f"empty video: {video_path}")

    if pending_frames:
        chunk = np.stack(pending_frames, axis=0)
        for crop_mode in CROP_MODES:
            crop_outputs[crop_mode].append(encode_chunk_features(clip_model, device, chunk, crop_mode))

    for crop_mode in CROP_MODES:
        output_path = output_paths[crop_mode]
        if output_path.exists():
            print(f"[skip] {output_path} already exists")
            continue

        feature_array = np.stack(crop_outputs[crop_mode], axis=0).astype(np.float32)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, feature_array)


# 主流程：讀取清單檔、載入 CLIP 模型、逐部影片處理並輸出特徵檔。
def main(input_path: str, output_path: str, chunk_size: int = 16, batch_size: int = 10) -> None:
    input_path = Path(input_path).expanduser().resolve()
    output_root = Path(output_path).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    manifest_dir = input_path.parent
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_model, _ = clip.load(CLIP_MODEL_NAME, device=device)
    clip_model.eval()

    with input_path.open("r", encoding="utf-8") as handle:
        lines = [line.strip() for line in handle if line.strip()]

    for line in tqdm(lines, desc="preprocess", unit="video"):
        raw_path = Path(line)
        video_path = raw_path if raw_path.is_absolute() else (manifest_dir / raw_path)
        video_path = video_path.expanduser().resolve()

        try:
            process_video(video_path, output_root, clip_model, chunk_size, batch_size, device, line)
        except Exception as error:
            print(f"[skip] {line}: {error}")


if __name__ == "__main__":
    # 命令列參數：輸入清單、輸出目錄、chunk 大小與 batch 大小
    parser = argparse.ArgumentParser(description="VadCLIP preprocessing")
    parser.add_argument("--input_path", required=True, help="txt file with one mp4 path per line")
    parser.add_argument("--output_path", required=True, help="directory to store npy features")
    parser.add_argument("--chunk_size", type=int, default=16, help="number of frames per chunk")
    parser.add_argument("--batch_size", type=int, default=160, help="number of frames per batch")
    parser.add_argument("--icolor_space", choices=["bgr", "yuv"], default="bgr", help="color space of the original video")
    parser.add_argument("--ocolor_space", choices=["bgr", "yuv"], default="bgr", help="color space of before feeding into CLIP model")
    parser.add_argument("--first_channel", action="store_true", help="use first channel only instead of 3 channels")
    args = parser.parse_args()
    main(args.input_path, args.output_path, args.chunk_size, args.batch_size)
