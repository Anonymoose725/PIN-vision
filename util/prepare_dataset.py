#!/usr/bin/env python3
"""
Preprocesses raw rear-of-phone PIN videos across all condition folders into cached
.npz tensors (hand kinematics + 128x128 hand ROI crops) and writes manifest.csv.
Uses the modern MediaPipe Tasks HandLandmarker API.
"""

import argparse
import csv
import urllib.request
from pathlib import Path
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


def ensure_hand_model(model_path: Path) -> Path:
    """Download the official MediaPipe HandLandmarker bundle if not already cached."""
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] Downloading hand_landmarker.task to {model_path} ...")
        urllib.request.urlretrieve(HAND_MODEL_URL, model_path)
    return model_path


def load_pin_manifest(pins_file: Path) -> dict[int, str]:
    """Optional cross-check map {clip_idx: pin} from pins_<condition>.txt."""
    if not pins_file.exists():
        return {}
    lines = [ln.strip() for ln in pins_file.read_text().splitlines() if ln.strip()]
    return {i: pin for i, pin in enumerate(lines)}


def interpolate_missing(seq: np.ndarray) -> np.ndarray:
    """Linearly interpolate frames where MediaPipe hand tracking dropped out."""
    valid = np.abs(seq).sum(axis=(1, 2)) > 0
    if not valid.any():
        return seq
    idx = np.arange(len(seq))
    for lm in range(seq.shape[1]):
        for coord in range(seq.shape[2]):
            seq[:, lm, coord] = np.interp(idx, idx[valid], seq[valid, lm, coord])
    return seq


def resample_indices(num_frames: int, target_frames: int) -> np.ndarray:
    return np.linspace(0, max(num_frames - 1, 0), target_frames).round().astype(int)


def process_clip(
    video_path: Path,
    landmarker_options: vision.HandLandmarkerOptions,
    target_frames: int = 64,
    roi_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or np.isnan(fps) or fps <= 0:
        fps = 30.0

    frames, landmarks_list = [], []
    frame_idx = 0
    prev_ts = -1

    # Fresh HandLandmarker per clip resets temporal tracking cleanly across videos
    with vision.HandLandmarker.create_from_options(landmarker_options) as detector:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms = max(prev_ts + 1, int(round(frame_idx * 1000.0 / fps)))
            prev_ts = timestamp_ms
            frame_idx += 1

            res = detector.detect_for_video(mp_image, timestamp_ms)
            lm_arr = np.zeros((21, 3), dtype=np.float32)
            if res.hand_landmarks:
                for i, lm in enumerate(res.hand_landmarks[0]):
                    lm_arr[i] = [lm.x, lm.y, lm.z]

            frames.append(rgb)
            landmarks_list.append(lm_arr)
    cap.release()

    if not frames:
        raise RuntimeError(f"Empty or unreadable video: {video_path}")

    orig_len = len(frames)
    raw_seq = np.stack(landmarks_list, axis=0)  # (T_raw, 21, 3)
    valid_mask = np.abs(raw_seq).sum(axis=(1, 2)) > 0
    valid_ratio = float(valid_mask.mean())

    lm_seq = interpolate_missing(raw_seq.copy())

    # Wrist-relative coordinates (landmark 0) + finite-difference velocity & acceleration
    rel_pos = lm_seq - lm_seq[:, 0:1, :]
    vel = np.gradient(rel_pos, axis=0)
    acc = np.gradient(vel, axis=0)
    kinematics = np.concatenate([rel_pos, vel, acc], axis=-1).reshape(orig_len, -1)  # (T_raw, 189)

    # Stabilized square ROI around the detected hand trajectory
    h, w, _ = frames[0].shape
    valid_pts = lm_seq[valid_mask]
    if len(valid_pts) > 0:
        cx = int(np.median(valid_pts[:, :, 0]) * w)
        cy = int(np.median(valid_pts[:, :, 1]) * h)
        span = int(max(np.ptp(valid_pts[:, :, 0]) * w, np.ptp(valid_pts[:, :, 1]) * h) * 1.6)
        half = max(span // 2, 96)
    else:
        cx, cy, half = w // 2, h // 2, min(w, h) // 3

    x1, x2 = max(0, cx - half), min(w, cx + half)
    y1, y2 = max(0, cy - half), min(h, cy + half)

    idx = resample_indices(orig_len, target_frames)
    sampled_kin = kinematics[idx].astype(np.float32)  # (T, 189)
    sampled_roi = np.stack(
        [cv2.resize(frames[i][y1:y2, x1:x2], (roi_size, roi_size)) for i in idx],
        axis=0,
    )  # (T, H, W, 3)
    sampled_roi = np.transpose(sampled_roi, (3, 0, 1, 2)).astype(np.uint8)  # (C, T, H, W)
    return sampled_kin, sampled_roi, orig_len, valid_ratio


def build_dataset(
    data_dir: Path,
    model_path: Path,
    target_frames: int = 64,
    roi_size: int = 128,
    seed: int = 725,
):
    model_path = ensure_hand_model(model_path)
    raw_root = data_dir / "raw_videos"
    cache_root = data_dir / "processed_npz"
    manifest_path = data_dir / "manifest.csv"
    cache_root.mkdir(parents=True, exist_ok=True)

    condition_dirs = sorted([d for d in raw_root.iterdir() if d.is_dir()])
    assert any(d.name == "in_dist" for d in condition_dirs), f"Missing 'in_dist' folder in {raw_root}"

    # Deterministic 70 / 15 / 15 split for in_dist clips
    in_dist_videos = sorted([p for p in (raw_root / "in_dist").iterdir() if p.suffix.lower() in VIDEO_EXTS])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(in_dist_videos))
    n_train = int(0.70 * len(in_dist_videos))
    n_val = int(0.15 * len(in_dist_videos))
    in_dist_splits = {}
    for rank, i in enumerate(perm):
        in_dist_splits[i] = "train" if rank < n_train else ("val" if rank < n_train + n_val else "test")

    landmarker_options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    rows = []
    for cond_dir in condition_dirs:
        condition = cond_dir.name
        pin_check = load_pin_manifest(data_dir / f"pins_{condition}.txt")
        videos = sorted([p for p in cond_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS])

        out_cond_dir = cache_root / condition
        out_cond_dir.mkdir(parents=True, exist_ok=True)

        print(f"[INFO] Processing {condition}: {len(videos)} clips")
        for i, vid in enumerate(videos):
            parts = vid.stem.split("_")
            clip_idx = int(parts[1])
            pin = parts[2]
            assert len(pin) == 4 and pin.isdigit(), f"Unexpected filename format: {vid.name}"
            if clip_idx in pin_check:
                assert pin == pin_check[clip_idx], f"PIN mismatch on {vid.name}: file={pin}, txt={pin_check[clip_idx]}"

            split = in_dist_splits[i] if condition == "in_dist" else "stress_test"
            clip_id = f"{condition}_{clip_idx:04d}"
            kin, roi, orig_len, valid_ratio = process_clip(
                vid, landmarker_options, target_frames=target_frames, roi_size=roi_size
            )

            npz_path = out_cond_dir / f"{clip_id}.npz"
            np.savez_compressed(npz_path, keypoints=kin, roi_frames=roi)
            rows.append([
                clip_id,
                condition,
                split,
                pin,
                orig_len,
                f"{valid_ratio:.3f}",
                str(npz_path.relative_to(data_dir)),
            ])

    with manifest_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip_id", "condition", "split", "pin", "orig_frames", "valid_track_ratio", "npz_path"])
        writer.writerows(rows)

    print(f"[DONE] Wrote {len(rows)} entries to {manifest_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess PIN video dataset")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / "misc" / "PIN-vision" / "PIN-videos",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(__file__).resolve().parent / "hand_landmarker.task",
    )
    parser.add_argument("--target-frames", type=int, default=64)
    parser.add_argument("--roi-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=725)
    args = parser.parse_args()

    build_dataset(
        args.data_dir.expanduser(),
        args.model_path.expanduser(),
        args.target_frames,
        args.roi_size,
        args.seed,
    )
