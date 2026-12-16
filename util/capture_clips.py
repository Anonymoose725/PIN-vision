#!/usr/bin/env python3
"""
Interactive webcam capture tool for back-of-phone 4-digit PIN video collection
Records fixed-duration clips to a fast local SSD staging folder with on-screen
PIN prompts, progress HUD, and single-key redo support
"""

import argparse
import random
import time
from pathlib import Path
import cv2
import numpy as np


def generate_balanced_pins(count: int, seed: int = 725) -> list[str]:
    """Generate 4-digit PINs balanced across digits 0-9 with deliberate edge cases."""
    rng = random.Random(seed)
    pins: list[str] = []

    # include deliberate edge cases: repeated digits, rows, columns, diagonals
    edge_cases = [
        "0000", "1111", "2222", "5555", "8888", "9999", # repeats
        "1122", "3344", "7788", "9900", "1212", "4545", # repeats
        "1234", "4567", "7890", "2580", "0852", "1590", "3570", "1937", # diagonals
    ]
    for p in edge_cases:
        if len(pins) < count:
            pins.append(p)

    # fill remaining slots using stratified digit pools so every digit appears evenly
    digits = [str(d) for d in range(10)]
    pool: list[str] = []
    while len(pins) < count:
        if len(pool) < 4:
            block = digits * 4
            rng.shuffle(block)
            pool.extend(block)
        pin = "".join(pool[:4])
        pool = pool[4:]
        pins.append(pin)

    rng.shuffle(pins)
    return pins[:count]


def load_or_create_pins(pins_path: Path, count: int, seed: int) -> list[str]:
    if pins_path.exists():
        pins = [line.strip() for line in pins_path.read_text().splitlines() if line.strip()]
        assert all(len(p) == 4 and p.isdigit() for p in pins), f"Invalid PIN format in {pins_path}"
        return pins
    pins_path.parent.mkdir(parents=True, exist_ok=True)
    pins = generate_balanced_pins(count, seed=seed)
    pins_path.write_text("\n".join(pins) + "\n")
    print(f"[INFO] Generated {len(pins)} balanced PINs at {pins_path}")
    return pins


def find_resume_index(out_dir: Path, total: int) -> int:
    """Resume at the first clip index not yet saved in out_dir."""
    existing = set()
    for p in out_dir.glob("clip_*_*.*"):
        parts = p.stem.split("_")
        if len(parts) >= 3 and parts[1].isdigit():
            existing.add(int(parts[1]))
    for idx in range(total):
        if idx not in existing:
            return idx
    return total


def open_tested_writer(tmp_path: Path, fps: float, frame_size: tuple[int, int]):
    """
    Probe codecs in preference order and verify frames actually write to disk.
    Falls back cleanly across Linux, Windows, and macOS OpenCV builds.
    """
    candidates = [
        ("avc1", ".mp4"),
        ("mp4v", ".mp4"),
        ("MJPG", ".avi"),
    ]
    test_frame = np.zeros((frame_size[1], frame_size[0], 3), dtype=np.uint8)
    for codec, ext in candidates:
        probe_path = tmp_path.with_suffix(ext)
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(probe_path), fourcc, fps, frame_size)
        if writer.isOpened():
            writer.write(test_frame)
            writer.release()
            if probe_path.exists() and probe_path.stat().st_size > 0:
                probe_path.unlink(missing_ok=True)
                real_writer = cv2.VideoWriter(str(probe_path), fourcc, fps, frame_size)
                return real_writer, probe_path, ext
        else:
            writer.release()
        probe_path.unlink(missing_ok=True)
    raise RuntimeError("No working OpenCV VideoWriter codec found (tried avc1, mp4v, MJPG).")


def draw_hud(
    frame: np.ndarray,
    idx: int,
    total: int,
    pin: str,
    split_tag: str,
    recording: bool,
    rec_progress: float,
    status_msg: str,
) -> np.ndarray:
    canvas = frame.copy()
    h, w, _ = canvas.shape

    # Subtle framing guide box in center for consistent rear-of-phone placement
    gw, gh = int(w * 0.42), int(h * 0.62)
    gx1, gy1 = (w - gw) // 2, int(h * 0.24)
    guide_color = (0, 0, 255) if recording else (180, 220, 180)
    cv2.rectangle(canvas, (gx1, gy1), (gx1 + gw, gy1 + gh), guide_color, 2)

    # Top HUD banner
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 125), (20, 20, 25), -1)
    cv2.addWeighted(overlay, 0.82, canvas, 0.18, 0, canvas)

    # left: Progress & split info
    cv2.putText(
        canvas,
        f"Clip {idx + 1:04d} / {total:04d}  [{split_tag}]",
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        status_msg,
        (20, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (120, 235, 160) if not recording else (100, 140, 255),
        2,
        cv2.LINE_AA,
    )

    # right: Large target PIN prompt
    spaced_pin = " ".join(pin)
    cv2.putText(
        canvas,
        f"PIN: {spaced_pin}",
        (w - 390, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.75,
        (0, 230, 255) if not recording else (80, 80, 255),
        4,
        cv2.LINE_AA,
    )

    # recording progress bar along bottom of HUD
    if recording:
        bar_w = int(w * min(max(rec_progress, 0.0), 1.0))
        cv2.rectangle(canvas, (0, 117), (bar_w, 125), (0, 0, 255), -1)

    return canvas


def main():
    parser = argparse.ArgumentParser(description="Webcam PIN clip collector")
    parser.add_argument("--staging-dir", type=Path, default=Path.home() / "misc" / "PIN-vision",)
    parser.add_argument("--num-clips", type=int, default=200)
    parser.add_argument("--split-tag", type=str, default="in_dist", help="e.g. in_dist or shift_test")
    parser.add_argument("--cam", type=int, default=0, help="Webcam device index")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--duration", type=float, default=3.0, help="Clip length in seconds")
    parser.add_argument("--seed", type=int, default=725)
    args = parser.parse_args()

    staging_dir = args.staging_dir.expanduser()
    raw_dir = staging_dir / "raw_videos" / args.split_tag
    raw_dir.mkdir(parents=True, exist_ok=True)
    pins_path = staging_dir / f"pins_{args.split_tag}.txt"

    pins = load_or_create_pins(pins_path, args.num_clips, args.seed)
    idx = find_resume_index(raw_dir, len(pins))
    target_frames = int(round(args.fps * args.duration))

    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.cam}")

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Camera opened at {actual_w}x{actual_h} | Target: {target_frames} frames @ {args.fps} fps")
    print("[CONTROLS] [SPACE] Record  |  [R] Redo Previous  |  [S] Skip  |  [Q] Quit")

    status_msg = "READY - Press [SPACE] to record"
    win_name = "PIN Capture"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    while idx < len(pins):
        ok, frame = cap.read()
        if not ok:
            continue

        pin = pins[idx]
        hud = draw_hud(frame, idx, len(pins), pin, args.split_tag, False, 0.0, status_msg)
        cv2.imshow(win_name, hud)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):  # Q or ESC
            break
        elif key == ord("r") and idx > 0:
            idx -= 1
            for old in raw_dir.glob(f"clip_{idx:04d}_*.*"):
                old.unlink(missing_ok=True)
            status_msg = f"REDOING clip {idx + 1:04d} - Press [SPACE]"
        elif key == ord("s"):
            idx += 1
            status_msg = "SKIPPED - Press [SPACE] to record"
        elif key == ord(" "):
            tmp_base = raw_dir / f".tmp_clip_{idx:04d}"
            writer, tmp_file, ext = open_tested_writer(tmp_base, float(args.fps), (actual_w, actual_h))
            final_file = raw_dir / f"clip_{idx:04d}_{pin}{ext}"

            frames_written = 0
            t_start = time.perf_counter()
            while frames_written < target_frames:
                ok_rec, rec_frame = cap.read()
                if not ok_rec:
                    continue
                writer.write(rec_frame)
                frames_written += 1

                progress = frames_written / target_frames
                rec_hud = draw_hud(
                    rec_frame,
                    idx,
                    len(pins),
                    pin,
                    args.split_tag,
                    True,
                    progress,
                    f"RECORDING ({frames_written}/{target_frames}) - Enter PIN now!",
                )
                cv2.imshow(win_name, rec_hud)
                cv2.waitKey(1)

            writer.release()
            elapsed = time.perf_counter() - t_start
            tmp_file.replace(final_file)  # atomic rename once fully closed

            status_msg = f"SAVED {final_file.name} ({elapsed:.2f}s) | [SPACE] Next | [R] Redo"
            idx += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"[DONE] Saved clips in {raw_dir}")


if __name__ == "__main__":
    main()
