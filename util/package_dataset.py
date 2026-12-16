#!/usr/bin/env python3
"""
Packages the PIN-vision dataset into a compressed .tar.gz archive inside dist/
along with a SHA-256 checksum for safe transfer over Samba or archival backup.
"""

import argparse
import hashlib
import tarfile
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def should_exclude(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
    name = Path(tarinfo.name).name
    if name in {".DS_Store", "__pycache__"} or name.startswith("._"):
        return None
    return tarinfo


def package_dataset(data_dir: Path, out_dir: Path, mode: str) -> Path:
    manifest = data_dir / "manifest.csv"
    processed_dir = data_dir / "processed_npz"
    raw_dir = data_dir / "raw_videos"

    assert manifest.exists(), f"Missing {manifest}. Run prepare_dataset.py first."
    assert processed_dir.exists(), f"Missing {processed_dir}. Run prepare_dataset.py first."
    if mode == "full":
        assert raw_dir.exists(), f"Missing {raw_dir}."

    out_dir.mkdir(parents=True, exist_ok=True)
    archive_path = out_dir / f"pin_vision_dataset_{mode}.tar.gz"

    items_to_pack: list[Path] = [manifest, processed_dir]
    items_to_pack.extend(sorted(data_dir.glob("pins_*.txt")))
    if mode == "full":
        items_to_pack.append(raw_dir)

    print(f"[INFO] Creating {archive_path} (mode={mode})...")
    with tarfile.open(archive_path, "w:gz") as tar:
        for item in items_to_pack:
            arcname = str(Path("data") / item.name)
            tar.add(item, arcname=arcname, filter=should_exclude)

    digest = sha256_file(archive_path)
    checksum_path = archive_path.with_suffix(archive_path.suffix + ".sha256")
    checksum_path.write_text(f"{digest}  {archive_path.name}\n")

    size_mb = archive_path.stat().st_size / (1024 * 1024)
    print(f"[DONE] Archive : {archive_path} ({size_mb:.1f} MB)")
    print(f"[DONE] Checksum: {checksum_path} ({digest[:16]}...)")
    return archive_path


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Package PIN-vision dataset archive")
    parser.add_argument("--data-dir", type=Path, default=repo_root / "data")
    parser.add_argument("--out-dir", type=Path, default=repo_root / "dist")
    parser.add_argument(
        "--mode",
        choices=["processed", "full"],
        default="processed",
        help="'processed' packs .npz + manifest + pins; 'full' also includes raw_videos/",
    )
    args = parser.parse_args()

    package_dataset(args.data_dir.expanduser(), args.out_dir.expanduser(), args.mode)
