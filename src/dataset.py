"""
Pytorch dataset and DataLoader utilities for PIN inference using
region of interest video tensors (3, T, H, W)
- 3 for RGB channels
- T temporal frames (16, 32, 64)
- H crop height
- W crop width
"""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, get_worker_info

AugmentMode = Literal["none", "standard", "corrupt_flip", "corrupt_reverse"]

def seed_all(seed = 725):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
def _seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    info = get_worker_info()
    if info is not None and hasattr(info.dataset, "rng"):
        info.dataset.rng = np.random.default_rng(worker_seed)
    
def load_manifest(dir: Path, split=None, cond=None) -> list[dict[str, str]]:
    manifest_path = dir / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {manifest_path}")
    
    with manifest_path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    
    # split None by default
    if split is not None:
        rows = [r for r in rows if r["split"] == split]
    if cond is not None:
        rows = [r for r in rows if r["condition"] == cond]
    
    return rows
   
class ROIDataset(Dataset):
    """
    Loads cached tensors (3, 64, 128, 128) uint8 roi_frames from manifest.csv and applies transforms
    
    Returns a dict per clip:
    'roi':        FloatTensor(3, target_frames, image_size, image_size) in [0, 1]
    'target':     LongTensor(4,) digits 0,...,9 ground truth label derivative
    'pin_idx':    LongTensor () scalar in 0,...,9999
    'pin':        str, 4-digit ground truth PIN ex. 2048
    'condition':  str, in_dist | closer_to | two_handed | ... which distribution of the training set the clip is from
    'clip-id':    str
    """
    
    def __init__(self, dir: Path, split="train", condition=None, target_frames=64, image_size=128, augment_mode="none", seed=725):
        self.dir = Path(dir).expanduser() # full path with user
        self.split = split
        self.condition = condition
        self.target_frames = target_frames
        self.image_size = image_size
        self.augment_mode = augment_mode
        self.rng = np.random.default_rng(seed)
        
        self.rows = load_manifest(self.dir, split=split, cond=condition)
        if not self.rows:
            raise ValueError(f"No clips matching split={split}, condition={condition}")
        
    def __len__(self):
        return len(self.rows)
    
    def _temporal_indices(self, raw_len, warp) -> np.ndarray:
        """Pick target frames along range of temporal frames T, optionally applying a mild speed / offset jitter"""
        if not warp:
            return np.linspace(0, max(raw_len - 1, 0), self.target_frames).round().astype(int)
        
        # stretches or compresses time around center
        # speed between 0.90 and 1.10
        speed = float(self.rng.uniform(0.90, 1.10))
        # shifts frames by up to 2.0 in either direction
        shift = float(self.rng.uniform(-2.0, 2.0))
        center = (raw_len - 1) / 2.0 # float division
        tmp = np.linspace(0, max(raw_len - 1, 0), self.target_frames)
        warped = np.clip((tmp - center) * speed + center + shift, 0, raw_len - 1)
        return warped.round().astype(int)
    
    def _apply_consistent_transform(self, roi: torch.Tensor):
        """
        Applies a single spatial transformation across all T frames of a clip
        Input:
        Tensor of shape (3, T, H, W)
        Output:
        Tensor of shape (3, T, image_size, image_size) in range [0,1]
        """
        _, T, _, _ = roi.shape
        
        # randomly zoom in and crop from a range (0.9-1.0x mag) and rotation (+/- 10 degrees)
        scale = float(self.rng.uniform(0.9, 1.0))
        angle = math.radians(float(self.rng.uniform(-10.0, 10.0))) # angle shift in rads
        shift_max = max(0.0, 1.0 - scale)
        tx = float(self.rng.uniform(-shift_max, shift_max))
        ty = float(self.rng.uniform(-shift_max, shift_max))
        
        # build rotation + shift to apply to ALL frames
        # .tensor -> (2,3) matrix
        # .unsqueeze(0) -> (1, 2, 3)
        # .expand(T, -1, -1) -> size-1 out to T frames
        # gives a single (2, 3) matrix for each frame in frames (T, 3, H, W)
        # -> (T, 2, 3)
        cos = math.cos(angle) * scale
        sin = math.sin(angle) * scale
        theta = torch.tensor([[cos, -sin, tx], [sin, cos, ty]], dtype=torch.float32).unsqueeze(0).expand(T, -1, -1)
        
        # theta is an affine matrix
        # affine matrix = matrix transformation combining scaling, rotation, shearing, and shifting
        # keeps straight lines straight and parallel lines parallel
        # F.affine_grid() builds a coordinate lookup grid telling
        # F.grid_sample() where to look in the original frame to fill each pixel in new output
        frames = roi.permute(1, 0, 2, 3) # switches colour layer to second
        grid = F.affine_grid(theta, size=(T, 3, self.image_size, self.image_size))
        frames = F.grid_sample(frames, grid, padding_mode="border") # pad with border instead of 0s
        
        # keep brightness and contrast consistent
        brightness = float(self.rng.uniform(0.85, 1.15))
        contrast = float(self.rng.uniform(0.85, 1.15))
        mean_val = frames.mean(dim=(0, 2, 3), keepdim=True)
        frames = (frames - mean_val) * contrast + mean_val * brightness
        frames = frames.clamp(0.0, 1.0) # prevent out of reasonable bounds
        
        return frames.permute(1, 0, 2, 3) # swap T and C back
    
    def _resize(self, roi: torch.Tensor):
        """Spatial resize for validation, test and stress spluts"""
        _, T, H, W = roi.shape
        
        if H == self.image_size and W == self.image_size:
            return roi # no resize
        
        frames = roi.permute(1, 0, 2, 3)
        frames = F.interpolate(frames, size=(self.image_size, self.image_size), mode="bilinear")
        return frames.permute(1, 0, 2, 3)

    def __getitem__(self, idx) -> dict[str, torch.Tensor | str]:
        row = self.rows[idx]
        pin_str = row["pin"]
        digits = torch.tensor([int(c) for c in pin_str], dtype=torch.long)
        pin_idx = torch.tensor(int(pin_str), dtype=torch.long)
        
        with np.load(self.dir / row["npz_path"]) as data: # load tensors
            raw_roi = data["roi_frames"] # shape (3, T Raw, H, W) type uint8
            
        raw_len = raw_roi.shape[1]
        use_warp = self.augment_mode in ("standard", "corrupt_flip", "corrupt_reverse")
        t_idx = self._temporal_indices(raw_len, use_warp) # a 1D numpy array! index of each frame in order
        # with warp, stretched indices like [0, 0, 0, 1, 2, ..., 63] need to be accounted for
        roi = torch.from_numpy(raw_roi[:, t_idx].astype(np.float32) / 255.0) # normalize down to [0, 1]
        
        if self.augment_mode == "none":
            roi = self._resize(roi)
        elif self.augment_mode == "standard":
            roi = self._apply_consistent_transform(roi)
        elif self.augment_mode == "corrupt_flip":
            # perform ABLATION - removal or corruption of a component
            # a horizontal flip breaks left-right keypad understanding
            roi = self._apply_consistent_transform(roi).flip(dims=[-1]) # -1 = width W
        elif self.augment_mode == "corrupt_reverse":
            # reversing the timeline inverts sequence of digits in pin
            roi = self._apply_consistent_transform(roi).flip(dims=[1]) # 1 = frames at time T
        else:
            raise ValueError(f"Unknown augment_mode: {self.augment_mode}")
        
        return {
            "roi": roi,
            "target": digits,
            "pin_idx": pin_idx,
            "pin": pin_str,
            "condition": row["condition"],
            "clip_id": row["clip_id"]
        }
        
# batch yielding
@dataclass
class DataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    stress_loader: DataLoader
    def __iter__(self): return iter((self.train_loader, self.val_loader, self.test_loader, self.stress_loader))
    
def build_dataloaders(dir: Path, batch_size=8, target_frames=64, image_size=128, train_augment:AugmentMode="standard", num_workers=0, seed=725):
    """Create train, val, test, stress DataLoaders for roi_frames"""
    path = Path(dir).expanduser()
    pin_mem = torch.cuda.is_available() # pinned memory allocated for pytorch device
    
    train_dataset = ROIDataset(path, split="train", target_frames=target_frames, image_size=image_size, augment_mode=train_augment, seed=seed)
    val_dataset = ROIDataset(path, split="val", target_frames=target_frames, image_size=image_size, augment_mode="none", seed=seed)
    stress_dataset = ROIDataset(path, split="stress_test", target_frames=target_frames, image_size=image_size, augment_mode="none", seed=seed)
    test_dataset = ROIDataset(path, split="test", target_frames=target_frames, image_size=image_size, augment_mode="none", seed=seed)
    
    gen = torch.Generator()
    gen.manual_seed(seed)
    
    train_dataloader = DataLoader(
        train_dataset, batch_size=batch_size, num_workers=num_workers, 
        pin_memory=pin_mem, generator=gen, worker_init_fn=_seed_worker, shuffle=True)
    
    kwargs = dict(batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_mem)
    
    return DataBundle(
        train_loader=train_dataloader,
        val_loader=DataLoader(val_dataset, **kwargs),
        test_loader=DataLoader(test_dataset, **kwargs),
        stress_loader=DataLoader(stress_dataset, **kwargs)
    )
    
if __name__ == "__main__":
    seed_all(725)
    repo_data = Path(__file__).resolve().parents[1] / "data"
    loaders = build_dataloaders(repo_data)
    
    batch = next(iter(loaders.train_loader))
    print(f"Train batches : {len(loaders.train_loader)} ({len(loaders.train_loader.dataset)} clips)")
    print(f"Val clips     : {len(loaders.val_loader.dataset)}")
    print(f"Test clips    : {len(loaders.test_loader.dataset)}")
    print(f"Stress clips  : {len(loaders.stress_loader.dataset)}")
    print(f"ROI tensor    : {tuple(batch['roi'].shape)} {batch['roi'].dtype}")
    print(f"Value range   : [{batch['roi'].min():.3f}, {batch['roi'].max():.3f}]")
    print(f"Targets       : {tuple(batch['target'].shape)} | sample PINs={batch['pin'][:4]}")