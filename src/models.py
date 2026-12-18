"""
Pretrained backbones and decoder for ConNeXtTiny + BiGRU, R2Plus1DSeq, shared BiGRU + 4-slot attention head and 
global pooling toggle, freeze-unfreeze helpers, internal ImageNet/Kinetics normalization.
An extension features frozen V-JEPA 2 / DINOv3 wrappers.
Every model accepts (B, 3, T, H, W) floats in [0,1] and returns logits of shape (B, 4, 10)
"""
import torch
import torch.nn as nn

class ChannelNormalizer(nn.Module):
    """
    Per-channel normalizing for video tensors of shape (B, 3, T, H, W). Set up as a torch.nn.Module class for
    torch convenience. Essentially a single function, normalization, but math is moved to the GPU.
    """
    def __init__(self, mean, std):
        super().__init__() # nn.Module
        # view = same data, different shape
        # reshape the RGB data into a tensor of same shape as video tensor for easy math
        tensor_mean = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1, 1) 
        tensor_std = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1, 1)
        self.register_buffer("mean", tensor_mean) # buffers -> optimizers ignore them but are automatically moved to device
        self.register_buffer("std", tensor_std)
    
    def forward(self, x): # nn.Module requires this function to be called forward
        return (x - self.mean) / self.std


class PinDecoder(nn.Module):
    """
    Task-specific head that turns raw visuals into backbone of 4-digit PIN predictions
    Expects a sequence of per-timestamp embeddings of shape (B, T, D) and outputs logits of shape (B, 4, 10),
    where the embeddings are provided by some feature-detecting backbone.
    """
    # shrink feature size (D -> H) by projecting embeddings down to a compact working size with normalization and dropout
    # so the head doesnt overfit
    # average across the 64 frames for one summary vector per-clip
    # map to 40 scores, reshaping to (4, 10)
    
    def __init__(self, in_dim, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.proj = nn.Sequential( # builds layers by order given in constructor
            nn.Linear(in_dim, hidden_dim),  # layer 1: learnable compression, learns features
            nn.LayerNorm(hidden_dim),       # layer 2: normalizing layer
            nn.Dropout(dropout),            # layer 3: dropout
        )
        self.head = nn.Linear(hidden_dim, 4*10) # 4 x 10 = (d1, d2, d3, d4) * (0,1,..,9) for each clip in the batch
        # scores 0,9 -> how likely d1 = 0,1,..9
        # ...
        # scores 30, 39 -> how likely d4 = 0,1,...9
    
    def forward(self, x: torch.Tensor):
        # x: (B, T, in_dim)
        x = self.proj(x) # (B, T, in_dim) -> (B, 64, 256)
        pooled = x.mean(dim=1)        # average across timestamps, collapsing time
        logits = self.head(pooled)    # (B, 256) -> (B, 40)
        grid = logits.view(-1, 4, 10) # folds into 4x10 grid, with -1 doing the splitting automatically
        # way better than 10^4 possible PIN probabilities
        return grid
    
    