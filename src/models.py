"""
Pretrained backbones and decoder for ConNeXtTiny + BiGRU, R2Plus1DSeq, shared BiGRU + 4-slot attention head and 
global pooling toggle, freeze-unfreeze helpers, internal ImageNet/Kinetics normalization.
An extension features frozen V-JEPA 2 / DINOv3 wrappers.
Every model accepts (B, 3, T, H, W) floats in [0,1] and returns logits of shape (B, 4, 10)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
from typing import cast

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
    
    def __init__(self, in_dim, hidden_dim=256, dropout=0.2, use_gru=True, pool_mode="attn"):
        """
        Args:
        in_dim:         int
        hidden_dim:     int, 256 default
        dropout:        [0,1] float, 0.2 default
        use_gru:        bool, True default
        pool_mode:      str, "attn" | "mean" for 4-slot attention mechanism or mean pooling
        """
        super().__init__()
        if pool_mode not in {"attn", "mean"}:
            raise ValueError(f"pool_mode must be one of 'attn' or 'mean', received {pool_mode}")
        
        self.use_gru = use_gru
        self.pool_mode = pool_mode
        
        self.proj = nn.Sequential( # builds layers by order given in constructor
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )
        
        if self.use_gru:
            self.gru = nn.GRU(
                input_size=hidden_dim,
                hidden_size=hidden_dim // 2, # # 128 per direction * 2 = 256 total
                num_layers=1,
                batch_first=True,
                bidirectional=True
            )
        
        if self.pool_mode == "attn":
            # learned slot queries + cross-attention. each slot for a pin digit
            # learnable template: (1, 4, hidden_dim) -> expanded to (B, 4, hidden_dim) per batch
            # vectors query the timeline for moments corresponding to their respective digit
            self.slot_queries = nn.Parameter(torch.randn(1, 4, hidden_dim) * 0.02)
            self.attn = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=4,
                dropout=dropout,
                batch_first=True
            )
            self.head = nn.Linear(hidden_dim, 10) # each slot has a number 0->9
        else: # mean pool
            self.head = nn.Linear(hidden_dim, 4*10) # probabilities for each number for each of 4 digits
    
    def forward(self, x: torch.Tensor, return_attn: bool = False):
        # x: (B, T, in_dim)
        B = x.shape[0]
        seq = self.proj(x) # (B, T, in_dim) -> (B, T, hidden_dim)
        
        if self.use_gru:
            seq, _ = self.gru(seq) # ignore second output, h_n final hidden state
        
        if self.pool_mode == "attn":
            queries = self.slot_queries.expand(B, -1, -1)       # (B, 4, hidden_dim) with -1 keeping it the same
            slots, attn_weights = self.attn(queries, seq, seq)  # (B, 4, hidden_dim), (B, 4, T)
            logits = self.head(slots)                           # (B, 4, 10)
            
            if return_attn:
                return logits, attn_weights
            return logits 
        
        # pool_mode == "mean"
        pooled = seq.mean(dim=1)
        logits = self.head(pooled)       # (B, hidden_dim) -> (B, 40)
        logits = logits.view(-1, 4, 10)  # (B, 4, 10)
        
        if return_attn:
            return logits, None
        return logits

class ConvNeXtTinyBiGRU(nn.Module):
    def __init__(self, hidden_dim=256, dropout=0.2, use_gru: bool = True, pool_mode = "attn",):
        super().__init__()
        
        # backbone
        convnext_weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        backbone = convnext_tiny(weights=convnext_weights)
        
        # normalizer
        preset = convnext_weights.transforms()
        self.norm = ChannelNormalizer(preset.mean, preset.std)
        
        self.features = backbone.features
        in_dim = self._build_pool(backbone)
        
        # freeze the backbone and replace head with PIN decoder
        self.features.requires_grad_(False) # loops over self.features.parameters() and sets each requires_grad = False
        self.decoder = PinDecoder(in_dim=in_dim, hidden_dim=hidden_dim, dropout=dropout, use_gru=use_gru, pool_mode=pool_mode)
        
    def _build_pool(self, backbone) -> int:
        """Sets up how feature maps are reduced, returns the per-frame feature size"""
        self.pool = backbone.avgpool
        classifier_head = cast(nn.Linear, backbone.classifier[2]) # need the dimension, but we're dropping the classifying head
        return classifier_head.in_features # gives 768
    
    def _extract(self, frames: torch.Tensor):
        with torch.no_grad():
            pooled = self.pool(self.features(frames)) # pooled: (B*T, 768, 1, 1)
        return pooled.flatten(1) # -> (B*T, 768)
        
    def forward(self, x: torch.Tensor, return_attn: bool = False):
        # x: (B, 3, T, H, W)
        
        # 1. normalize
        x = self.norm(x)
        
        # 2. flatten and unpack the batch
        B, C, T, H, W = x.shape
        frames = x.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W) # -> frames: (B*T, C, H, W)

        # 3. extract features
        features = self._extract(frames)
        
        # 4. restore timeline
        features = features.view(B, T, -1) # -> (B, T, 768)
        
        # 5. decode result
        pin_logits = self.decoder(features, return_attn=return_attn) # -> (B, 4, 10)
        
        return pin_logits


class ConvNeXtSpatialBiGRU(ConvNeXtTinyBiGRU):
    def _build_pool(self, backbone) -> int:
        #self.pool = backbone.avgpool
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(768, 32, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4), # no-op at 128x128, keeps a 4x4 map at other sizes
            nn.Flatten() # 32 * 4 * 4 = 512 for 128x128 inputs
        )
        return 32 * 4 * 4 # 512 (32 channels x 4x4 spatial map for 128x128 inputs)
      
    def set_backbone_trainable(self, mode: str = "last"):
        """mode: 'none' (frozen), 'last' (unfreeze final stage), or 'all'."""
        self.features.requires_grad_(False)
        if mode == "last":
            self.features[-2:].requires_grad_(True)
        elif mode == "all":
            self.features.requires_grad_(True)
        elif mode != "none":
            raise ValueError(f"Unknown mode: {mode!r}")
        
    def _extract(self, frames: torch.Tensor):
        if any(p.requires_grad for p in self.features.parameters()):
            fmap = self.features(frames)
        else:
            with torch.no_grad():
                fmap = self.features(frames) # fmap: (B*T, 768, 4, 4)
                
        return self.spatial_proj(fmap) # -> (B*T, 512)
    
    
    
### training/evaluation helpers

def to_frame_diff(x: torch.Tensor, gain: float = 5.0) -> torch.Tensor:
    # x: (B, 3, T, H, W) in [0, 1]
    diff = torch.zeros_like(x)
    diff[:, :, 1:] = x[:, :, 1:] - x[:, :, :-1]
    # Center around 0.5 and amplify tiny hand/phone shifts
    return (0.5 + diff * gain).clamp(0.0, 1.0)

def topk_pin_hits(logits: torch.Tensor, targets: torch.Tensor, k: int = 10) -> int:
    """
    logits:  (B, 4, 10)
    targets: (B, 4)
    Checks if the true 4-digit PIN is inside the top-k highest-probability combos.
    """
    log_p = F.log_softmax(logits, dim=-1) # (B, 4, 10)
    # score every PIN at once, so each flat index is the PIN itself
    scores = (
        log_p[:, 0, :, None, None, None]
        + log_p[:, 1, None, :, None, None]
        + log_p[:, 2, None, None, :, None]
        + log_p[:, 3, None, None, None, :]
    ).flatten(1) # (B, 10000)
    best = scores.topk(k, dim=1).indices # (B, k)
    place = torch.tensor([1000, 100, 10, 1], device=targets.device)
    true_pin = (targets * place).sum(dim=1, keepdim=True) # (B, 1)
    return (best == true_pin).any(dim=1).sum().item()
