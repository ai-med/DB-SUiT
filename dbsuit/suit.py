"""
SUiT for cortical surface processing.

Architecture:
    Encoder: SphericalConv → SphericalPool (topology-preserving downsampling)
    Bottleneck: Transformer blocks (global attention)
    Decoder: SphericalUpconv (topology-preserving upsampling) with skip connections

"""

import torch
import torch.nn as nn
from functools import partial
from typing import Optional, Tuple, Union

# Import spherical operations from DB-SUiT codebase
from .spherical_unet import SphericalConv, SphericalPool, SphericalUpconv, SphericalResnetBlock
from .utils_sit import (
    SinusoidalPosEmb,
    RandomOrLearnedSinusoidalPosEmb,
)


# -----------------------------
# Transformer Components
# -----------------------------

class SurfaceTransformerBlock(nn.Module):
    """
    Transformer block designed for surface features.

    Operates on features of shape [batch, channels, num_vertices].
    Converts to sequence format for attention, then back to surface format.

    Args:
        dim: Feature dimension (channels)
        time_emb_dim: Time embedding dimension (defaults to dim if not specified)
        heads: Number of attention heads
        dim_head: Dimension per attention head
        mlp_ratio: MLP hidden dimension ratio
        dropout: Dropout rate
    """
    def __init__(
        self,
        dim: int,
        time_emb_dim: Optional[int] = None,
        heads: int = 8,
        dim_head: int = 64,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.heads = heads
        time_emb_dim = time_emb_dim or dim

        # Layer norms
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        # Multi-head self-attention
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )

        # MLP
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout),
        )

        # AdaLN modulation for time conditioning
        # Input: time_emb_dim, Output: 6 * dim (shift/scale/gate for attn and mlp)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, 6 * dim)
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, channels, num_vertices] - surface features
            t_emb: [batch, dim] - time embedding

        Returns:
            [batch, channels, num_vertices] - processed features
        """
        b, c, n = x.shape

        # Convert to sequence format: [batch, num_vertices, channels]
        x = x.permute(0, 2, 1)

        # Get modulation parameters
        mod = self.adaLN_modulation(t_emb)
        shift1, scale1, gate1, shift2, scale2, gate2 = mod.chunk(6, dim=-1)

        # Self-attention with AdaLN
        h = self.norm1(x)
        h = h * (1 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + torch.sigmoid(gate1).unsqueeze(1) * attn_out

        # MLP with AdaLN
        h = self.norm2(x)
        h = h * (1 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        x = x + torch.sigmoid(gate2).unsqueeze(1) * self.mlp(h)

        # Convert back to surface format: [batch, channels, num_vertices]
        x = x.permute(0, 2, 1)

        return x




# -----------------------------
# SUiT
# -----------------------------

class SUiT(nn.Module):
    """
    Combines Spherical UNet's topology-preserving operations with
    Transformer's global attention capabilities.

    Args:
        dim: Base feature dimension
        ico_order_in: Input icosahedron order (default: 5 for 10242 vertices)
        dim_mults: Channel multipliers for each scale
        channels: Number of input/output channels
        condition_mode: How to condition on context ('concat' or 'nocond')
        use_bottleneck_transformer: Add transformer at bottleneck
        transformer_depth: Number of transformer blocks at bottleneck
        transformer_heads: Number of attention heads
        transformer_dim_head: Dimension per attention head
    """

    def __init__(
        self,
        dim: int = 128,
        ico_order_in: int = 5,
        dim_mults: Tuple[int, ...] = (1, 2, 4, 8),
        channels: int = 1,
        resnet_block_groups: int = 8,
        condition_mode: str = 'concat',

        # ===== RESNET DEPTH =====
        # Can be int (same for all stages) or tuple (per-stage depths)
        # e.g., num_resnet_blocks=2 or num_resnet_blocks=(3, 2, 2, 1)
        num_resnet_blocks: Union[int, Tuple[int, ...]] = 2,
        use_bottleneck_transformer: bool = True,   

        # Transformer settings
        transformer_depth: int = 4,                # Depth at bottleneck
        transformer_heads: int = 8,
        transformer_dim_head: int = 64,
        transformer_dropout: float = 0.0,

        # Time embedding
        learned_sinusoidal_cond: bool = False,
        random_fourier_features: bool = False,
        learned_sinusoidal_dim: int = 16,
        sinusoidal_pos_emb_theta: float = 10000,

        # ===== FREESURFER FEATURE CONDITIONING =====
        use_fs_feat: bool = False,
        fs_feat_dim: int = 119,
        fs_conditioning_mode: str = 'add', # 'add', 'cross_attn', or 'both'
        fs_num_tokens: int = 4,  # number of tokens for cross-attention mode

        # Surface condition channels (area, curvature, sulcal depth)
        surface_cond_channels: int = 0,

        image_size: int = 10242,
        **kwargs,
    ):
        super().__init__()

        # Store config
        self.channels = channels
        self.condition_mode = condition_mode
        self.ico_order_in = ico_order_in
        self.image_size = image_size
        self.surface_cond_channels = surface_cond_channels

        self.use_bottleneck_transformer = use_bottleneck_transformer

        input_channels = channels * (2 if condition_mode == 'concat' else 1) + surface_cond_channels

        # Build dimension schedule
        dims = [dim, *[dim * m for m in dim_mults]]
        in_out = list(zip(dims[:-1], dims[1:]))
        num_resolutions = len(in_out)

        # Process num_resnet_blocks into per-stage depths
        if isinstance(num_resnet_blocks, int):
            # Same depth for all stages
            resnet_depths = [num_resnet_blocks] * num_resolutions
        else:
            # Per-stage depths
            assert len(num_resnet_blocks) == num_resolutions, \
                f"num_resnet_blocks tuple length ({len(num_resnet_blocks)}) must match num_resolutions ({num_resolutions})"
            resnet_depths = list(num_resnet_blocks)

        self.resnet_depths = resnet_depths

        time_dim = dim * 4

        # Time embedding
        if learned_sinusoidal_cond or random_fourier_features:
            sinu_pos_emb = RandomOrLearnedSinusoidalPosEmb(
                learned_sinusoidal_dim, random_fourier_features
            )
            fourier_dim = learned_sinusoidal_dim + 1
        else:
            sinu_pos_emb = SinusoidalPosEmb(dim, theta=sinusoidal_pos_emb_theta)
            fourier_dim = dim

        self.time_mlp = nn.Sequential(
            sinu_pos_emb,
            nn.Linear(fourier_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        # ===== FREESURFER FEATURE CONDITIONING =====
        self.use_fs_feat = use_fs_feat
        self.fs_conditioning_mode = fs_conditioning_mode if use_fs_feat else None

        if use_fs_feat:
            if fs_conditioning_mode in ('add', 'both'):
                self.fs_add_emb = nn.Sequential(
                    nn.Linear(fs_feat_dim, time_dim),
                    nn.SiLU(),
                    nn.Linear(time_dim, time_dim)
                )
            else:
                self.fs_add_emb = None

            if fs_conditioning_mode in ('cross_attn', 'both'):
                mid_dim = dims[-1]
                self.fs_num_tokens = fs_num_tokens

                self.fs_to_tokens = nn.Sequential(
                    nn.Linear(fs_feat_dim, mid_dim * fs_num_tokens // 2),
                    nn.SiLU(),
                    nn.Linear(mid_dim * fs_num_tokens // 2, mid_dim * fs_num_tokens),
                )

                self.fs_cross_attn = nn.MultiheadAttention(
                    embed_dim=mid_dim,
                    num_heads=transformer_heads,
                    dropout=transformer_dropout,
                    batch_first=True
                )
                self.fs_cross_norm_q = nn.LayerNorm(mid_dim)
                self.fs_cross_norm_kv = nn.LayerNorm(mid_dim)
                # Gate for FS cross-attention influence
                self.fs_cross_gate = nn.Parameter(torch.tensor([2.0]))
            else:
                self.fs_to_tokens = None
                self.fs_cross_attn = None

        self.init_conv = nn.Conv1d(input_channels, dim, kernel_size=1)

        block_class = partial(SphericalResnetBlock, groups=resnet_block_groups)

        # ===== ENCODER =====
        self.downs = nn.ModuleList([])
        self.encoder_transformers = None

        ico_order = ico_order_in
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)
            num_blocks = resnet_depths[ind]

            stage_blocks = nn.ModuleList([
                block_class(dim_in, dim_in, ico_order, time_emb_dim=time_dim)
                for _ in range(num_blocks)
            ])

            downsample = (
                nn.Sequential(
                    SphericalPool(ico_order, 'mean'),
                    nn.Conv1d(dim_in, dim_out, 1)
                ) if not is_last else SphericalConv(dim_in, dim_out, ico_order)
            )

            self.downs.append(nn.ModuleList([stage_blocks, downsample]))

            if not is_last:
                ico_order -= 1

        # ===== BOTTLENECK =====
        mid_dim = dims[-1]
        self.mid_block1 = block_class(mid_dim, mid_dim, ico_order, time_emb_dim=time_dim)

        if use_bottleneck_transformer:
            self.bottleneck_transformer = nn.ModuleList([
                SurfaceTransformerBlock(
                    dim=mid_dim,
                    time_emb_dim=time_dim,
                    heads=transformer_heads,
                    dim_head=transformer_dim_head,
                    dropout=transformer_dropout,
                )
                for _ in range(transformer_depth)
            ])
        else:
            self.bottleneck_transformer = None

        self.mid_block2 = block_class(mid_dim, mid_dim, ico_order, time_emb_dim=time_dim)

        # ===== DECODER =====
        self.ups = nn.ModuleList([])

        reversed_resnet_depths = list(reversed(resnet_depths))

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind == (len(in_out) - 1)
            num_blocks = reversed_resnet_depths[ind]

            stage_blocks = nn.ModuleList([
                block_class(dim_out + dim_in, dim_out, ico_order, time_emb_dim=time_dim)
                for _ in range(num_blocks)
            ])

            upsample = (
                SphericalUpconv(dim_out, dim_in, ico_order)
                if not is_last else SphericalConv(dim_out, dim_in, ico_order)
            )

            self.ups.append(nn.ModuleList([stage_blocks, upsample]))

            if not is_last:
                ico_order += 1

        # ===== OUTPUT =====
        self.final_res_block = block_class(dim * 2, dim, ico_order, time_emb_dim=time_dim)
        self.final_conv = nn.Conv1d(dim, channels, kernel_size=1)

        # Print architecture summary
        self._print_config()

    def _print_config(self):
        """Print configuration summary."""
        print("=" * 60)
        print("SUiT Configuration")
        print("=" * 60)
        print(f"  ResNet blocks per stage: {self.resnet_depths}")
        print(f"  Bottleneck Transformer:  {'ON' if self.use_bottleneck_transformer else 'OFF'}")
        print(f"  Surface Cond Channels:   {self.surface_cond_channels}")
        fs_status = 'OFF' if not self.use_fs_feat else self.fs_conditioning_mode.upper()
        print(f"  FS Feature Conditioning: {fs_status}")
        if self.use_fs_feat and hasattr(self, 'fs_cross_gate') and self.fs_cross_gate is not None:
            init_gate = torch.sigmoid(self.fs_cross_gate).item()
            print(f"  FS Cross-Attn Gate Init: {init_gate:.2f} (raw={self.fs_cross_gate.item():.2f})")
        print("=" * 60)

    def forward(
        self,
        x: torch.Tensor,
        time: torch.Tensor,
        xT: Optional[torch.Tensor] = None,
        tabular_data: Optional[torch.Tensor] = None,
        surface_cond: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: [batch, channels, num_vertices]
            time: [batch]
            xT: [batch, channels, num_vertices]
            surface_cond: [batch, surface_cond_channels, num_vertices] - extra surface conditions (area, curv, sulc)

        Returns:
            [batch, channels, num_vertices] - predicted output
        """
        # Concatenate condition if using concat mode
        if self.condition_mode == 'concat' and xT is not None:
            x = torch.cat((x, xT), dim=1)
        if surface_cond is not None and self.surface_cond_channels > 0:
            x = torch.cat((x, surface_cond), dim=1)

        # Time embedding
        t = self.time_mlp(time)

        # ===== FS FEATURE CONDITIONING (additive mode) =====
        if self.use_fs_feat and tabular_data is not None and self.fs_add_emb is not None:
            fs_emb = self.fs_add_emb(tabular_data)
            t = t + fs_emb

        x = self.init_conv(x)
        r = x.clone()  

        # ===== ENCODER =====
        skip_connections = []

        for idx, (stage_blocks, downsample) in enumerate(self.downs):
            for block in stage_blocks:
                x = block(x, t)
                skip_connections.append(x)

            x = downsample(x)

        # ===== BOTTLENECK =====
        x = self.mid_block1(x, t)

        # ===== FS FEATURE CONDITIONING (cross-attention mode) =====
        # Applied before bottleneck transformer so FS info can guide attention
        if self.use_fs_feat and tabular_data is not None and self.fs_cross_attn is not None:
            b = x.shape[0]

            fs_tokens = self.fs_to_tokens(tabular_data)
            fs_tokens = fs_tokens.view(b, self.fs_num_tokens, -1)

            x_seq = x.permute(0, 2, 1)  # [B, V, C]
            q = self.fs_cross_norm_q(x_seq)
            kv = self.fs_cross_norm_kv(fs_tokens)
            attn_out, _ = self.fs_cross_attn(q, kv, kv)
            # Use sigmoid to bound gate between 0-1
            fs_gate = torch.sigmoid(self.fs_cross_gate)
            x = x + fs_gate * attn_out.permute(0, 2, 1)

        if self.use_bottleneck_transformer:
            for transformer_block in self.bottleneck_transformer:
                x = transformer_block(x, t)

        x = self.mid_block2(x, t)

        # ===== DECODER =====
        for idx, (stage_blocks, upsample) in enumerate(self.ups):
            for block in stage_blocks:
                x = torch.cat((x, skip_connections.pop()), dim=1)
                x = block(x, t)

            x = upsample(x)

        # ===== OUTPUT =====
        x = torch.cat((x, r), dim=1)
        x = self.final_res_block(x, t)
        x = self.final_conv(x)

        return x


# -----------------------------
# Convenience constructors
# -----------------------------

def SUiT_S(ico_order_in=5, **kwargs):
    """Small SUiT """
    return SUiT(
        dim=64,
        dim_mults=(1, 2, 4),
        num_resnet_blocks=2,
        transformer_depth=2,
        transformer_heads=4,
        ico_order_in=ico_order_in,
        use_bottleneck_transformer=True,
        **kwargs,
    )


def SUiT_B(ico_order_in=5, **kwargs):
    """Base SUiT """
    return SUiT(
        dim=128,
        dim_mults=(1, 2, 4, 8),
        num_resnet_blocks=2,
        transformer_depth=4,
        transformer_heads=8,
        ico_order_in=ico_order_in,
        use_bottleneck_transformer=True,
        **kwargs,
    )


def SUiT_L(ico_order_in=5, **kwargs):
    """
    Large SUiT
    """
    return SUiT(
        dim=128,
        dim_mults=(1, 2, 4, 8),
        num_resnet_blocks=(3, 2, 2, 1),
        transformer_depth=6,
        transformer_heads=8,
        ico_order_in=ico_order_in,
        use_bottleneck_transformer=True,
        **kwargs,
    )
