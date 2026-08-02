"""
Spherical UNet architecture for cortical surface processing.

This module implements a U-Net architecture specifically designed for processing
cortical surface data using spherical convolutions and pooling operations.
"""

from einops import rearrange
import torch
import torch.nn as nn
import logging
from typing import Optional, Tuple

from dbsuit.utils.spherical_utils import ico_order_to_neigh_order, ico_order_to_upconv_indices

logger = logging.getLogger(__name__)


def exists(x):
    return x is not None





class SphericalUpconv(nn.Module):
    """
    Transposed convolution layer on icosahedron discretized sphere using 1-ring filter.
    
    This module performs upsampling on spherical meshes by using the connectivity
    information from the icosahedral mesh structure.
    
    Args:
        in_feats: Number of input features
        out_feats: Number of output features
        ico_order: Icosahedron order
    """
    
    def __init__(self, in_feats: int, out_feats: int, ico_order: int):
        super().__init__()
        self.in_feats = in_feats
        self.out_feats = out_feats
        top_idx, down_idx = ico_order_to_upconv_indices(ico_order)
        self.register_buffer('upconv_top_index', torch.from_numpy(top_idx).long())
        self.register_buffer('upconv_down_index', torch.from_numpy(down_idx).long())
        self.weight = nn.Conv1d(in_feats, 7 * out_feats, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply spherical upconvolution.

        Args:
            x: Input tensor of shape (batch, in_feats, n_vertices)

        Returns:
            Upsampled tensor of shape (batch, out_feats, n_vertices * 4 - 6)
        """
        raw_nodes = x.size()[2]
        new_nodes = int(raw_nodes * 4 - 6)
        x = self.weight(x)
        x = x.view(x.shape[0], self.out_feats, raw_nodes * 7)
        x1 = x[:, :, self.upconv_top_index]
        assert x1.size() == torch.Size([x.shape[0], self.out_feats, raw_nodes])
        x2 = x[:, :, self.upconv_down_index].view(x.shape[0], self.out_feats, -1, 2)
        x = torch.cat((x1, torch.mean(x2, 3)), 2)
        assert x.size() == torch.Size([x.shape[0], self.out_feats, new_nodes])
        return x


class SphericalPool(nn.Module):
    """
    Pooling layer on icosahedron discretized sphere using 1-ring filter.
    
    This module performs downsampling on spherical meshes by pooling over
    local neighborhoods defined by the icosahedral mesh connectivity.
    
    Args:
        ico_order: Icosahedron order
        pooling_type: Type of pooling ('mean' or 'max')
    """
    
    def __init__(self, ico_order: int, pooling_type: str = 'mean'):
        super().__init__()
        self.register_buffer('neigh_orders', torch.from_numpy(ico_order_to_neigh_order(ico_order)).long())
        self.pooling_type = pooling_type

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply spherical pooling.

        Args:
            x: Input tensor of shape (batch, features, n_vertices)

        Returns:
            Pooled tensor of shape (batch, features, (n_vertices + 6) // 4)
        """
        batch_num, feat_num, _ = x.shape
        num_nodes = int((x.size()[2] + 6) / 4)
        x = x[:, :, self.neigh_orders[0:num_nodes*7]].view(batch_num, feat_num, num_nodes, 7)

        if self.pooling_type == "mean":
            x = torch.mean(x, 3)
        elif self.pooling_type == "max":
            x, _ = torch.max(x, 3)
            assert x.size() == torch.Size([batch_num, feat_num, num_nodes])
        else:
            raise ValueError(f"Unsupported pooling type: {self.pooling_type}")

        assert x.size() == torch.Size([batch_num, feat_num, num_nodes])
        return x


class SphericalConv(nn.Module):
    """
    Convolutional layer on icosahedron discretized sphere using 1-ring filter.
    
    This module performs convolution on spherical meshes by using the connectivity
    information from the icosahedral mesh structure.
    
    Args:
        in_feats: Number of input features
        out_feats: Number of output features
        ico_order: Icosahedron order
    """
    
    def __init__(self, in_feats: int, out_feats: int, ico_order: int):
        super().__init__()
        self.in_feats = in_feats
        self.out_feats = out_feats
        self.register_buffer('neigh_orders', torch.from_numpy(ico_order_to_neigh_order(ico_order)).long())
        self.weight = nn.Linear(7 * in_feats, out_feats)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply spherical convolution.

        Args:
            x: Input tensor of shape (batch, in_feats, n_vertices)

        Returns:
            Convolved tensor of shape (batch, out_feats, n_vertices)
        """
        mat = x[:, :, self.neigh_orders].view(x.shape[0], x.shape[2], 7 * self.in_feats)
        out_features = self.weight(mat).permute(0, 2, 1)
        return out_features


class SphericalBlock(nn.Module):
    """
    Basic block for spherical convolution with normalization and activation.
    
    Args:
        dim: Input dimension
        dim_out: Output dimension
        ico_order: Icosahedron order
        groups: Number of groups for group normalization
    """
    
    def __init__(self, dim: int, dim_out: int, ico_order: int, groups: int = 32):
        super().__init__()
        self.proj = SphericalConv(dim, dim_out, ico_order)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, scale_shift: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        """
        Apply spherical block.
        
        Args:
            x: Input tensor
            scale_shift: Optional scale and shift parameters for adaptive normalization
            
        Returns:
            Processed tensor
        """
        x = self.proj(x)
        x = self.norm(x)
        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift
        x = self.act(x)
        return x


class SphericalResnetBlock(nn.Module):
    """
    ResNet block for spherical convolution with adaptive time conditioning.
    
    This block applies scale-and-shift conditioning derived from the time embedding
    to each spherical block, following the FiLM-style modulation.
    
    Args:
        dim: Input dimension
        dim_out: Output dimension
        ico_order: Icosahedron order
        time_emb_dim: Time embedding dimension
        groups: Number of groups for group normalization
    """
    
    def __init__(
        self, 
        dim: int, 
        dim_out: int, 
        ico_order: int, 
        *, 
        time_emb_dim: Optional[int] = None,
        groups: int = 32
    ):
        super().__init__()
        self.dim = dim

        # Per-block time conditioning to produce scale and shift (FiLM)
        if exists(time_emb_dim):
            self.time_mlp1 = nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_emb_dim, dim_out * 2)
            )
            self.time_mlp2 = nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_emb_dim, dim_out * 2)
            )
        else:
            self.time_mlp1 = None
            self.time_mlp2 = None

        self.block1 = SphericalBlock(dim, dim_out, ico_order, groups=groups)
        self.block2 = SphericalBlock(dim_out, dim_out, ico_order, groups=groups)
        self.res_conv = nn.Conv1d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(
        self, 
        x: torch.Tensor, 
        time_emb: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Apply ResNet block with time-based scale-shift conditioning.
        
        Args:
            x: Input tensor
            time_emb: Time embedding
            
        Returns:
            Processed tensor
        """
        # FiLM conditioning for block1
        scale_shift1 = None
        if exists(self.time_mlp1) and exists(time_emb):
            temb1 = self.time_mlp1(time_emb)  # (b, 2*dim_out)
            temb1 = rearrange(temb1, 'b c -> b c 1')
            scale_shift1 = temb1.chunk(2, dim=1)
        h = self.block1(x, scale_shift1)

        # FiLM conditioning for block2
        scale_shift2 = None
        if exists(self.time_mlp2) and exists(time_emb):
            temb2 = self.time_mlp2(time_emb)
            temb2 = rearrange(temb2, 'b c -> b c 1')
            scale_shift2 = temb2.chunk(2, dim=1)
        h = self.block2(h, scale_shift2)
        return h + self.res_conv(x)


