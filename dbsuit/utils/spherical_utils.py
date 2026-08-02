"""
Spherical geometry utilities for cortical surface processing.

This module contains functions for working with icosahedral meshes
and spherical coordinate systems used in cortical surface analysis.
"""

import numpy as np
from typing import Tuple

try:
    from sphericalunet.utils.utils import Get_neighs_order, Get_upconv_index
except ModuleNotFoundError:
    import sys
    import warnings
    warnings.warn("SphericalUNet package not found. Some functions may not work properly.")
    # Fallback implementations
    def Get_neighs_order():
        return {}
    def Get_upconv_index():
        return {}
    




def ico_order_to_neigh_order(ico_order: int) -> np.ndarray:
    """
    Get neighborhood order for spherical convolution.
    
    Args:
        ico_order: Icosahedron order
        
    Returns:
        Neighborhood indices for convolution
    """
    neigh_orders = Get_neighs_order()
    return neigh_orders[7 - ico_order]


def ico_order_to_upconv_indices(ico_order: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get upconvolution indices for spherical upsampling.
    
    Args:
        ico_order: Icosahedron order
        
    Returns:
        Tuple of (top_indices, down_indices) for upconvolution
    """
    upconv_indices = Get_upconv_index()
    start_idx = 12 - 2 * ico_order
    return upconv_indices[start_idx:start_idx + 2]




