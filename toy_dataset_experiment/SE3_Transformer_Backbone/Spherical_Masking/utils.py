import numpy as np
import torch
import h5py
import os
from torch_scatter import scatter_mean
from torch import nn
from torch_geometric.data import Data


def create_vector_spherical_mask(vector_code, scalar_code, graph):
    """
    The spherical mask used in SIEVE with SE(3) Transformer
    Given a the position(x) of a grpah or pointcloud it creates a vector token by
    1. Calculating the center c = mean(x)
    2. Finding the position from the center x' = x - c
    3. Normalizing the position from the cetner u = x' / ||x'||
    4. Adding the cetner back to the normalized position p = u + c
    This essentially leaves us with a sphere centered at c with radius 1
    and all the points are projected onto the sphere.

    The scalars are left unchanged.
    """
    pos = graph.pos
    
    if hasattr(graph, 'batch'):
        batch = graph.batch
    else:
        batch = torch.zeros(pos.shape[0], dtype=torch.long, device=pos.device)
    
    # Calculate per-graph centers
    centers = scatter_mean(pos, batch, dim=0)  # [num_graphs, 3]
    
    # Expand centers to match each point
    center_per_point = centers[batch]  # [num_points, 3]
    
    # Center and normalize
    pos_centered = pos - center_per_point
    pos_centered_norm = torch.norm(pos_centered, dim=-1, keepdim=True)
    pos_centered_normalized = pos_centered / (pos_centered_norm + 1e-8)

    # OPTIONAL: Add noise to the embedding
    # noise_magnitude = 0.02
    # noise = torch.randn_like(pos_centered_normalized) * noise_magnitude
    # pos_centered_normalized += noise
    
    # Add centers back
    pos_normalized = pos_centered_normalized + center_per_point
    
    # Create mask tokens
    vector_masked = pos_normalized.unsqueeze(1)

    # OPTIONAL: add the tangent plane information to the mask
    # mv_mask_token = mv_mask_token + embed_oriented_plane(pos_centered_normalized, pos_normalized)
    
    # Scalar features remain unchanged
    s_masked = scalar_code
    
    return vector_masked, s_masked

