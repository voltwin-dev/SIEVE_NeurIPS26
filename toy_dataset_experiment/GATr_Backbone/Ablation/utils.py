import numpy as np
import torch
import h5py
import os
from xformers.ops.fmha.attn_bias import BlockDiagonalMask
from torch_scatter import scatter_mean
from torch import nn
from torch_geometric.data import Data
from gatr.interface import embed_point, embed_oriented_plane, extract_point


def encode_to_PGA(graph_data):
    """
    Encodes a single PyG `Data` object into PGA multivectors + scalars.
    
    NOTE: Boundary conditions are included as scalars, but this creates an issue
    during pooling where BC values get averaged. This is problematic because BC
    represents discrete constraints, not continuous features.
    TODO: Consider alternative approaches for BC handling during pooling.

    Returned shapes match the *m*v-shape that `Tokeniser.construct_reference_multivector`
    was written for:

        multivector : (V, 1, 16)   #   V = #nodes * batch_size
        scalar      : (V, 2)       #   BC included as scalars
    ---------------------------------------------------------------------
    """

    # ------------------------------------------------------------------ #
    # 1.  Split raw node attributes
    # ------------------------------------------------------------------ #
    pos  = graph_data.x[:, :3]        # (V,3)

    scalar   = graph_data.bc              # (V,1)  – boundary conditions as scalars

    # ------------------------------------------------------------------ #
    # 2.  Embed into PGA basis blades
    # ------------------------------------------------------------------ #
    pos_PGA  = embed_point(pos)                               # (V,16) trivector

    multivector = pos_PGA                # (V,16)

    # keep only a single "channel" dimension – the model reads `C=1`
    multivector = multivector.unsqueeze(1)                    # (V,1,16)

    # ------------------------------------------------------------------ #
    # 3.  Return multivector and BC as scalars (with pooling caveat)
    # ------------------------------------------------------------------ #
    return multivector, scalar          # (V,1,16), (V,1)


def extract_from_PGA(multivector, scalar, base_graph):
    """
    Takes the multivector and returns is back to the graph data form

    Note that the output multivectors from a neural network no longer hold any actual physical meaning
    and therefore those variable names should only be considered as temporary placeholders 

    Parameters
    ----------
    inputs: torch.Tensor with shape (objects, 1, 16)
                The multivector to be decoded
            torch.Tensor with shape (objects, 2)
                The scalar to be decoded (BC from network)
            base_graph: torch_geometric.data.Data
                The base graph data that contains edge information, ground truth

    returns
    -------
    graph_data: torch_geometric.data.Data
        The graph data
    """

    # Remove the channel and batch_size dimensions
    if multivector.dim() == 4:          # (1, N, 1, 16)
        multivector = multivector.squeeze(0).squeeze(1)     # → (N, 16)
        scalar      = scalar.squeeze(0)                     # → (N, S)
    else:                               # already (N, 1, 16)
        multivector = multivector.squeeze(1)                # → (N, 16)
        # scalar is (N, S) already

    # Extract the data from the multivector
    pos = extract_point(multivector) # Extract the position from the trivector, (objects, 3)

    #bc is the scalar
    bc = scalar 

    x = pos # (objects, 3)

    # Create result graph - preserve batch structure if it exists
    if hasattr(base_graph, 'batch'):
        # For batched graphs, create a new Batch object with the same structure
        result_graph = base_graph.__class__(x = x, bc = bc, edge_index = base_graph.edge_index, batch = base_graph.batch)
    else:
        # Single graph
        result_graph = Data(x = x, bc = bc, edge_index = base_graph.edge_index)

    return result_graph


def create_multivector_spherical_mask(mv, s, graph):
    """
    The spherical mask used in SIEVE
    Given a the position(x) of a grpah or pointcloud it creates a multivector token by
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

    # OPTIONAL: Add noise to the scale (radius)
    radius =torch.ones_like(pos_centered_norm)
    # radius_noise = torch.randn(pos_centered_norm.shape, device=pos.device) * 0.2
    # radius = radius + radius_noise
    pos_normalized = radius * pos_centered_normalized + center_per_point
    
    # Create mask tokens
    mv_mask_token = embed_point(pos_normalized) 

    # OPTIONAL: add the tangent plane information to the mask
    # mv_mask_token = mv_mask_token + embed_oriented_plane(pos_centered_normalized, pos_normalized)
    
    mv_masked = mv_mask_token.unsqueeze(1)
    # Scalar features remain unchanged
    s_masked = s
    
    return mv_masked, s_masked


def get_attn_mask(target_batch: torch.Tensor, source_batch=None):
    """
    Create attention mask for batched graphs using BlockDiagonalMask.
    
    Parameters:
    -----------
    target_batch : torch.Tensor
        Batch indices for target sequences
    source_batch : torch.Tensor, optional
        Batch indices for source sequences (if None, uses target_batch)
        
    Returns:
    --------
    attn_mask : BlockDiagonalMask or None
        Attention mask for batched attention
    """
    if target_batch is None:
        attn_mask = None
    else:
        # Ensure batch tensors are on the correct device
        # BlockDiagonalMask is device-agnostic but bincount requires correct device
        if source_batch is not None:
            source_batch = source_batch.to(target_batch.device)
        
        q_seqlen = torch.bincount(target_batch).tolist()
        kv_seqlen = torch.bincount(source_batch).tolist() if source_batch is not None else None

        attn_mask = BlockDiagonalMask.from_seqlens(
            q_seqlen=q_seqlen,
            kv_seqlen=kv_seqlen,
            device = target_batch.device
        )
        attn_mask = attn_mask.to(target_batch.device)

    return attn_mask


def create_neighbor_masked_attention(pos, batch, mask_ratio=0.3, include_self=True):
    """
    Create attention mask for decoder that:
    1. Blocks attention between different graphs (batch mask)
    2. Blocks attention to the nearest k% neighbors within each graph
    
    This makes the self-supervised task harder by preventing the decoder
    from simply averaging over nearby points to denoise.
    
    Args:
        pos: Node positions [N, 3]
        batch: Batch indices [N]  
        mask_ratio: Fraction of nearest neighbors to mask (0.3 = 30%)
        include_self: If False, also mask self-attention (the node itself)
    
    Returns:
        Additive attention bias (0 = attend, -inf = block)
    """
    device = pos.device
    N = pos.shape[0]
    
    # 1. Batch mask: only attend within same graph
    same_graph = batch.unsqueeze(0) == batch.unsqueeze(1)  # [N, N]
    
    # 2. Compute pairwise distances
    dist = torch.cdist(pos, pos)  # [N, N]
    # Set cross-graph distances to infinity so they won't be selected as neighbors
    dist = dist.masked_fill(~same_graph, float('inf'))
    
    # 3. Compute how many neighbors to mask for each node
    nodes_per_graph = torch.bincount(batch)
    num_in_graph = nodes_per_graph[batch]  # [N] - size of each node's graph
    
    # k neighbors to mask (at least 1, but less than total neighbors)
    # Use torch.maximum and torch.minimum instead of clamp to handle tensor bounds
    k = (num_in_graph.float() * mask_ratio).long()
    k = torch.maximum(k, torch.ones_like(k))  # min=1
    k = torch.minimum(k, num_in_graph - 1)    # max=num_in_graph-1
    
    max_k = k.max().item()
    
    # 4. Find k-nearest neighbors for all nodes
    _, sorted_idx = torch.sort(dist, dim=1)
    
    # sorted_idx[:, 0] is self (distance 0)
    # sorted_idx[:, 1:max_k+1] are the k nearest neighbors
    start_idx = 0 if not include_self else 1
    nearest = sorted_idx[:, start_idx:max_k + 1]  # [N, max_k] or [N, max_k+1]
    
    # 5. Build mask indicating which positions to block
    if include_self:
        positions = torch.arange(1, max_k + 1, device=device).unsqueeze(0)  # [1, max_k]
    else:
        positions = torch.arange(0, max_k + 1, device=device).unsqueeze(0)  # [1, max_k+1]
    should_mask = positions <= k.unsqueeze(1)  # [N, max_k] or [N, max_k+1]
    
    # 6. Create final boolean mask (True = can attend)
    can_attend = same_graph.clone()
    
    # Block nearest neighbors using advanced indexing
    rows = torch.arange(N, device=device).unsqueeze(1).expand_as(nearest)
    can_attend[rows[should_mask], nearest[should_mask]] = False
    
    # 7. Convert to additive attention bias (0 = attend, -inf = block)
    attn_bias = torch.zeros(N, N, device=device, dtype=pos.dtype)
    attn_bias = attn_bias.masked_fill(~can_attend, float('-inf'))
    
    return attn_bias

def get_decoder_attn_mask(pos, batch, mask_ratio=0.3):
    """
    Wrapper that creates the neighbor-masked attention for the decoder.
    
    Can be used as a drop-in replacement for get_attn_mask in the decoder.
    """
    if batch is None:
        batch = torch.zeros(pos.shape[0], dtype=torch.long, device=pos.device)
    
    return create_neighbor_masked_attention(pos, batch, mask_ratio=mask_ratio)