import numpy as np
import torch
import h5py
import os
from xformers.ops.fmha.attn_bias import BlockDiagonalMask
from torch_scatter import scatter_mean
from torch import nn
from torch_geometric.data import Data
from gatr.interface import embed_point, extract_point


    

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


def gaussian_noise_multivector_mask(mv, s, graph):
    """
    Creates points uniformly distributed on an ellipsoid surface with semi-axes (2, 1, 0.5).
    The ellipsoid is centered at each point cloud's centroid.
    Orientation is determined by PCA of the original point cloud:
    - Largest variance direction → x-axis (semi-axis 2)
    - Middle variance direction → y-axis (semi-axis 1)  
    - Smallest variance direction → z-axis (semi-axis 0.5)
    """
    pos = graph.x  # [B*N, 3]
    if hasattr(graph, 'batch'):
        batch = graph.batch
    else:
        batch = torch.zeros(pos.shape[0], dtype=torch.long, device=pos.device)
    
    device = pos.device
    num_graphs = batch.max().item() + 1
    
    # Calculate per-graph centers
    centers = scatter_mean(pos, batch, dim=0)  # [num_graphs, 3]
    
    # Center the points
    pos_centered = pos - centers[batch]  # [B*N, 3]
    
    # Compute PCA per graph to get rotation matrices
    rot_matrices = []
    for g in range(num_graphs):
        mask = (batch == g)
        pts = pos_centered[mask]  # [N_g, 3]
        
        # Covariance matrix
        cov = (pts.T @ pts) / (pts.shape[0] - 1)  # [3, 3]
        
        # Eigendecomposition (eigenvalues in ascending order)
        eigenvalues, eigenvectors = torch.linalg.eigh(cov)
        
        # eigh returns ascending order, we want descending (largest variance → x-axis)
        idx = torch.argsort(eigenvalues, descending=True)
        eigenvectors = eigenvectors[:, idx]  # [3, 3], columns are principal directions
        
        # Ensure right-handed coordinate system
        if torch.det(eigenvectors) < 0:
            eigenvectors[:, 2] = -eigenvectors[:, 2]
        
        rot_matrices.append(eigenvectors)
    
    rot_matrices = torch.stack(rot_matrices, dim=0)  # [num_graphs, 3, 3]
    
    # Generate uniform points on unit sphere, then scale to ellipsoid
    # Using spherical coordinates with correct area-preserving sampling
    num_points_per_graph = torch.bincount(batch)
    
    ellipsoid_points = []
    for g in range(num_graphs):
        n_pts = num_points_per_graph[g].item()
        
        # Uniform sampling on unit sphere via normalized Gaussians
        sphere_pts = torch.randn(n_pts, 3, device=device)
        sphere_pts = sphere_pts / torch.norm(sphere_pts, dim=-1, keepdim=True)
        
        # Scale to ellipsoid surface (semi-axes: 2, 1, 0.5)
        scales = torch.tensor([2.0, 1.0, 0.5], device=device)
        ellipsoid_pts = sphere_pts * scales  # [n_pts, 3]
        
        ellipsoid_points.append(ellipsoid_pts)
    
    ellipsoid_points = torch.cat(ellipsoid_points, dim=0)  # [Total_N, 3]
    
    # Rotate ellipsoid points by PCA basis and translate to center
    rot_per_point = rot_matrices[batch]  # [Total_N, 3, 3]
    
    # R @ v for each point: [Total_N, 3, 3] @ [Total_N, 3, 1] -> [Total_N, 3, 1]
    mv_masked_pos = torch.bmm(rot_per_point, ellipsoid_points.unsqueeze(-1)).squeeze(-1)
    mv_masked_pos = mv_masked_pos + centers[batch]
    
    mv_masked = embed_point(mv_masked_pos)
    mv_masked = mv_masked.unsqueeze(1)
    s_masked = s
    
    return mv_masked, s_masked
