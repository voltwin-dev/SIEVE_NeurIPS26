import numpy as np
import torch
import h5py
import os
from xformers.ops.fmha.attn_bias import BlockDiagonalMask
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


def apply_multivector_simple_mask(mv, s, mv_mask):
    num_nodes = mv.shape[0]
    mv_masked = mv_mask.expand(num_nodes, -1, -1)
    s_masked = s


    return mv_masked, s_masked


