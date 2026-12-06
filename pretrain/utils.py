
import numpy as np
import torch
import json
import os
from pathlib import Path
from torch_scatter import scatter_mean
from torch import nn
from torch_geometric.data import Data, Dataset
from gatr.interface import (
    embed_point,
    embed_pluecker_ray,
    embed_oriented_plane,
    extract_point,
    extract_oriented_plane,
)


# ============================================================================ #
#  Spherical Harmonics utilities (using scipy)
# ============================================================================ #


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
    pos  = graph_data.pos        # (V,3)
    scalar = graph_data.x        # (V,1)  

    # ------------------------------------------------------------------ #
    # 2.  Embed into PGA basis blades
    # ------------------------------------------------------------------ #
    pos_PGA  = embed_point(pos)                               # (V,16) trivector
    # curv_PGA = embed_pluecker_ray(
    #                torch.cat([curv, torch.linalg.cross(pos, curv)],  # (V,6)
    #                          dim=1))                          # bivector
    # norm_PGA = embed_oriented_plane(norm, pos)                # (V,16) vector

    multivector = pos_PGA                # (V,16)

    # keep only a single "channel" dimension – the model reads `C=1`
    multivector = multivector.unsqueeze(1)                    # (V,1,16)

    # ------------------------------------------------------------------ #
    # 3.  Return multivector and BC as scalars (with pooling caveat)
    # ------------------------------------------------------------------ #
    return multivector, scalar            # (V,1,16), (V,1)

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

    # Extract the data from the multivector and scalar
    pos = extract_point(multivector) # Extract the position from the trivector, (objects, 3)
    norm = extract_oriented_plane(multivector) # Extract the normal from the multivector (objects, 3)
    curvature = scalar # (objects, 2)

    # Create result graph - preserve batch structure if it exists
    if hasattr(base_graph, 'batch'):
        # For batched graphs, create a new Batch object with the same structure
        result_graph = base_graph.__class__(pos = pos, curv = curvature, norm = norm,y = base_graph.y, edge_index = base_graph.edge_index, batch = base_graph.batch)
    else:
        # Single graph
        result_graph = Data(pos = pos, curv = curvature, norm = norm, y = base_graph.y, edge_index = base_graph.edge_index)

    return result_graph


class OpenShapeDataset(Dataset):
    """
    OpenShape pretraining corpus, aggregated across 4 sources:
      3D-FUTURE, ABO, Objaverse, ShapeNet
    Reads the 4096-point FPS clouds written by precompute_fps.py (used by multi_gpu_train.py).
    """

    def __init__(self, root, index_cache_path=None, sources=None, transform=None, num_points=None):
        self.index_cache_path = Path(
            index_cache_path or Path(root) / "openshape_index.json"
        )
        self.sources = sources or ["3D-FUTURE", "ABO", "Objaverse", "ShapeNet"]
        self.num_points = num_points
        super().__init__(root, transform=transform)
        # Set Path AFTER super().__init__ — PyG overwrites self.root with the string
        self.root = Path(root)

        self.index = self._load_or_build_index()
        per_source = {}
        for e in self.index:
            per_source[e["source"]] = per_source.get(e["source"], 0) + 1
        print(f"OpenShapeDataset: {len(self.index)} total")
        for k, v in sorted(per_source.items()):
            print(f"  {k}: {v}")

    def _load_or_build_index(self):
        if self.index_cache_path.exists():
            print(f"Loading cached index from {self.index_cache_path}")
            with open(self.index_cache_path) as f:
                return json.load(f)

        print(f"Building index under {self.root} (one-time, ~minutes)...")
        index = []
        for source in self.sources:
            sdir = self.root / source
            if not sdir.exists():
                print(f"  [warn] {sdir} missing, skipping")
                continue
            before = len(index)
            for p in sdir.rglob("*.npy"):
                index.append({
                    "path": str(p.relative_to(self.root)),
                    "source": source,
                })
            print(f"  {source}: {len(index) - before} files")

        os.makedirs(self.index_cache_path.parent, exist_ok=True)
        with open(self.index_cache_path, "w") as f:
            json.dump(index, f)
        print(f"Cached index to {self.index_cache_path}")
        return index

    @property
    def raw_file_names(self): return []
    @property
    def processed_file_names(self): return []
    def download(self): pass
    def process(self): pass

    def len(self):
        return len(self.index)

    def get(self, idx):
        entry = self.index[idx]
        # Precomputed compact float16 array (4096, 3) — no pickle, fast load
        xyz = np.load(self.root / entry["path"]).astype(np.float32)

        # Random subsample to num_points -> per-epoch sampling variety, ~free
        N = xyz.shape[0]
        if self.num_points is not None and N > self.num_points:
            sel = np.random.choice(N, self.num_points, replace=False)
            xyz = xyz[sel]

        # Normalize to unit sphere (same convention as before)
        center = xyz.mean(axis=0, keepdims=True)
        xyz = xyz - center
        scale = np.linalg.norm(xyz, axis=1).max() + 1e-8
        xyz = xyz / scale

        data = Data(pos=torch.from_numpy(xyz))
        data.synset_id = entry["source"]
        return data

class InMemoryCloudDataset(torch.utils.data.Dataset):
    """Whole dataset held as one fp16 tensor in RAM; __getitem__ is pure indexing."""
    def __init__(self, packed_path):
        arr = np.load(packed_path)                 # loads ~21.5 GB into RAM, once
        self.data = torch.from_numpy(arr)          # shares the buffer, no copy
    def __len__(self):
        return self.data.shape[0]
    def __getitem__(self, i):
        return self.data[i]                        # [4096, 3] fp16, no numpy/PyG work

def create_multivector_spherical_mask(mv, s, graph, radius_noise=0.3, position_noise=0.05):
    """
    The spherical mask used in SIEVE
    Given the position (x) of a graph or point cloud, it creates a multivector token by
    1. Calculating the center c = mean(x)
    2. Finding the position from the center x' = x - c
    3. Normalizing the position from the cetner u = x' / ||x'||
    4. Adding the cetner back to the normalized position p = u + c
    This essentially leaves us with a sphere centered at c with radius 1
    and all the points are projected onto the sphere.
    The projected points are embedded as trivectors and the tangent plane for each point
    is embedded as a vector as well.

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
    noise_magnitude = position_noise
    noise = torch.randn_like(pos_centered_normalized) * noise_magnitude
    pos_centered_normalized += noise
    
    # OPTIONAL: Add noise to the scale (radius)
    radius = torch.ones_like(pos_centered_norm)
    radius_noise_magnitude = radius_noise
    radius_noise = torch.randn(pos_centered_norm.shape, device=pos.device) * radius_noise_magnitude
    radius = radius + radius_noise
    pos_normalized = radius * pos_centered_normalized + center_per_point
    
    # Create mask tokens
    mv_mask_token = embed_point(pos_normalized) 

    # OPTIONAL: add the tangent plane information to the mask
    # mv_mask_token = mv_mask_token + embed_oriented_plane(pos_centered_normalized, pos_normalized)
    
    mv_masked = mv_mask_token.unsqueeze(1)
    # Scalar features remain unchanged
    s_masked = s
    
    return mv_masked, s_masked


    

def create_neighbor_masked_attention_batched(pos, batch, mask_ratio=0.3, include_self=True):
    """
    Batched decoder kNN mask for EQUAL-SIZE graphs.

    Returns an additive bias of shape [B, 1, P, P] (0 = attend, -inf = block),
    ready to broadcast over attention heads. Cross-graph separation is now
    STRUCTURAL (each graph is its own length-P sequence), so this only encodes
    the within-graph nearest-neighbor blocking — no N^2 anywhere.

    Neighbors are ranked by distance with an argsort tie-break; each point keeps
    itself when include_self=True. All graphs are processed in parallel.
    """
    device = pos.device
    counts = torch.bincount(batch)
    B = counts.numel()
    P = int(counts[0])
    assert torch.all(counts == P), \
        f"Batched decoder attention requires equal-size graphs, got sizes {counts.tolist()}"

    pos_b = pos.reshape(B, P, 3)
    d = torch.cdist(pos_b, pos_b)                 # [B, P, P], per-graph only
    sorted_idx = torch.argsort(d, dim=2)          # ascending; col 0 = self (dist 0)

    k = int(P * mask_ratio)
    k = max(1, min(k, P - 1))

    if include_self:
        nearest = sorted_idx[:, :, 1:k + 1]       # k nearest, excluding self
    else:
        nearest = sorted_idx[:, :, 0:k + 1]       # self + k nearest

    can_attend = torch.ones(B, P, P, dtype=torch.bool, device=device)
    b_idx = torch.arange(B, device=device).view(B, 1, 1).expand_as(nearest)
    r_idx = torch.arange(P, device=device).view(1, P, 1).expand_as(nearest)
    can_attend[b_idx, r_idx, nearest] = False

    attn_bias = torch.zeros(B, P, P, device=device, dtype=pos.dtype)
    attn_bias = attn_bias.masked_fill(~can_attend, float('-inf'))
    return attn_bias.unsqueeze(1)                 # [B, 1, P, P]


