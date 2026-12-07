import torch
from torch_scatter import scatter_mean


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


def gaussian_noise_vector_mask(vector_code, scalar_code, graph):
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
    pos_mask = torch.bmm(rot_per_point, ellipsoid_points.unsqueeze(-1)).squeeze(-1)
    pos_mask = pos_mask + centers[batch]
    
    vector_masked = pos_mask.unsqueeze(1)
    s_masked = scalar_code
    
    return vector_masked, s_masked


def apply_vector_simple_mask(vector_code, scalar_code, mask_token_vector):
    num_nodes = vector_code.shape[0]
    vector_masked = mask_token_vector.expand(num_nodes, -1, -1)
    scalar_masked = scalar_code

    return vector_masked, scalar_masked
