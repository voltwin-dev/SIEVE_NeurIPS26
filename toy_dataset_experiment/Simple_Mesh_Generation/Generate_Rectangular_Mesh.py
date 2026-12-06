import numpy as np
import torch
import trimesh
from typing import Tuple, Optional, Union
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class RectangularMesh:
    """Base class for rectangular mesh objects."""
    
    def __init__(self, mesh: trimesh.Trimesh):
        self.mesh = mesh
        self.bounds = mesh.bounds  # [[min_x, min_y, min_z], [max_x, max_y, max_z]]
    
    def sample_surface(self, num_points: int) -> np.ndarray:
        """Sample points uniformly on the surface."""
        points, _ = trimesh.sample.sample_surface(self.mesh, num_points)
        return points
    
    def contains(self, points: np.ndarray) -> np.ndarray:
        """Check if points are inside the mesh."""
        return self.mesh.contains(points)
    
    def sample_interior(self, num_points: int, max_attempts: int = 10) -> np.ndarray:
        """Sample points inside the mesh using rejection sampling."""
        interior_points = []
        points_needed = num_points
        
        for attempt in range(max_attempts):
            if points_needed <= 0:
                break
                
            # Sample in bounding box
            min_bounds, max_bounds = self.bounds
            sample_size = min(points_needed * 3, 10000)  # Oversample for efficiency
            
            candidates = np.random.uniform(
                low=min_bounds, 
                high=max_bounds, 
                size=(sample_size, 3)
            )
            
            # Filter points inside the mesh
            inside_mask = self.contains(candidates)
            valid_points = candidates[inside_mask]
            
            if len(valid_points) > 0:
                take_points = min(len(valid_points), points_needed)
                interior_points.append(valid_points[:take_points])
                points_needed -= take_points
        
        if interior_points:
            return np.vstack(interior_points)
        else:
            return np.empty((0, 3))
    
    def visualize(self, show_mesh: bool = True, alpha: float = 0.3):
        """Visualize the mesh."""
        if show_mesh:
            self.mesh.show()

class RectangularBox(RectangularMesh):
    """Solid rectangular box mesh."""
    
    def __init__(self, extents: Tuple[float, float, float], 
                 center: Tuple[float, float, float] = (0, 0, 0)):
        """
        Create a rectangular box.
        
        Args:
            extents: (width, height, depth) of the box
            center: (x, y, z) center position
        """
        self.extents = np.array(extents)
        self.center = np.array(center)
        
        # Create box mesh
        mesh = trimesh.creation.box(extents=extents)
        
        # Move to center if needed
        if not np.allclose(center, 0):
            mesh.apply_translation(center)
        
        super().__init__(mesh)

class RectangularDonut(RectangularMesh):
    """Hollow rectangular box (box-shaped donut)."""
    
    def __init__(self, outer_extents: Tuple[float, float, float],
                 wall_thickness: Union[float, Tuple[float, float, float]],
                 center: Tuple[float, float, float] = (0, 0, 0)):
        """
        Create a hollow rectangular box.
        
        Args:
            outer_extents: (width, height, depth) of outer box
            wall_thickness: Thickness of walls (uniform or per-axis)
            center: (x, y, z) center position
        """
        self.outer_extents = np.array(outer_extents)
        self.center = np.array(center)
        
        # Handle wall thickness
        if isinstance(wall_thickness, (int, float)):
            self.wall_thickness = np.array([wall_thickness] * 3)
        else:
            self.wall_thickness = np.array(wall_thickness)
        
        # Calculate inner extents
        inner_extents = self.outer_extents - 2 * self.wall_thickness
        
        # Ensure inner extents are positive
        if np.any(inner_extents <= 0):
            raise ValueError("Wall thickness too large for given outer extents")
        
        # Create outer and inner boxes
        outer_box = trimesh.creation.box(extents=outer_extents)
        inner_box = trimesh.creation.box(extents=inner_extents)
        
        # Move to center if needed
        if not np.allclose(center, 0):
            outer_box.apply_translation(center)
            inner_box.apply_translation(center)
        
        # Create hollow mesh using boolean difference
        mesh = outer_box.difference(inner_box)
        
        super().__init__(mesh)

class RectangularTube(RectangularMesh):
    """Rectangular tube (donut with rectangular cross-section)."""
    
    def __init__(self, outer_extents: Tuple[float, float, float],
                 inner_extents: Tuple[float, float, float],
                 center: Tuple[float, float, float] = (0, 0, 0)):
        """
        Create a rectangular tube by subtracting inner box from outer box.
        
        Args:
            outer_extents: (width, height, depth) of outer box
            inner_extents: (width, height, depth) of inner box (hole)
            center: (x, y, z) center position
        """
        self.outer_extents = np.array(outer_extents)
        self.inner_extents = np.array(inner_extents)
        self.center = np.array(center)
        
        # Create boxes
        outer_box = trimesh.creation.box(extents=outer_extents)
        inner_box = trimesh.creation.box(extents=inner_extents)
        
        # Move to center if needed
        if not np.allclose(center, 0):
            outer_box.apply_translation(center)
            inner_box.apply_translation(center)
        
        # Create tube mesh
        mesh = outer_box.difference(inner_box)
        
        super().__init__(mesh)

class MeshPointGenerator:
    """Generate points on surface and inside rectangular meshes."""
    
    def __init__(self, device: str = 'cpu'):
        self.device = torch.device(device)
    
    def generate_points(self, mesh_obj: RectangularMesh, num_points: int, 
                       surface_ratio: float = 1/3) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate points on surface and inside the mesh.
        Guarantees exactly num_points total by filling with surface points if needed.
        
        Args:
            mesh_obj: RectangularMesh object
            num_points: Total number of points (guaranteed)
            surface_ratio: Target fraction of points on surface (minimum, may be higher)
            
        Returns:
            Tuple of (surface_points, interior_points) as torch tensors
            Total points = num_points (guaranteed)
        """
        num_surface_target = int(num_points * surface_ratio)
        num_interior_target = num_points - num_surface_target
        
        # First, try to get interior points (this is the unreliable part)
        if num_interior_target > 0:
            interior_points_np = mesh_obj.sample_interior(num_interior_target)
            num_interior_actual = len(interior_points_np)
        else:
            interior_points_np = np.empty((0, 3))
            num_interior_actual = 0
        
        # Calculate how many surface points we need to reach exactly num_points
        num_surface_needed = num_points - num_interior_actual
        
        # Sample surface points (this is reliable - trimesh always gives exact count)
        surface_points_np = mesh_obj.sample_surface(num_surface_needed)
        
        # Convert to tensors
        surface_points = torch.from_numpy(surface_points_np).float().to(self.device)
        interior_points = torch.from_numpy(interior_points_np).float().to(self.device)
        
        return surface_points, interior_points
    
    def visualize_points(self, surface_points: torch.Tensor, interior_points: torch.Tensor,
                        mesh_obj: Optional[RectangularMesh] = None,
                        title: str = "Rectangular Mesh Points", 
                        figsize: Tuple[int, int] = (12, 10),
                        show_wireframe: bool = True):
        """Visualize generated points with optional mesh wireframe."""
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot mesh wireframe if requested
        if show_wireframe and mesh_obj is not None:
            mesh = mesh_obj.mesh
            edges = mesh.edges_unique
            for edge in edges:
                points = mesh.vertices[edge]
                ax.plot3D(*points.T, 'k-', alpha=0.3, linewidth=0.5)
        
        # Plot surface points
        if len(surface_points) > 0:
            surf_np = surface_points.cpu().numpy()
            ax.scatter(surf_np[:, 0], surf_np[:, 1], surf_np[:, 2], 
                      c='red', s=20, alpha=0.8, label=f'Surface ({len(surface_points)} pts)')
        
        # Plot interior points
        if len(interior_points) > 0:
            int_np = interior_points.cpu().numpy()
            ax.scatter(int_np[:, 0], int_np[:, 1], int_np[:, 2], 
                      c='blue', s=10, alpha=0.6, label=f'Interior ({len(interior_points)} pts)')
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(title)
        ax.legend()
        ax.view_init(elev=90, azim=20)
        
        # Set equal aspect ratio
        self._set_equal_aspect(ax)
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def _set_equal_aspect(ax):
        """Set equal aspect ratio for 3D plot."""
        max_range = max(ax.get_xlim3d()[1] - ax.get_xlim3d()[0],
                       ax.get_ylim3d()[1] - ax.get_ylim3d()[0],
                       ax.get_zlim3d()[1] - ax.get_zlim3d()[0]) / 2.0
        
        mid_x = (ax.get_xlim3d()[0] + ax.get_xlim3d()[1]) * 0.5
        mid_y = (ax.get_ylim3d()[0] + ax.get_ylim3d()[1]) * 0.5
        mid_z = (ax.get_zlim3d()[0] + ax.get_zlim3d()[1]) * 0.5
        
        ax.set_xlim3d([mid_x - max_range, mid_x + max_range])
        ax.set_ylim3d([mid_y - max_range, mid_y + max_range])
        ax.set_zlim3d([mid_z - max_range, mid_z + max_range])

class RectangularSDF:
    """Calculate signed distance functions for rectangular meshes."""
    
    @staticmethod
    def box_sdf(points: torch.Tensor, extents: torch.Tensor, 
                center: torch.Tensor = None) -> torch.Tensor:
        """
        Calculate signed distance function for a rectangular box.
        
        Args:
            points: (N, 3) tensor of 3D points
            extents: (3,) tensor of box extents [width, height, depth]
            center: (3,) tensor of box center (default: origin)
            
        Returns:
            (N,) tensor of signed distances (negative inside, positive outside)
        """
        if center is None:
            center = torch.zeros(3, device=points.device, dtype=points.dtype)
        
        # Transform points to box local coordinates
        local_points = points - center.unsqueeze(0)
        
        # Half extents
        half_extents = extents / 2.0
        
        # Distance to each face (positive when outside)
        distances = torch.abs(local_points) - half_extents.unsqueeze(0)
        
        # For points inside the box (all distances negative)
        inside_mask = torch.all(distances <= 0, dim=1)
        
        # For points inside: distance is negative max distance to any face
        inside_distances = torch.max(distances, dim=1)[0]
        
        # For points outside: positive distance using standard box SDF
        outside_distances = torch.norm(torch.clamp(distances, min=0), dim=1) + \
                           torch.clamp(torch.max(distances, dim=1)[0], max=0)
        
        # Combine inside and outside distances
        sdf = torch.where(inside_mask, inside_distances, outside_distances)
        
        return sdf
    
    @staticmethod
    def tube_sdf(points: torch.Tensor, outer_extents: torch.Tensor, 
                 inner_extents: torch.Tensor, center: torch.Tensor = None) -> torch.Tensor:
        """
        Calculate signed distance function for a rectangular tube (hollow box).
        
        Args:
            points: (N, 3) tensor of 3D points
            outer_extents: (3,) tensor of outer box extents
            inner_extents: (3,) tensor of inner box extents
            center: (3,) tensor of box center (default: origin)
            
        Returns:
            (N,) tensor of signed distances (negative inside walls, positive outside)
        """
        if center is None:
            center = torch.zeros(3, device=points.device, dtype=points.dtype)
        
        # SDF to outer box (negative inside outer box)
        outer_sdf = RectangularSDF.box_sdf(points, outer_extents, center)
        
        # SDF to inner box (negative inside inner box)
        inner_sdf = RectangularSDF.box_sdf(points, inner_extents, center)
        
        # For hollow box: we want negative distance only in the wall region
        # Wall region: inside outer box but outside inner box
        # Inside outer box: outer_sdf < 0
        # Outside inner box: inner_sdf > 0
        # Wall region: outer_sdf < 0 AND inner_sdf > 0
        
        # Points in wall region (should have negative SDF)
        in_wall = (outer_sdf < 0) & (inner_sdf > 0)
        
        # Points inside inner cavity (should have positive SDF)
        in_cavity = inner_sdf < 0
        
        # Points completely outside (should have positive SDF)
        outside = outer_sdf > 0
        
        # Calculate final SDF
        sdf = torch.zeros_like(outer_sdf)
        
        # Wall region: negative distance to closest wall
        sdf[in_wall] = -torch.min(torch.abs(outer_sdf[in_wall]), 
                                  torch.abs(inner_sdf[in_wall]))
        
        # Cavity region: positive distance (distance to inner wall)
        sdf[in_cavity] = torch.abs(inner_sdf[in_cavity])
        
        # Outside region: positive distance (distance to outer surface)
        sdf[outside] = outer_sdf[outside]
        
        return sdf
    
    @staticmethod
    def donut_sdf(points: torch.Tensor, outer_extents: torch.Tensor,
                  wall_thickness: Union[float, torch.Tensor], 
                  center: torch.Tensor = None) -> torch.Tensor:
        """
        Calculate SDF for rectangular donut (uniform wall thickness).
        
        Args:
            points: (N, 3) tensor of 3D points
            outer_extents: (3,) tensor of outer box extents
            wall_thickness: float or (3,) tensor of wall thickness
            center: (3,) tensor of box center (default: origin)
            
        Returns:
            (N,) tensor of signed distances
        """
        if isinstance(wall_thickness, (int, float)):
            wall_thickness = torch.full((3,), wall_thickness, 
                                       device=points.device, dtype=points.dtype)
        
        inner_extents = outer_extents - 2 * wall_thickness
        
        return RectangularSDF.tube_sdf(points, outer_extents, inner_extents, center)

# Example usage
if __name__ == "__main__":
    # Create point generator
    generator = MeshPointGenerator(device='cpu')
    
    # Example 1: Simple rectangular box
    print("=== Rectangular Box Example ===")
    box = RectangularBox(extents=(2.0, 1.5, 1.0), center=(0, 0, 0))
    surface_pts, interior_pts = generator.generate_points(box, num_points=1000)
    generator.visualize_points(surface_pts, interior_pts, box, "Rectangular Box Mesh")
    
    # Example 2: Hollow rectangular box (donut)
    print("\n=== Rectangular Donut Example ===")
    donut = RectangularDonut(
        outer_extents=(3.0, 2.0, 1.5), 
        wall_thickness=0.3,
        center=(0, 0, 0)
    )
    surface_pts, interior_pts = generator.generate_points(donut, num_points=1500)
    generator.visualize_points(surface_pts, interior_pts, donut, "Rectangular Donut Mesh")
    
    # Example 3: Rectangular tube with custom inner dimensions
    print("\n=== Rectangular Tube Example ===")
    tube = RectangularTube(
        outer_extents=(2.5, 2.5, 1.0),
        inner_extents=(1.5, 1.5, 1.2),  # Inner box slightly taller
        center=(0, 0, 0)
    )
    surface_pts, interior_pts = generator.generate_points(tube, num_points=1200)
    generator.visualize_points(surface_pts, interior_pts, tube, "Rectangular Tube Mesh")
    
    # Example 4: Non-uniform wall thickness donut
    print("\n=== Non-uniform Wall Thickness Donut ===")
    custom_donut = RectangularDonut(
        outer_extents=(3.0, 2.0, 1.0),
        wall_thickness=(0.2, 0.4, 0.3),  # Different thickness per axis
        center=(1, 0, 0)
    )
    surface_pts, interior_pts = generator.generate_points(
        custom_donut, 
        num_points=1000, 
        surface_ratio=0.4  # 40% surface, 60% interior
    )
    generator.visualize_points(surface_pts, interior_pts, custom_donut, 
                             "Custom Rectangular Donut")
    
    # Example 5: Multiple objects
    print("\n=== Multiple Objects Example ===")
    small_box = RectangularBox(extents=(1.0, 1.0, 0.5), center=(-2, 0, 0))
    small_donut = RectangularDonut(outer_extents=(1.0, 1.0, 0.5), 
                                  wall_thickness=0.15, center=(2, 0, 0))
    
    # Generate points for both
    box_surf, box_int = generator.generate_points(small_box, 500)
    donut_surf, donut_int = generator.generate_points(small_donut, 500)
    
    # Combine and visualize
    all_surface = torch.cat([box_surf, donut_surf], dim=0)
    all_interior = torch.cat([box_int, donut_int], dim=0)
    generator.visualize_points(all_surface, all_interior, None, 
                             "Multiple Rectangular Objects", show_wireframe=False)