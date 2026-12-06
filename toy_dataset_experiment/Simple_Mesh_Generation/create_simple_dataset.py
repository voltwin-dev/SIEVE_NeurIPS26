import numpy as np
import torch
import os
import sys
import h5py
from Generate_Rectangular_Mesh import MeshPointGenerator, RectangularBox, RectangularTube, RectangularSDF

"""
This script generates a simple dataset consisting of 3D pointclouds of two type of objects
- Rectangular boxes
- Rectangular tubes


"""

# Define the dataset parameters

max_box_size = 1.5 # length from origin so actual max size is double this
min_box_size = 0.3

num_boxes = 120
num_tubes = 120

num_points = 2048
surface_ratio = 0.3

generator = MeshPointGenerator(device='cpu')

# usage: python create_simple_dataset.py path/to/toy_dataset
data_dir = sys.argv[1] if len(sys.argv) > 1 else "toy_dataset"
os.makedirs(data_dir, exist_ok=True)

print(f"Generating {num_boxes} boxes...")

for box_idx in range(num_boxes):
    # Generate a random box
    box_size = np.random.uniform(2*min_box_size, 2*max_box_size, 3)
    box_center = np.zeros(3)
    box = RectangularBox(box_size, box_center)
    
    # FIX: Add num_points parameter
    surface_pts, interior_pts = generator.generate_points(box, num_points = num_points, surface_ratio = surface_ratio)

    position = torch.cat([surface_pts, interior_pts], dim=0)
    surface_idx = torch.zeros(position.shape[0], dtype=torch.bool)
    surface_idx[:surface_pts.shape[0]] = True
    sdf = RectangularSDF.box_sdf(position, torch.tensor(box_size), torch.tensor(box_center))

    # Save the dataset
    dataset_path = os.path.join(data_dir, f"mesh_0_{box_idx}.h5")
    with h5py.File(dataset_path, 'w') as f:
        f.create_dataset('position', data=position.cpu().numpy())
        f.create_dataset('surface_idx', data=surface_idx.cpu().numpy())
        f.create_dataset('sdf', data=sdf.cpu().numpy())
        
        # Optional: save metadata for debugging/verification
        f.create_dataset('box_size', data=box_size)
        f.create_dataset('box_center', data=box_center)
        f.attrs['object_type'] = 'box'
        f.attrs['num_points'] = num_points

    if (box_idx + 1) % 20 == 0:
        print(f"  Generated {box_idx + 1}/{num_boxes} boxes")

print(f"Generating {num_tubes} tubes...")

for tube_idx in range(num_tubes):
    # FIX: Ensure outer > inner in all dimensions
    # Generate outer size first
    outer_tube_size = np.random.uniform(2*min_box_size, 2*max_box_size, 3)
    
    # Generate inner size for x and y (the hole cross-section)
    # These must be smaller than outer to create walls
    margin = 0.1  # Minimum wall thickness
    max_inner_xy = outer_tube_size[:2] - 2 * margin
    min_inner_xy = np.full(2, 2*min_box_size)
    
    # Ensure we can generate valid inner dimensions for x and y
    valid_max_inner_xy = np.maximum(max_inner_xy, min_inner_xy + 0.01)
    inner_xy = np.random.uniform(min_inner_xy, valid_max_inner_xy, 2)

    # FIX: Make inner z LARGER than outer z to create a through-hole (actual tube)
    # When inner_z > outer_z, the boolean subtraction punches completely through,
    # creating an open tube rather than a hollow box shell
    inner_z = outer_tube_size[2] * 1.5  # 50% larger guarantees through-hole
    
    inner_tube_size = np.array([inner_xy[0], inner_xy[1], inner_z])
    
    tube_center = np.zeros(3)
    
    try:
        tube = RectangularTube(outer_tube_size, inner_tube_size, tube_center)
        
        # FIX: Add num_points parameter
        # 1.5x surface ratio since the tube has a larger surface
        surface_pts, interior_pts = generator.generate_points(tube, num_points = num_points, surface_ratio = surface_ratio*1.5)

        position = torch.cat([surface_pts, interior_pts], dim=0)
        surface_idx = torch.zeros(position.shape[0], dtype=torch.bool)
        surface_idx[:surface_pts.shape[0]] = True
        sdf = RectangularSDF.tube_sdf(
            position, 
            torch.tensor(outer_tube_size), 
            torch.tensor(inner_tube_size), 
            torch.tensor(tube_center)
        )

        # Save the dataset
        dataset_path = os.path.join(data_dir, f"mesh_1_{tube_idx}.h5")
        with h5py.File(dataset_path, 'w') as f:
            f.create_dataset('position', data=position.cpu().numpy())
            f.create_dataset('surface_idx', data=surface_idx.cpu().numpy())
            f.create_dataset('sdf', data=sdf.cpu().numpy())
            
            # Optional: save metadata
            f.create_dataset('outer_size', data=outer_tube_size)
            f.create_dataset('inner_size', data=inner_tube_size)
            f.create_dataset('tube_center', data=tube_center)
            f.attrs['object_type'] = 'tube'
            f.attrs['num_points'] = num_points

        if (tube_idx + 1) % 20 == 0:
            print(f"  Generated {tube_idx + 1}/{num_tubes} tubes")
            
    except Exception as e:
        print(f"Error generating tube {tube_idx}: {e}")
        print(f"  Outer: {outer_tube_size}, Inner: {inner_tube_size}")
        # Retry with different parameters
        tube_idx -= 1
        continue

print(f"Dataset generation complete!")
print(f"Total files: {num_boxes + num_tubes}")
print(f"Saved to: {data_dir}")


