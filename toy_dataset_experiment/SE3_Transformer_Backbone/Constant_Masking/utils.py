import numpy as np
import torch
import h5py
import os
from torch import nn
from torch_geometric.data import Data


def apply_vector_simple_mask(vector_code, scalar_code, mask_token_vector):
    num_nodes = vector_code.shape[0]
    vector_masked = mask_token_vector.expand(num_nodes, -1, -1)
    scalar_masked = scalar_code

    return vector_masked, scalar_masked