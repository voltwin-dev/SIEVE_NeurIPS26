"""SIEVE + RNA surface segmentation (DiffusionNet, DeltaNet, PointNet++ heads).

Built on shape-nets (https://github.com/Inria-Asclepios/shape-nets), which provides the
segmentation networks and the RNA surface segmentation benchmark (260 classes). Each head
receives frozen SIEVE features as (part of) its per-point input. The heads themselves are
unchanged apart from their input width.

Place this file, `downstream/sieve_features.py` and `pretrain/gatr/` next to the shape-nets
training script of the head you run (`experiments/segmentation/{diffnet,deltaconv,pointnet}/`).
Normalize positions as in the `preprocess` entry of config_<head>.yaml, then build each model with
the input width below and feed it the matching input:

    sieve = load_sieve_encoder("pretrain_weights/pretrained_SIEVE_encoder_weight.pt", device)

    # DiffusionNet: one mesh at a time, all vertices
    model = DiffusionNet(C_in=DIFFUSIONNET_IN, C_out=260, C_width=128, N_block=4, ...)
    x = diffusionnet_input(sieve, verts)                      # verts [V, 3]

    # DeltaNet / PointNet++: batches of B clouds, each FPS-sampled to N = 2048 points
    model = DeltaNetSegmentation(in_channels=DELTANET_IN, num_classes=260, ...)
    batch.x = deltanet_input(sieve, batch.pos, batch_size)    # batch.pos [B * N, 3]
    model = PointNetSegmentation(in_channels=POINTNET2_IN, n_classes=260)
    batch.x = pointnet2_input(sieve, batch.pos, batch_size)

Hyperparameters for each head are in config_<head>.yaml.
"""
import torch

from sieve_features import compute_sieve_features, load_sieve_encoder, SIEVE_DIM  # noqa: F401

DIFFUSIONNET_IN = 3 + SIEVE_DIM   # xyz + SIEVE
DELTANET_IN = 3 + SIEVE_DIM       # xyz + SIEVE
POINTNET2_IN = SIEVE_DIM          # SIEVE only (PointNet++ gets xyz through batch.pos)


def diffusionnet_input(sieve_encoder, verts):
    """verts: [V, 3] vertices of one mesh -> [V, 3 + SIEVE_DIM]."""
    return torch.cat([verts, compute_sieve_features(sieve_encoder, verts)], dim=-1)


def _batched_sieve(sieve_encoder, pos, batch_size):
    """pos: [B * N, 3] from a PyG batch of equal-size clouds -> [B * N, SIEVE_DIM]."""
    clouds = pos.view(batch_size, -1, 3)
    return compute_sieve_features(sieve_encoder, clouds).reshape(-1, SIEVE_DIM)


def deltanet_input(sieve_encoder, pos, batch_size):
    """pos: [B * N, 3] -> [B * N, 3 + SIEVE_DIM]."""
    return torch.cat([pos, _batched_sieve(sieve_encoder, pos, batch_size)], dim=-1)


def pointnet2_input(sieve_encoder, pos, batch_size):
    """pos: [B * N, 3] -> [B * N, SIEVE_DIM]."""
    return _batched_sieve(sieve_encoder, pos, batch_size)
