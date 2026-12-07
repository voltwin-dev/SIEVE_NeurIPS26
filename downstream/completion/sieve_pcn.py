"""SIEVE + PCN: point cloud completion on the PCN dataset.

Built on PCN-PyTorch (https://github.com/qinglew/PCN-PyTorch). The only change to PCN is that
its first 1x1 conv takes xyz + frozen SIEVE features (3 + 32 channels) instead of xyz. The rest
of the network, the losses and the evaluation are unchanged.

Place this file, `downstream/sieve_features.py` and `pretrain/gatr/` in the PCN-PyTorch root.
Then, in its training / test scripts:

    sieve = load_sieve_encoder("pretrain_weights/pretrained_SIEVE_encoder_weight.pt", device)
    model = widen_first_conv(PCN(num_dense=16384, latent_dim=1024, grid_size=4)).to(device)
    coarse, fine = model(pcn_input(sieve, partial))   # instead of model(partial)

Hyperparameters are in config.yaml.
"""
import torch
import torch.nn as nn

from sieve_features import compute_sieve_features, load_sieve_encoder, SIEVE_DIM  # noqa: F401


def widen_first_conv(pcn, extra_channels=SIEVE_DIM):
    """Make PCN's first 1x1 conv accept xyz + SIEVE features. Call before moving the model to the device."""
    old = pcn.first_conv[0]
    pcn.first_conv[0] = nn.Conv1d(old.in_channels + extra_channels, old.out_channels, kernel_size=1)
    return pcn


def pcn_input(sieve_encoder, partial):
    """partial: [B, N, 3] partial point clouds -> [B, N, 3 + SIEVE_DIM] PCN input."""
    return torch.cat([partial, compute_sieve_features(sieve_encoder, partial)], dim=-1)
