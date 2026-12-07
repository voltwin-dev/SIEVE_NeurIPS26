"""Per-point SIEVE features for downstream tasks.

Copy this file and `pretrain/gatr/` into the root of a downstream codebase, then:

    from sieve_features import load_sieve_encoder, compute_sieve_features, SIEVE_DIM

    encoder = load_sieve_encoder("pretrain_weights/pretrained_SIEVE_encoder_weight.pt", device="cuda")
    feats = compute_sieve_features(encoder, points)          # points [B, N, 3] -> feats [B, N, SIEVE_DIM]
    model_input = torch.cat([points, feats], dim=-1)         # [B, N, 3 + SIEVE_DIM]

The encoder is frozen; only the downstream model is trained.

Input scale: SIEVE was pretrained on clouds centered at the origin and scaled to the unit sphere
(see `pretrain/dataset/pack_fps.py`). Its features are invariant to rotation and translation but not to
scale, so feed it clouds at roughly that scale. ModelNet40 (DCP) and PCN clouds already are. For
RNA, SIEVE sees the positions after each head's own normalization (the `preprocess` entry of
`downstream/rna_segmentation/config_*.yaml`).
"""
import torch
import torch.nn as nn

from gatr.interface import embed_point
from gatr.layers import EquiLinear, GATrBlock, SelfAttentionConfig, MLPConfig

# Architecture of the paper's checkpoint (pretrained_SIEVE_encoder_weight.pt)
SIEVE_CONFIG = dict(
    in_mv_channel=1,
    in_s_channel=1,
    hidden_mv_channel=16,
    hidden_s_channel=64,
    out_mv_channel=1,
    out_s_channel=32,
    n_layers_enc=9,
    n_attn_heads=4,
)
SIEVE_DIM = SIEVE_CONFIG["out_s_channel"]


class SIEVEEncoder(nn.Module):
    """SIEVE encoder: GATr blocks over the PGA embedding of each point."""

    def __init__(self, in_mv_channel, in_s_channel, hidden_mv_channel, hidden_s_channel,
                 out_mv_channel, out_s_channel, n_layers_enc, n_attn_heads):
        super().__init__()

        self.encoder = EquiLinear(
            in_mv_channels=in_mv_channel, out_mv_channels=hidden_mv_channel,
            in_s_channels=in_s_channel, out_s_channels=hidden_s_channel)

        self.processor = nn.ModuleList([
            GATrBlock(
                mv_channels=hidden_mv_channel,
                s_channels=hidden_s_channel,
                attention=SelfAttentionConfig(
                    in_mv_channels=hidden_mv_channel,
                    out_mv_channels=hidden_mv_channel,
                    in_s_channels=hidden_s_channel,
                    out_s_channels=hidden_s_channel,
                    num_heads=n_attn_heads,
                    dropout_prob=0.0),
                mlp=MLPConfig(
                    mv_channels=hidden_mv_channel,
                    s_channels=hidden_s_channel,
                    dropout_prob=0.0),
                dropout_prob=0.0)
            for _ in range(n_layers_enc)])

        self.decoder = EquiLinear(
            in_mv_channels=hidden_mv_channel, out_mv_channels=out_mv_channel,
            in_s_channels=hidden_s_channel, out_s_channels=out_s_channel)

    def forward(self, points, scalars=None):
        """
        Args:
            points:  [B, N, 3] point clouds (each cloud attends only to its own points)
            scalars: [B, N, 1] scalar input. Leave as None: SIEVE was pretrained with
                     Gaussian-noise scalars, so the default is torch.randn.
        Returns:
            mv: [B, N, out_mv_channel, 16] equivariant multivectors
            s:  [B, N, out_s_channel] invariant scalars (the SIEVE features)
        """
        if scalars is None:
            scalars = torch.randn(*points.shape[:-1], 1, device=points.device, dtype=points.dtype)

        mv = embed_point(points).unsqueeze(-2)             # [B, N, 1, 16]
        mv, s = self.encoder(mv, scalars)

        # Reference multivector for the equivariant join: per point, averaged over channels
        reference_mv = mv.mean(dim=-2, keepdim=True)       # [B, N, 1, 16]

        for block in self.processor:
            mv, s = block(mv, scalars=s, reference_mv=reference_mv, attention_mask=None)
        return self.decoder(mv, s)


def load_sieve_encoder(weights_path, device="cuda"):
    """Build the SIEVE encoder, load the pretrained weights and freeze it."""
    encoder = SIEVEEncoder(**SIEVE_CONFIG)
    encoder.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=False))
    for p in encoder.parameters():
        p.requires_grad = False
    return encoder.to(device).eval()


@torch.no_grad()
def compute_sieve_features(encoder, points):
    """[B, N, 3] (or [N, 3]) point clouds -> [B, N, SIEVE_DIM] (or [N, SIEVE_DIM]) SIEVE features."""
    squeeze = points.dim() == 2
    if squeeze:
        points = points.unsqueeze(0)
    _, s = encoder(points)
    return s.squeeze(0) if squeeze else s
