from torch_geometric.data import Data

import torch
import torch.nn as nn

from gatr.layers import EquiLinear, GATrBlock, SelfAttentionConfig, MLPConfig
from gatr.utils.tensors import construct_reference_multivector
from .utils import (
    encode_to_PGA,
    extract_from_PGA,
    create_multivector_spherical_mask,
    create_neighbor_masked_attention_batched,
)


class SIEVE_Encoder(nn.Module):
    """
    Implementation of the SIEVE encoder
    """
    def __init__(
        self,
        in_mv_channel : int,
        in_s_channel : int,
        hidden_mv_channel : int,
        hidden_s_channel : int,
        out_mv_channel : int,
        out_s_channel : int,
        n_layers_enc : int,
        n_attn_heads : int,
    ):
        super().__init__()

        self.in_mv_channel = in_mv_channel
        self.in_s_channel = in_s_channel
        self.hidden_mv_channel = hidden_mv_channel
        self.hidden_s_channel = hidden_s_channel
        self.out_mv_channel = out_mv_channel
        self.out_s_channel = out_s_channel
        self.n_layers_enc = n_layers_enc
        self.n_attn_heads = n_attn_heads



        self.encoder = EquiLinear(in_mv_channels=self.in_mv_channel, 
                       out_mv_channels=self.hidden_mv_channel, 
                       in_s_channels=self.in_s_channel, 
                       out_s_channels=self.hidden_s_channel)
        
        self.processor = nn.ModuleList(
            [GATrBlock(
                mv_channels=self.hidden_mv_channel,
                s_channels=self.hidden_s_channel,
                attention=SelfAttentionConfig(
                    in_mv_channels = self.hidden_mv_channel,
                    out_mv_channels = self.hidden_mv_channel,
                    in_s_channels = self.hidden_s_channel,
                    out_s_channels = self.hidden_s_channel,
                    num_heads = self.n_attn_heads,
                    dropout_prob = 0.0,
                ),
                mlp=MLPConfig(
                    mv_channels = self.hidden_mv_channel,
                    s_channels = self.hidden_s_channel,
                    dropout_prob = 0.0,
                ),
                dropout_prob = 0.0
            )
            for _ in range(self.n_layers_enc)]
        )

        self.decoder = EquiLinear(in_mv_channels=self.hidden_mv_channel, 
                       out_mv_channels=self.out_mv_channel, 
                       in_s_channels=self.hidden_s_channel, 
                       out_s_channels=self.out_s_channel)
    
    def forward(self, mv, s, batch_mask):

        mv, s = self.encoder(mv, s)
        reference_mv = construct_reference_multivector('data', mv)

        for processor in self.processor:
            mv, s = processor(mv, scalars = s, reference_mv = reference_mv, attention_mask = batch_mask)
        mv, s = self.decoder(mv, s)
        return mv, s


class SIEVE_Decoder(nn.Module):
    """
    Implementation of the SIEVE decoder
    """
    def __init__(
        self,
        in_mv_channel : int,
        in_s_channel : int,
        hidden_mv_channel : int,
        hidden_s_channel : int,
        out_mv_channel : int,
        out_s_channel : int,
        n_layers_dec : int,
        n_attn_heads : int,
    ):
        super().__init__()

        self.in_mv_channel = in_mv_channel
        self.in_s_channel = in_s_channel
        self.hidden_mv_channel = hidden_mv_channel
        self.hidden_s_channel = hidden_s_channel
        self.out_mv_channel = out_mv_channel
        self.out_s_channel = out_s_channel
        self.n_layers_dec = n_layers_dec
        self.n_attn_heads = n_attn_heads



        self.encoder = EquiLinear(in_mv_channels=self.in_mv_channel, 
                       out_mv_channels=self.hidden_mv_channel, 
                       in_s_channels=self.in_s_channel, 
                       out_s_channels=self.hidden_s_channel)
        
        self.processor = nn.ModuleList(
            [GATrBlock(
                mv_channels=self.hidden_mv_channel,
                s_channels=self.hidden_s_channel,
                attention=SelfAttentionConfig(
                    in_mv_channels = self.hidden_mv_channel,
                    out_mv_channels = self.hidden_mv_channel,
                    in_s_channels = self.hidden_s_channel,
                    out_s_channels = self.hidden_s_channel,
                    num_heads = self.n_attn_heads,
                    dropout_prob = 0.0,
                ),
                mlp=MLPConfig(
                    mv_channels = self.hidden_mv_channel,
                    s_channels = self.hidden_s_channel,
                    dropout_prob = 0.0,
                ),
                dropout_prob = 0.0
            )
            for _ in range(self.n_layers_dec)]
        )

        self.decoder = EquiLinear(in_mv_channels=self.hidden_mv_channel, 
                       out_mv_channels=self.out_mv_channel, 
                       in_s_channels=self.hidden_s_channel, 
                       out_s_channels=self.out_s_channel)
    
    def forward(self, mv, s, batch_mask):

        mv, s = self.encoder(mv, s)

        reference_mv = construct_reference_multivector('data', mv)

        for processor in self.processor:
            mv, s = processor(mv, scalars = s, reference_mv = reference_mv, attention_mask = batch_mask)
        mv, s = self.decoder(mv, s)
        return mv, s



class SIEVE(nn.Module):
    """
    Implementation of the SIEVE model
    """
    def __init__(
        self,
        in_mv_channel : int,
        in_s_channel : int,
        code_mv_channel : int,
        code_s_channel : int,
        out_mv_channel : int,
        out_s_channel : int,
        enc_hidden_mv_channel : int,
        enc_hidden_s_channel : int,
        dec_hidden_mv_channel : int,
        dec_hidden_s_channel : int,
        n_layers_enc : int,
        n_layer_dec : int,
        n_heads_enc : int,
        n_heads_dec : int,
    ):
        super().__init__()

        # Dimensions
        self.in_mv_channel = in_mv_channel
        self.in_s_channel = in_s_channel
        self.code_mv_channel = code_mv_channel
        self.code_s_channel = code_s_channel
        self.out_mv_channel = out_mv_channel
        self.out_s_channel = out_s_channel
        self.enc_hidden_mv_channel = enc_hidden_mv_channel
        self.enc_hidden_s_channel = enc_hidden_s_channel
        self.dec_hidden_mv_channel = dec_hidden_mv_channel
        self.dec_hidden_s_channel = dec_hidden_s_channel
        self.n_layers_enc = n_layers_enc
        self.n_layer_dec = n_layer_dec
        self.n_heads_enc = n_heads_enc
        self.n_heads_dec = n_heads_dec

        self.encoder = SIEVE_Encoder(
            in_mv_channel = self.in_mv_channel,
            in_s_channel = self.in_s_channel,
            out_mv_channel = self.code_mv_channel,
            out_s_channel = self.code_s_channel,
            hidden_mv_channel = self.enc_hidden_mv_channel,
            hidden_s_channel = self.enc_hidden_s_channel,
            n_layers_enc = self.n_layers_enc,
            n_attn_heads = self.n_heads_enc
        )

        self.decoder = SIEVE_Decoder(
            in_mv_channel = self.code_mv_channel,
            in_s_channel = self.code_s_channel,
            out_mv_channel = self.out_mv_channel,
            out_s_channel = self.out_s_channel,
            hidden_mv_channel = self.dec_hidden_mv_channel,
            hidden_s_channel = self.dec_hidden_s_channel,
            n_layers_dec = self.n_layer_dec,
            n_attn_heads = self.n_heads_dec
        )


    def forward(self, graph: Data) -> Data:

        # Add the scalar noise input
        noise = torch.randn(graph.pos.size(0), 1, device=graph.pos.device)
        graph.x = noise

        # Encode to PGA
        mv_input, s_input = encode_to_PGA(graph)

        # ---- Batched layout (equal-size graphs) ----
        # Each graph is its own length-P sequence, so attention uses native
        # torch_sdpa with NO mask (cross-graph separation is structural).
        # This removes xformers from the model -> fixes the bf16 _fMHABackward crash.
        batch = graph.batch if getattr(graph, 'batch', None) is not None else \
            torch.zeros(graph.pos.size(0), dtype=torch.long, device=graph.pos.device)
        counts = torch.bincount(batch)
        B = counts.numel()
        P = int(counts[0])

        # ENCODER (batched, mask=None -> torch_sdpa, bf16-safe)
        mv_in_b = mv_input.reshape(B, P, mv_input.shape[-2], 16)
        s_in_b  = s_input.reshape(B, P, s_input.shape[-1])
        mv_b, s_b = self.encoder(mv_in_b, s_in_b, None)

        # Back to flattened for the spherical mask (uses graph.pos [V, 3])
        mv = mv_b.reshape(B * P, mv_b.shape[-2], 16)
        s  = s_b.reshape(B * P, s_b.shape[-1])

        # Multivector masking (spherical mask)
        mv_masked, s_masked = create_multivector_spherical_mask(mv, s, graph, radius_noise=0.3, position_noise=0.05)

        # ---- Batched decoder path (equal-size graphs) ----
        # Each graph becomes its own length-P sequence, so attention is P x P
        # per graph (never N x N) -> no 2^31 overflow, memory scales linearly.
        batch = graph.batch if getattr(graph, 'batch', None) is not None else \
            torch.zeros(graph.pos.size(0), dtype=torch.long, device=graph.pos.device)
        counts = torch.bincount(batch)
        B = counts.numel()
        P = int(counts[0])

        # [V, C, 16] -> [B, P, C, 16]   (graphs are contiguous, equal-size)
        mv_b = mv_masked.reshape(B, P, mv_masked.shape[-2], 16)
        s_b  = s_masked.reshape(B, P, s_masked.shape[-1])

        # [B, 1, P, P] additive kNN mask (within-graph blocking only)
        decoder_attention_mask = create_neighbor_masked_attention_batched(
            graph.pos, batch, mask_ratio=0.7
        )

        # Decode from the code space (SIEVE_Decoder is unchanged — the 4-D input
        # makes construct_reference_multivector pool per-graph automatically)
        mv_b, s_b = self.decoder(mv_b, s_b, decoder_attention_mask)

        # [B, P, C, 16] -> [V, C, 16]
        mv = mv_b.reshape(B * P, mv_b.shape[-2], 16)
        s  = s_b.reshape(B * P, s_b.shape[-1])

        # Decode to PGA
        output_graph = extract_from_PGA(mv, s, graph)

        return output_graph 




