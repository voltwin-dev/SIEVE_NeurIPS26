from torch_geometric.data import Data

import torch
import torch.nn as nn

from gatr.layers import EquiLinear, GATrBlock, SelfAttentionConfig, MLPConfig
from gatr.utils.tensors import construct_reference_multivector
from utils import encode_to_PGA, extract_from_PGA, get_attn_mask,  create_multivector_spherical_mask, get_decoder_attn_mask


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
    Implementation of the SIEVE model with GATr
    """
    def __init__(
        self,
        in_mv_channel : int,
        in_s_channel : int,
        code_mv_channel : int,
        code_s_channel : int,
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
        self.out_mv_channel = in_mv_channel
        self.out_s_channel = in_s_channel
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

        # 1) learnable mask‐tokens (one MV and one S token)
        #    we start from a single vector and will repeat it per masked patch
        self.mask_token_mv = nn.Parameter(torch.zeros(1, code_mv_channel, 16))
        self.mask_token_s  = nn.Parameter(torch.zeros(1, code_s_channel))
        # optional: better initialization
        nn.init.xavier_uniform_(self.mask_token_mv)
        nn.init.xavier_uniform_(self.mask_token_s)



    def forward(self, graph: Data) -> Data:

        # Add the scalar noise input
        noise = torch.randn(graph.bc.size(0), 1, device=graph.bc.device)
        constant_input = torch.ones_like(graph.bc)
        # graph.bc = noise
        graph.bc = constant_input

        # Encode to PGA
        mv_input, s_input = encode_to_PGA(graph)

        # s_zeros = torch.zeros_like(s_input)

        # Create the batch mask
        batch_mask = get_attn_mask(graph.batch if hasattr(graph, 'batch') else torch.zeros(graph.num_nodes, dtype=torch.long, device=graph.x.device))

        # Encode to code space
        mv, s = self.encoder(mv_input, s_input, batch_mask)


        mv_masked, s_masked = create_multivector_spherical_mask(mv, s, graph)

        decoder_attention_mask = get_decoder_attn_mask(graph.pos, graph.batch, mask_ratio=0.3)

        # Decode from the code space
        mv, s = self.decoder(mv_masked, s_masked, batch_mask)

        # Decode to PGA
        graph = extract_from_PGA(mv, s, graph)

        return graph




