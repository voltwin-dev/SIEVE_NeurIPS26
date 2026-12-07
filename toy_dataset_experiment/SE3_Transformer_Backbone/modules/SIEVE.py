from torch_geometric.data import Data
from dgl import DGLGraph
import torch
import torch.nn as nn

from SE3Transformer.transformer import SE3Transformer, Fiber
from utils import create_vector_spherical_mask, gaussian_noise_vector_mask, apply_vector_simple_mask

MASKS = ("sphere", "noise", "constant")


class SE3_Trfr_Module(SE3Transformer):
    def __init__(self,
                 num_layers: int,
                 scalar_input_channel: int,
                 vector_input_channel: int,
                 scalar_hidden_channel: int,
                 vector_hidden_channel: int,
                 vector_output_channel: int,
                 scalar_output_channel: int,
                 num_heads: int,
                 channels_div: int):

        fiber_in = Fiber({0: scalar_input_channel, 1: vector_input_channel})
        fiber_hidden = Fiber({0: scalar_hidden_channel, 1: vector_hidden_channel})
        fiber_out = Fiber({0: scalar_output_channel, 1: vector_output_channel})

        super().__init__(
            num_layers=num_layers,
            fiber_in=fiber_in,
            fiber_hidden=fiber_hidden,
            fiber_out=fiber_out,
            num_heads=num_heads,
            channels_div=channels_div,
            norm = False,
            use_layer_norm = False
        )

    def forward(self, input_vector: torch.Tensor, input_scalar: torch.Tensor, edge_index: torch.Tensor) -> tuple:
        """
        Note that for the SSL, both the encoder and the decoder treates the input vector as position

        input_vector: [num_nodes, vector_input_dim, 3]
        input_scalar: [num_nodes, scalar_input_dim, 1]
        edge_index: [2, num_edges]

        output_vector: [num_nodes, vector_output_dim, 3]
        output_scalar: [num_nodes, scalar_output_dim, 1]
        """
        
        input_graph = DGLGraph((edge_index[0], edge_index[1]))
        pos = input_vector.squeeze(1) # For now the input vector is always the position with a single dimension
        input_graph.edata['rel_pos'] = pos[edge_index[1]] - pos[edge_index[0]]

        # Format features correctly
        node_feats = {
            "0": input_scalar,           # [num_nodes, scalar_input_dim, 1]
            "1": input_vector           # [num_nodes, vector_input_dim, 3]
        }
        
        # Forward pass
        output_feats = super().forward(input_graph, node_feats)
        
        output_vector = output_feats["1"]     # [num_nodes, vector_output_dim, 3]
        output_scalar = output_feats["0"]     # [num_nodes, scalar_output_dim, 1]
        
        return output_vector, output_scalar
        



class SE3_Transformer_SIEVE(nn.Module):
    """
    Implementation of SIEVE using the SE(3) Transformer

    mask: what replaces the encoder's vector output before decoding
        "sphere"   - SIEVE's spherical mask: each point projected onto the unit sphere around the centroid
        "noise"    - random points on a PCA-aligned ellipsoid around the centroid
        "constant" - one learnable mask token shared by every point
    """
    def __init__(
        self,
        scalar_input_channel : int,
        vector_input_channel : int,
        scalar_encoder_channel : int,
        vector_encoder_channel : int,
        scalar_decoder_channel : int,
        vector_decoder_channel : int,
        scalar_code_channel : int,
        vector_code_channel : int,
        scalar_output_channel : int,
        vector_output_channel : int,
        num_layers_enc : int,
        num_layers_dec : int,
        num_heads_enc : int,
        num_heads_dec : int,
        channels_div : int,
        mask : str = "sphere",
    ):
        if mask not in MASKS:
            raise ValueError(f"mask must be one of {MASKS}, got {mask!r}")
        self.mask = mask

        self.scalar_input_channel = scalar_input_channel
        self.vector_input_channel = vector_input_channel
        self.scalar_encoder_channel = scalar_encoder_channel
        self.vector_encoder_channel = vector_encoder_channel
        self.scalar_decoder_channel = scalar_decoder_channel
        self.vector_decoder_channel = vector_decoder_channel
        self.scalar_code_channel = scalar_code_channel
        self.vector_code_channel = vector_code_channel
        self.scalar_output_channel = scalar_output_channel
        self.vector_output_channel = vector_output_channel
        self.num_layers_enc = num_layers_enc
        self.num_layers_dec = num_layers_dec
        self.num_heads_enc = num_heads_enc
        self.num_heads_dec = num_heads_dec
        self.channels_div = channels_div

        super().__init__()

        self.encoder = SE3_Trfr_Module(
            scalar_input_channel = scalar_input_channel,
            vector_input_channel = vector_input_channel,
            scalar_hidden_channel = scalar_encoder_channel,
            vector_hidden_channel = vector_encoder_channel,
            scalar_output_channel = scalar_code_channel,
            vector_output_channel = vector_code_channel,
            num_layers = num_layers_enc,
            num_heads = num_heads_enc,
            channels_div = channels_div
        )   

        self.decoder = SE3_Trfr_Module(
            scalar_input_channel = scalar_code_channel,
            vector_input_channel = vector_code_channel,
            scalar_hidden_channel = scalar_decoder_channel,
            vector_hidden_channel = vector_decoder_channel,
            scalar_output_channel = scalar_output_channel,
            vector_output_channel = vector_output_channel,
            num_layers = num_layers_dec,
            num_heads = num_heads_dec,
            channels_div = channels_div
        )

        # Learnable mask token (one vector token), repeated for every point.
        # Only the "constant" mask uses it; it is created for every mask so that all runs
        # share the same parameter initialization and checkpoint layout.
        self.mask_token_vector = nn.Parameter(torch.zeros(vector_code_channel, 3))
        nn.init.xavier_uniform_(self.mask_token_vector)


    def forward(self, graph: Data) -> torch.Tensor:

        # Unravel the graph
        input_vector = graph.x # the position
        input_scalar = torch.randn(graph.bc.size(0), 1, device=graph.bc.device) # Gaussian noise to the scalar input
        edge_index = graph.edge_index

        input_vector = input_vector.unsqueeze(1)
        input_scalar = input_scalar.unsqueeze(-1)

        # Encode to code space
        vector_code, scalar_code = self.encoder(input_vector, input_scalar, edge_index)

        # Mask: replace the vector code, keep the scalar code
        if self.mask == "sphere":
            vector_masked, scalar_masked = create_vector_spherical_mask(vector_code, scalar_code, graph)
        elif self.mask == "noise":
            vector_masked, scalar_masked = gaussian_noise_vector_mask(vector_code, scalar_code, graph)
        else:
            vector_masked, scalar_masked = apply_vector_simple_mask(vector_code, scalar_code, self.mask_token_vector)

        # Decode from the code space
        vector_output, scalar_output = self.decoder(vector_masked, scalar_masked, edge_index)

        # Return vector output with correct shape: [num_nodes, 3] to match target positions
        # vector_output shape: [num_nodes, vector_output_channel, 3]
        # We want: [num_nodes, 3] to match graph.x
        vector_output = vector_output.squeeze(1)  # Remove the channel dimension

        return vector_output




