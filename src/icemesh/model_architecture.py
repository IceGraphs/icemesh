r"""### 3.8 Model architectures.

Both models share the constructor signature `(input_dim_node,
input_dim_edge, hidden_dim, output_dim, args)` and the forward signature
`(data, mean_x, std_x, mean_edge, std_edge)`. They normalize the node
features themselves (`normalize_node_features`), flatten the time
dimension of `data.x` into the feature dimension (temporal bundling of
`past_steps + 1` frames) and return the normalized prediction `[N, 3]`.

**MeshGraphNet (MGN).** Encoder–processor–decoder on the mesh graph:

1. *Encoders:* MLPs map the node features (`node_input_dim · (past_steps
   + 1)`) and the normalized edge features `[dx, dy, distance]` to
   `hidden_dim` latent features, each followed by LayerNorm
   (`encoder_depth` layers).
2. *Processor:* `num_layers` message-passing layers with separate
   weights (`ProcessorLayer`). Each layer updates every edge with its
   two end nodes, $e_{ij} \leftarrow e_{ij} + \mathrm{MLP}_e([h_i, h_j,
   e_{ij}])$, sums the updated edges at their target node and updates
   the node, $h_i \leftarrow h_i + \mathrm{MLP}_n([h_i, \sum_j
   e_{ij}])$. Both MLPs have `processor_depth` layers and end with
   LayerNorm. Edges are stored in both directions.
3. *Decoder:* an MLP (`decoder_depth` layers, no LayerNorm) maps the
   latent node features to the three outputs.

**CNN (baseline).** Represents the domain on its underlying regular
grid. The grid size and spacing are inferred from `mesh_pos`; every node
is placed in its grid cell and a binary mask channel marks the cells
inside the domain. Missing cells are zero (the normalized mean) and are
reset to zero after every layer. `num_layers` convolutions of size
`kernel` with ReLU, optional BatchNorm and dropout; predictions are
returned only at the original nodes, in their original order.
"""

import torch
import torch.nn as nn
from torch.nn import LayerNorm
from torch.nn import Linear
from torch.nn import ReLU
from torch.nn import Sequential
from torch_geometric.nn import MessagePassing
from icemesh.nb_node_encoding import _node_encoding_blocks
from icemesh.nb_node_encoding import _node_input_dim
from icemesh.nb_normalization import _normalize
from icemesh.nb_normalization import _normalize_node_features


def _build_mlp(in_dim, hidden_dim, out_dim, num_layers, use_layernorm=True):
    """Build a multilayer perceptron.

        Linear(in_dim -> hidden_dim) + ReLU (num_layers - 2) x
        [Linear(hidden_dim -> hidden_dim) + ReLU] Linear(hidden_dim ->
        out_dim) optional LayerNorm(out_dim)

    With num_layers = 1 a single Linear(in_dim -> out_dim) is used.
    LayerNorm is only applied to the output, because the MLPs are
    shallow.

    Used by: ProcessorLayer, MeshGraphNet.
    """
    if num_layers <= 0:
        raise ValueError("num_layers must be >= 1")

    layers = []

    if num_layers == 1:
        layers.append(Linear(in_dim, out_dim))
    else:
        layers.append(Linear(in_dim, hidden_dim))
        layers.append(ReLU())

        for _ in range(num_layers - 2):
            layers.append(Linear(hidden_dim, hidden_dim))
            layers.append(ReLU())

        layers.append(Linear(hidden_dim, out_dim))

    if use_layernorm:
        layers.append(LayerNorm(out_dim))

    return Sequential(*layers)


class ProcessorLayer(MessagePassing):
    """One MeshGraphNet message-passing layer.

    With residual edge and node updates (see the description above).
    propagate() returns both the aggregated node messages and the
    updated edge features.

    Args:
        in_channels: Width of the latent node and edge features.
        out_channels: Width of the updated features (equal to
            in_channels for the residual connections).
        num_mlp_layers: Depth of the edge and node MLPs.

    Used by: MeshGraphNet.
    """

    def __init__(self, in_channels, out_channels, num_mlp_layers=3, **kwargs):
        super().__init__(**kwargs)

        # Edge MLP: [x_i, x_j, e_ij] -> e_ij
        self.edge_mlp = _build_mlp(
            in_dim=3 * in_channels,
            hidden_dim=out_channels,
            out_dim=out_channels,
            num_layers=num_mlp_layers,
            use_layernorm=True,
        )

        # Node MLP: [x_i, sum_j e_ij] -> x_i
        self.node_mlp = _build_mlp(
            in_dim=2 * in_channels,
            hidden_dim=out_channels,
            out_dim=out_channels,
            num_layers=num_mlp_layers,
            use_layernorm=True,
        )

        self.reset_parameters()

    def reset_parameters(self):
        """Reinitialize all layers of both MLPs."""
        for module in self.edge_mlp.modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()

        for module in self.node_mlp.modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()

    def forward(self, x, edge_index, edge_attr, size=None):
        """Update the node features and edge features.

        Update the node features x [N, H] and edge features edge_attr
        [E, H].

        Returns:
            (updated node features, updated edge features).
        """
        # propagate() calls message() and aggregate(); aggregate()
        # returns (nodes, edges)
        out, updated_edges = self.propagate(
            edge_index, x=x, edge_attr=edge_attr, size=(x.size(0), x.size(0))
        )

        updated_nodes = torch.cat([x, out], dim=1)
        updated_nodes = x + self.node_mlp(updated_nodes)

        return updated_nodes, updated_edges

    def message(self, x_i, x_j, edge_attr):
        """Pass along the edge update.

        Residual edge update e_ij + MLP_e([x_i, x_j, e_ij]) for every
        edge [E, H].
        """
        updated_edges = torch.cat([x_i, x_j, edge_attr], dim=1)
        return self.edge_mlp(updated_edges) + edge_attr

    def aggregate(self, updated_edges, index, dim_size=None):
        """Sum the updated edge features at their target nodes.

        Sum the updated edge features at their target nodes
        (pure-PyTorch replacement of
        torch_scatter.scatter(reduce="sum")) and also return the edge
        features, so that propagate() returns both.
        """
        num_nodes = int(index.max().item()) + 1 if dim_size is None else dim_size

        out = torch.zeros(
            num_nodes,
            updated_edges.size(1),
            device=updated_edges.device,
            dtype=updated_edges.dtype,
        )
        out.index_add_(0, index, updated_edges)

        return out, updated_edges


class MeshGraphNet(torch.nn.Module):
    """MeshGraphNet class.

    Node and edge encoders, `num_layers` ProcessorLayers and a node
    decoder (see the description above).

    Args:
        input_dim_node: Number of node channels per time step in data.x.
        input_dim_edge: Number of edge features (3).
        hidden_dim: Width of the latent features.
        output_dim: Number of outputs (3).
        args: Settings; uses num_layers, past_steps, encoder_depth,
            decoder_depth, processor_depth and the encoding settings.

    Used by: choose_model.
    """

    def __init__(self, input_dim_node, input_dim_edge, hidden_dim, output_dim, args):
        super().__init__()

        self.num_layers = args.num_layers

        # Categorical encodings: used blocks are passed through
        # unnormalized, unused blocks are dropped from the model input
        self.encoding_blocks = _node_encoding_blocks(args)

        # Temporal bundling: past_steps + 1 frames are flattened into
        # the features
        input_dim_node = _node_input_dim(input_dim_node, args) * (args.past_steps + 1)

        self.encoder_depth = getattr(args, "encoder_depth", 3)
        self.decoder_depth = getattr(args, "decoder_depth", 3)
        self.processor_depth = getattr(args, "processor_depth", 3)

        # Encoders: inputs -> latent features
        self.node_encoder = _build_mlp(
            in_dim=input_dim_node,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            num_layers=self.encoder_depth,
            use_layernorm=True,
        )

        self.edge_encoder = _build_mlp(
            in_dim=input_dim_edge,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            num_layers=self.encoder_depth,
            use_layernorm=True,
        )

        # Processor: num_layers message-passing layers with separate
        # weights
        assert self.num_layers >= 1, "Number of message passing layers is not >=1"

        self.processor = nn.ModuleList(
            ProcessorLayer(hidden_dim, hidden_dim, num_mlp_layers=self.processor_depth)
            for _ in range(self.num_layers)
        )

        # Decoder: latent features -> outputs (no LayerNorm on the
        # outputs)
        self.decoder = _build_mlp(
            in_dim=hidden_dim,
            hidden_dim=hidden_dim,
            out_dim=output_dim,
            num_layers=self.decoder_depth,
            use_layernorm=False,
        )

    def forward(self, data, mean_vec_x, std_vec_x, mean_vec_edge, std_vec_edge):
        """Predict normalized targets.

        Predict the normalized targets [N, output_dim] of a sample or
        batch.

        Used by: predict.
        """
        x, edge_index, edge_attr = (
            data.x,
            data.edge_index,
            data.edge_attr,
        )  # x: [N, T, F]

        # Normalize the continuous node features (broadcast over T)
        x = _normalize_node_features(x, mean_vec_x, std_vec_x, self.encoding_blocks)

        # Flatten the time dimension into the features: [N, T*F]
        x = x.reshape(x.shape[0], -1)

        if edge_attr.shape[-1] % mean_vec_edge.shape[0] != 0:
            raise ValueError(
                f"[ERROR] Flattened edge feature dim ({edge_attr.shape[-1]}) is not a "
                f"multiple of mean_vec_edge dim ({mean_vec_edge.shape[0]})"
            )

        edge_attr = _normalize(edge_attr, mean_vec_edge, std_vec_edge)

        # Encode, process, decode
        x = self.node_encoder(x)
        edge_attr = self.edge_encoder(edge_attr)

        for layer in self.processor:
            x, edge_attr = layer(x, edge_index, edge_attr)

        return self.decoder(x)


class CNN(nn.Module):
    """Masked 2D CNN.

    For non-rectangular domains on a regular underlying grid (see the
    description above).

    Expected input: data.x [total_valid_nodes, T, F], data.mesh_pos
    [total_valid_nodes, 2] and data.batch [total_valid_nodes]. The full
    grid dimensions are inferred from mesh_pos. Predictions are returned
    only for the valid nodes.

    Args:
        input_dim_node: Number of node channels per time step in data.x.
        input_dim_edge: Unused (common constructor signature).
        hidden_dim: Number of hidden channels.
        output_dim: Number of outputs (3).
        args: Settings; uses past_steps, num_layers, kernel, dropout,
            use_batchnorm, grid_tolerance and the encoding settings.

    Used by: choose_model.
    """

    def __init__(self, input_dim_node, input_dim_edge, hidden_dim, output_dim, args):
        super().__init__()

        # Number of input frames (history plus current state)
        self.past_steps = getattr(args, "past_steps", 0)
        self.num_input_steps = self.past_steps + 1

        # Channels after combining time and node features (unused
        # encodings excluded)
        self.node_input_channels = (
            _node_input_dim(input_dim_node, args) * self.num_input_steps
        )

        # One additional channel holds the binary domain mask
        self.in_channels = self.node_input_channels + 1
        self.output_dim = output_dim

        depth = getattr(args, "num_layers", 4)
        kernel_size = getattr(args, "kernel", 3)
        dropout = getattr(args, "dropout", 0.0)
        use_batchnorm = getattr(args, "use_batchnorm", False)

        self.encoding_blocks = _node_encoding_blocks(args)

        # Allowed relative error when mapping coordinates to grid cells
        self.grid_tolerance = getattr(args, "grid_tolerance", 1e-4)

        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")

        if depth < 1:
            raise ValueError("num_layers must be at least 1")

        # Same padding keeps the grid size after every convolution
        padding = kernel_size // 2

        def convolution(in_channels, out_channels):
            return nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                padding=padding,
            )

        def activation_block(channels):
            block = []

            if use_batchnorm:
                block.append(nn.BatchNorm2d(channels))

            block.append(nn.ReLU())

            if dropout > 0:
                block.append(nn.Dropout2d(dropout))

            return block

        layers = []

        if depth == 1:
            # Map the inputs and the mask directly to the outputs
            layers.append(convolution(self.in_channels, output_dim))
        else:
            # Input channels and mask -> hidden channels
            layers.append(convolution(self.in_channels, hidden_dim))
            layers += activation_block(hidden_dim)

            # Hidden layers
            for _ in range(depth - 2):
                layers.append(convolution(hidden_dim, hidden_dim))
                layers += activation_block(hidden_dim)

            # Hidden channels -> outputs
            layers.append(convolution(hidden_dim, output_dim))

        # A ModuleList allows the mask to be applied after every
        # operation
        self.net = nn.ModuleList(layers)

    def _coordinate_to_index(self, coordinates, grid_size, axis_name):
        """Convert regularly spaced coordinates to integer grid indices.

        Also verify that they lie on the regular grid.
        """
        if grid_size == 1:
            return torch.zeros_like(coordinates, dtype=torch.long)

        coordinate_min = coordinates.min()
        coordinate_max = coordinates.max()

        spacing = (coordinate_max - coordinate_min) / (grid_size - 1)

        if spacing <= 0:
            raise ValueError(f"Could not determine positive {axis_name} grid spacing")

        # Nearest grid cell of every position
        indices = ((coordinates - coordinate_min) / spacing).round().long()

        if indices.min() < 0 or indices.max() >= grid_size:
            raise ValueError(f"{axis_name} coordinates fall outside the inferred grid")

        # Reconstruct the coordinates to verify the regular-grid
        # assumption
        reconstructed_coordinates = (
            coordinate_min + indices.to(coordinates.dtype) * spacing
        )
        maximum_error = (coordinates - reconstructed_coordinates).abs().max()
        allowed_error = self.grid_tolerance * torch.maximum(
            spacing.abs(), spacing.new_tensor(1.0)
        )

        if maximum_error > allowed_error:
            raise ValueError(
                f"mesh_pos does not lie on a regular {axis_name} grid with maximum error {maximum_error.item():.6g}"
            )

        return indices

    def _construct_dense_grid(self, x, mesh_pos, batch):
        """Construct a dense grid.

        Place the valid nodes into the complete rectangular grid of
        every graph in the batch.

        Returns:
            (dense features [B, C, ny, nx], domain mask [B, 1, ny, nx],
            flattened dense index of every valid node).
        """
        batch_size = int(batch.max().item()) + 1
        nodes_per_grid = self.nx * self.ny

        x_indices = self._coordinate_to_index(
            coordinates=mesh_pos[:, 0], grid_size=self.nx, axis_name="x"
        )
        y_indices = self._coordinate_to_index(
            coordinates=mesh_pos[:, 1], grid_size=self.ny, axis_name="y"
        )

        # Flattened grid index, offset so that each graph occupies its
        # own grid
        local_indices = y_indices * self.nx + x_indices
        dense_indices = batch * nodes_per_grid + local_indices

        if torch.unique(dense_indices).numel() != x.size(0):
            raise ValueError("Multiple nodes were mapped to the same grid cell")

        total_dense_nodes = batch_size * nodes_per_grid

        # Missing cells receive zero, the normalized mean
        dense_x = x.new_zeros(total_dense_nodes, self.node_input_channels)
        dense_x = dense_x.index_copy(dim=0, index=dense_indices, source=x)

        domain_mask = x.new_zeros(total_dense_nodes, 1)
        domain_mask.index_fill_(dim=0, index=dense_indices, value=1.0)

        # Image layout [B, C, ny, nx]
        dense_x = dense_x.reshape(
            batch_size, self.ny, self.nx, self.node_input_channels
        ).permute(0, 3, 1, 2)
        domain_mask = domain_mask.reshape(batch_size, self.ny, self.nx, 1).permute(
            0, 3, 1, 2
        )

        return dense_x, domain_mask, dense_indices

    def forward(self, data, mean_vec_x, std_vec_x, *unused):
        """Predict the normalized targets.

        Predict the normalized targets [N, output_dim] at the valid
        nodes.

        The edge statistics are not used.

        Used by: predict.
        """
        x = data.x

        if x.ndim != 3:
            raise ValueError(
                f"Expected data.x with shape [nodes, timesteps, features] but received {x.shape}"
            )

        if x.size(1) != self.num_input_steps:
            raise ValueError(
                f"CNN expects {self.num_input_steps} input timesteps but data.x contains {x.size(1)}"
            )

        if not hasattr(data, "mesh_pos"):
            raise ValueError("data.mesh_pos is required to reconstruct the grid")

        mesh_pos = data.mesh_pos

        if mesh_pos.ndim != 2 or mesh_pos.size(1) < 2:
            raise ValueError(
                f"Expected mesh_pos with shape [nodes, 2] but received {mesh_pos.shape}"
            )

        # Grid spacing: smallest positive difference between coordinate
        # levels
        unique_x = torch.unique(mesh_pos[:, 0]).sort().values
        unique_y = torch.unique(mesh_pos[:, 1]).sort().values

        dx = torch.diff(unique_x)
        dy = torch.diff(unique_y)

        dx = dx[dx > 0].min()
        dy = dy[dy > 0].min()

        # Dimensions of the complete underlying grid
        self.nx = int(torch.round((unique_x.max() - unique_x.min()) / dx).item()) + 1
        self.ny = int(torch.round((unique_y.max() - unique_y.min()) / dy).item()) + 1

        # Normalize the continuous features; encodings are kept or
        # dropped
        x = _normalize_node_features(x, mean_vec_x, std_vec_x, self.encoding_blocks)

        # Combine the time and feature dimensions into channels
        x = x.reshape(x.size(0), -1)

        if x.size(1) != self.node_input_channels:
            raise ValueError(
                f"Expected {self.node_input_channels} flattened features but received {x.size(1)}"
            )

        # Graph index of every node (one graph when no batch vector is
        # present)
        if hasattr(data, "batch") and data.batch is not None:
            batch = data.batch.long()
        else:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        dense_x, domain_mask, dense_indices = self._construct_dense_grid(
            x=x, mesh_pos=mesh_pos, batch=batch
        )

        # The domain mask is an additional input channel
        out = torch.cat([dense_x, domain_mask], dim=1)

        # Keep missing cells at zero throughout the network
        for layer in self.net:
            out = layer(out)
            out = out * domain_mask

        batch_size = int(batch.max().item()) + 1
        nodes_per_grid = self.nx * self.ny

        # Back to node format, valid nodes only, in their original order
        out = out.permute(0, 2, 3, 1).reshape(
            batch_size * nodes_per_grid, self.output_dim
        )

        return out.index_select(dim=0, index=dense_indices)


def _choose_model(
    num_node_features, num_edge_features, num_output_features, args, device
):
    """Build the architecture.

    Selected by args.model_type ("MGN" or "CNN").

    With args.hidden_dim and move it to `device`.

    Used by: section 4.5, train, prepare_model_for_inference.
    """
    if args.model_type == "MGN":
        model = MeshGraphNet(
            num_node_features,
            num_edge_features,
            args.hidden_dim,
            num_output_features,
            args,
        )
    elif args.model_type == "CNN":
        model = CNN(
            num_node_features,
            num_edge_features,
            args.hidden_dim,
            num_output_features,
            args,
        )
    else:
        raise ValueError(f"Unknown model_type: {args.model_type}")

    return model.to(device)
