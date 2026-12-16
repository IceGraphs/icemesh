"""IceGraph model, with training and testing functionality."""

# import copy
# import os
# import random
# import subprocess
# import time
# import warnings
# from pathlib import Path
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.nn import LayerNorm
# from torch.nn import Linear
# from torch.nn import ReLU
# from torch.nn import Sequential
# from torch_geometric.data import DataLoader
# from torch_geometric.nn import GCNConv
# from torch_geometric.nn import MessagePassing
# from tqdm import tqdm
# from tqdm import trange

# # TODO(tvl) temp imports?
# from icemesh import Config
# from icemesh.config import ModelConfig

# # What notebook does (broad strokes):
# # TODO(tvl) move separate functional parts into separate source files.
# #
# #   ARGUMENTS / CONFIG
# #
# # def objectview and args       [12]
# # def functions for converting args <-> filename (uses [12])        [8]
# #
# #   NORMALIZATION
# #
# # def 'normalization functions' [1b]
# #
# #   NETWORK
# #
# # def building MLP (with various #in / #hidden / #out / #layers)    [2]
# # def message passing ProcessorLayer {init (uses [2]), reset, forward, message, aggregate} [3]
# # def MeshGraphNet torch module {init (uses [1b, 2, 3]), forward (uses [1b])}  [4]
# # def CNN torch module {init, forward (uses [1b])}      [5]
# # def GCN torch module {init, forward (uses [1b])}      [6]
# # def function to select between modules {MGN, CNN, GCN} (uses [4, 5, 6])        [7]
# #
# #   DATASET
# #
# # def load + concatenate function       [13]
# # def selecting certain k / features    [14]
# #
# #   TRAINING
# #
# # def computing stats [1a]
# # script for pre-processing {collect data, split into training / validation, load data, compute normalization stats from training data, select device}
# #   uses: [1a, 7, 13, 14]
# #
# # def building optimizer        [9]
# # def validation function (uses [1b])       [10]
# # def computing weights (disabled gradient calculation)     [15]
# # def generic training function (uses [1b, 7, 8, 9, 10, 15])        [11]
# # script for calling training and reporting results [11]
# #
# #   INFERENCE
# #
# # script for training one / multiple models for one-step-ahead prediction results (uses [1b, 7, 8, 14])
# # script for checking output
# # script for rollout (multi-step-ahead) prediction "until the end" (?) (uses [1b, 7, 8, 14])
# #
# #
# # --> add scripts to a processing class that _has_ a network to use.
# # for preparing, training, checking, rollout


# # Things to keep track of:
# # * replace args by config
# # * replace strings by enumerators where possible
# # * try to put model params in file (header) instead of in filename


# # ARGUMENTS / CONFIG


# def reset_seeds(config: Config):
#     # To ensure reproducibility the best we can, here we control the sources of
#     # randomness by seeding the various random number generators used in this Colab
#     # For more information, see: https://pytorch.org/docs/stable/notes/randomness.html
#     torch.manual_seed(config.model.seed)  # Torch
#     random.seed(config.model.seed)  # Python
#     np.random.seed(config.model.seed)  # NumPy


# # TODO(tvl) replace args by Config arguments.


# class objectview:
#     def __init__(self, d):
#         # Assign the dictionary d to the instance's __dict__ attribute
#         self.__dict__ = d


# for args in [
#     {
#         # 'model_type': 'MGN',
#         #  'num_layers': 4,
#         #  'batch_size': 8,
#         #  'hidden_dim': 56,
#         #  'epochs': 5,
#         "opt": "adam",
#         "opt_scheduler": "none",  # plateau
#         "opt_decay_step": 7,  # patience
#         "opt_decay_rate": 0.5,
#         "opt_threshold": 1e-4,
#         "min_lr": 1e-8,
#         "weight_decay": 1e-4,
#         "lr": 1e-4,
#         "train_ratio": 0.8,
#         "k": 0,
#         "sigma_noise": 1e-3,
#         "encoder_depth": 2,
#         "decoder_depth": 2,
#         "processor_depth": 2,
#         "kernel": 2,  # must be odd
#         "dropout": 0.1,
#         "device": "cuda",
#         "use_layernorm": True,
#         "use_weighted_loss": True,
#         "max_train_time": 1800,  # in seconds
#         "train_dataset": "64traj_lhs",  # describe the model characteristics
#         "shuffle": True,
#         #  'checkpoint_dir': "/storage/IceGraphs/data/IceGraph/best_models",  # Moved to config.data
#         #  'pretrained_path': './mMGN_nl4_bs8_hd56_ep100_optadam_schnone_ds7_dr0.5_wd0.0001_lr0.0001_ot0.0001_min_lr1e-08_tr0.8_k0_shT_enc2_dec2_proc2_mtt3600_td320_datasets_with_noise.pt',  # Moved to config.data
#         "resume_from_weights": False,
#     }
# ]:
#     args = objectview(args)  # keys of the dictionary are now attributes of the object


# # TODO(tvl) replace detemining parameters by filenamen by storing parameters in data header
# def make_model_name(config: Config, args):
#     mt = config.model.model_type

#     def fmt(v):
#         if isinstance(v, bool):
#             return "T" if v else "F"
#         if isinstance(v, float):
#             return f"{v:g}"
#         return str(v)

#     if mt == "MGN":
#         # MeshGraphNet: all except kernel, dropout, use_layernorm
#         mapping = [
#             ("model_type", "m"),
#             ("num_layers", "nl"),
#             ("batch_size", "bs"),
#             ("hidden_dim", "hd"),
#             ("epochs", "ep"),
#             ("opt", "opt"),
#             ("opt_scheduler", "sch"),
#             ("opt_decay_step", "ds"),
#             ("opt_decay_rate", "dr"),
#             ("weight_decay", "wd"),
#             ("lr", "lr"),
#             ("opt_threshold", "ot"),
#             ("min_lr", "min_lr"),
#             ("train_ratio", "tr"),
#             ("k", "k"),
#             ("sigma_noise", "sn"),
#             ("shuffle", "sh"),
#             ("use_weighted_loss", "wl"),
#             ("encoder_depth", "enc"),
#             ("decoder_depth", "dec"),
#             ("processor_depth", "proc"),
#             ("max_train_time", "mtt"),
#             ("train_dataset", "td"),
#         ]

#     elif mt == "CNN":
#         # CNN: all except encoder/decoder/processor depth
#         mapping = [
#             ("model_type", "m"),
#             ("num_layers", "cd"),
#             ("batch_size", "bs"),
#             ("hidden_dim", "ch"),
#             ("epochs", "ep"),
#             ("opt", "opt"),
#             ("opt_scheduler", "sch"),
#             ("opt_decay_step", "ds"),
#             ("opt_decay_rate", "dr"),
#             ("weight_decay", "wd"),
#             ("lr", "lr"),
#             ("opt_threshold", "ot"),
#             ("min_lr", "min_lr"),
#             ("train_ratio", "tr"),
#             ("k", "k"),
#             ("sigma_noise", "sn"),
#             ("shuffle", "sh"),
#             ("use_weighted_loss", "wl"),
#             ("kernel", "ker"),
#             ("dropout", "do"),
#             ("use_layernorm", "ln"),
#             ("max_train_time", "mtt"),
#             ("train_dataset", "td"),
#         ]

#     elif mt == "GCN":
#         # GCN: all except encoder/decoder/processor depth and kernel
#         mapping = [
#             ("model_type", "m"),
#             ("num_layers", "nl"),
#             ("batch_size", "bs"),
#             ("hidden_dim", "hd"),
#             ("epochs", "ep"),
#             ("opt", "opt"),
#             ("opt_scheduler", "sch"),
#             ("opt_decay_step", "ds"),
#             ("opt_decay_rate", "dr"),
#             ("weight_decay", "wd"),
#             ("lr", "lr"),
#             ("opt_threshold", "ot"),
#             ("min_lr", "min_lr"),
#             ("train_ratio", "tr"),
#             ("k", "k"),
#             ("sigma_noise", "sn"),
#             ("shuffle", "sh"),
#             ("use_weighted_loss", "wl"),
#             ("dropout", "do"),
#             ("use_layernorm", "ln"),
#             ("max_train_time", "mtt"),
#             ("train_dataset", "td"),
#         ]
#     else:
#         raise ValueError("Unknown model_type (expected: MGN, CNN, GCN)")

#     parts = []
#     for key, short in mapping:
#         if hasattr(config.model, key):
#             parts.append(f"{short}{fmt(getattr(config.model, key))}")

#     return "_".join(parts)


# # TODO(tvl) replace detemining parameters by filenamen by storing parameters in data header
# def args_from_model_name(name):
#     if name.endswith(".pt"):
#         name = os.path.splitext(name)[0]

#     reverse_map = {
#         "nl": "num_layers",
#         "cd": "num_layers",
#         "bs": "batch_size",
#         "hd": "hidden_dim",
#         "ch": "hidden_dim",
#         "ep": "epochs",
#         "opt": "opt",
#         "sch": "opt_scheduler",
#         "ds": "opt_decay_step",
#         "dr": "opt_decay_rate",
#         "wd": "weight_decay",
#         "lr": "lr",
#         "ot": "opt_threshold",
#         "min_lr": "min_lr",
#         "tr": "train_ratio",
#         "k": "k",
#         "sn": "sigma_noise",
#         "sh": "shuffle",
#         "wl": "use_weighted_loss",
#         "enc": "encoder_depth",
#         "dec": "decoder_depth",
#         "proc": "processor_depth",
#         "ker": "kernel",
#         "do": "dropout",
#         "ln": "use_layernorm",
#         "mtt": "max_train_time",
#         "td": "train_dataset",
#     }

#     args = {}
#     parts = name.split("_")

#     # parse model_type explicitly from first token
#     first = parts[0]
#     if first.startswith("m"):
#         args["model_type"] = first[1:]  # mMGN -> MGN
#     else:
#         raise ValueError(f"Cannot parse model_type from {first}")

#     # parse remaining tokens safely
#     short_keys = sorted(reverse_map.keys(), key=len, reverse=True)

#     for part in parts[1:]:  # skip first token
#         for short in short_keys:
#             if part.startswith(short):
#                 key = reverse_map[short]
#                 val = part[len(short) :]

#                 if val == "T":
#                     args[key] = True
#                 elif val == "F":
#                     args[key] = False
#                 else:
#                     try:
#                         args[key] = int(val)
#                     except ValueError:
#                         try:
#                             args[key] = float(val)
#                         except ValueError:
#                             args[key] = val
#                 break

#     model_config = ModelConfig(**args)

#     return model_config, objectview(args)


# # NORMALIZATION


# def _normalize(tensor, mean_vec, std_vec):
#     """Featurewise normalization along the last dimension.

#     Expects mean_vec and std_vec to be shaped [F] where F == tensor.shape[-1].
#     Works with any leading dimensions, e.g. [N, F] -> y, [E, F] -> edge attributes, [B, N, F] -> x.
#     """
#     return (tensor - mean_vec) / std_vec


# def _unnormalize(tensor, mean_vec, std_vec):
#     """Inverse transform of _normalize(...) with the same broadcasting assumptions."""
#     return tensor * std_vec + mean_vec


# # NETWORK


# def build_mlp(in_dim, hidden_dim, out_dim, num_layers, use_layernorm=True):
#     """Build a simple MLP:
#       Linear(in_dim -> hidden_dim) + ReLU
#       (num_layers-2) × [Linear(hidden_dim -> hidden_dim) + ReLU]
#       Linear(hidden_dim -> out_dim)
#       optional LayerNorm(out_dim)

#     No LayerNorm in every layer because shallow MLPs are created.
#     """
#     layers = []

#     if num_layers <= 0:
#         raise ValueError("num_layers must be >= 1")

#     if num_layers == 1:
#         # Single linear layer from in_dim to out_dim
#         layers.append(Linear(in_dim, out_dim))
#     else:
#         # First layer: in_dim -> hidden_dim
#         layers.append(Linear(in_dim, hidden_dim))
#         layers.append(ReLU())

#         # Middle layers: hidden_dim -> hidden_dim
#         for _ in range(num_layers - 2):
#             layers.append(Linear(hidden_dim, hidden_dim))
#             layers.append(ReLU())

#         # Final layer: hidden_dim -> out_dim
#         layers.append(Linear(hidden_dim, out_dim))

#     if use_layernorm:
#         layers.append(LayerNorm(out_dim))

#     return Sequential(*layers)


# class ProcessorLayer(MessagePassing):
#     def __init__(self, in_channels, out_channels, num_mlp_layers=3, **kwargs):
#         super().__init__(**kwargs)

#         # Use your build_mlp helper so depth is configurable
#         self.edge_mlp = build_mlp(
#             in_dim=3 * in_channels,
#             hidden_dim=out_channels,
#             out_dim=out_channels,
#             num_layers=num_mlp_layers,
#             use_layernorm=True,
#         )

#         self.node_mlp = build_mlp(
#             in_dim=2 * in_channels,
#             hidden_dim=out_channels,
#             out_dim=out_channels,
#             num_layers=num_mlp_layers,
#             use_layernorm=True,
#         )

#         self.reset_parameters()

#     def reset_parameters(self):
#         # Generic reset, works for any depth
#         for m in self.edge_mlp.modules():
#             if hasattr(m, "reset_parameters"):
#                 m.reset_parameters()
#         for m in self.node_mlp.modules():
#             if hasattr(m, "reset_parameters"):
#                 m.reset_parameters()

#     def forward(self, x, edge_index, edge_attr, size=None):
#         # propagate will call message() and aggregate(); we make aggregate return (nodes, edges)
#         out, updated_edges = self.propagate(edge_index, x=x, edge_attr=edge_attr, size=(x.size(0), x.size(0)))

#         updated_nodes = torch.cat([x, out], dim=1)
#         updated_nodes = x + self.node_mlp(updated_nodes)

#         return updated_nodes, updated_edges

#     def message(self, x_i, x_j, edge_attr):
#         # x_i, x_j: [E, hidden_dim], edge_attr: [E, hidden_dim]
#         updated_edges = torch.cat([x_i, x_j, edge_attr], dim=1)
#         updated_edges = self.edge_mlp(updated_edges) + edge_attr
#         return updated_edges

#     def aggregate(self, updated_edges, index, dim_size=None):
#         """Pure PyTorch replacement for torch_scatter.scatter(updated_edges, index, reduce='sum'),
#         but also return the edge features so propagate() can give both.
#         """
#         node_dim = 0

#         # index: [E] (edge_index[0] internally)
#         if dim_size is None:
#             num_nodes = int(index.max().item()) + 1
#         else:
#             num_nodes = dim_size

#         out = torch.zeros(
#             num_nodes,
#             updated_edges.size(1),
#             device=updated_edges.device,
#             dtype=updated_edges.dtype,
#         )

#         # Sum edge messages into target nodes
#         out.index_add_(node_dim, index, updated_edges)

#         # propagate() will now return (out, updated_edges)
#         return out, updated_edges


# class MeshGraphNet(torch.nn.Module):
#     # TODO(tvl) move build_mlp and ProcessorLayer into MeshGraphNet

#     def __init__(self, config, input_dim_node, input_dim_edge, hidden_dim, output_dim, args):
#         super().__init__()
#         self.num_layers = config.model.num_layers
#         input_dim_node *= args.k + 1

#         # TODO(tvl) replace args by config

#         # Existing encoder/decoder depth (unchanged)
#         self.encoder_depth = getattr(args, "encoder_depth", 3)  # default 3
#         self.decoder_depth = getattr(args, "decoder_depth", 3)

#         # Processor MLP depth (for edge/node MLPs)
#         self.processor_depth = getattr(args, "processor_depth", 3)

#         # Node type encoding (optional)
#         # If enabled, the last `num_node_types` channels of node features are treated
#         # as categorical one-hot encodings and are not normalized.
#         self.use_node_type = getattr(args, "use_node_type", False)
#         self.num_node_types = getattr(args, "num_node_types", 0)

#         # Encoders: input -> latent (hidden_dim)
#         self.node_encoder = build_mlp(
#             in_dim=input_dim_node,
#             hidden_dim=hidden_dim,
#             out_dim=hidden_dim,
#             num_layers=self.encoder_depth,
#             use_layernorm=True,
#         )

#         self.edge_encoder = build_mlp(
#             in_dim=input_dim_edge,
#             hidden_dim=hidden_dim,
#             out_dim=hidden_dim,
#             num_layers=self.encoder_depth,
#             use_layernorm=True,
#         )

#         # Processor: now uses processor_depth, but otherwise unchanged
#         self.processor = nn.ModuleList()
#         assert self.num_layers >= 1, "Number of message passing layers is not >=1"
#         processor_layer = self.build_processor_model()
#         for _ in range(self.num_layers):
#             self.processor.append(processor_layer(hidden_dim, hidden_dim, num_mlp_layers=self.processor_depth))

#         # Decoder: latent -> outputs (no LayerNorm on outputs)
#         self.decoder = build_mlp(
#             in_dim=hidden_dim,
#             hidden_dim=hidden_dim,
#             out_dim=output_dim,
#             num_layers=self.decoder_depth,
#             use_layernorm=False,
#         )

#     def build_processor_model(self):
#         return ProcessorLayer

#     def forward(self, data, mean_vec_x, std_vec_x, mean_vec_edge, std_vec_edge):
#         x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr  # x: [N, T, F]

#         # Normalize node features (broadcast over T).
#         # If using node types: normalize only continuous features, keep last C unchanged.
#         if self.use_node_type:
#             C = self.num_node_types
#             x_cont = x[..., :-C]
#             x_type = x[..., -C:]  # keep one-hot untouched

#             x_cont = _normalize(x_cont, mean_vec_x[:-C], std_vec_x[:-C])
#             x = torch.cat([x_cont, x_type], dim=-1)
#         else:
#             x = _normalize(x, mean_vec_x, std_vec_x)  # stays [N, T, F]

#         # Flatten temporal dimension
#         x = x.reshape(x.shape[0], -1)  # [N, T*F]

#         # Validate shapes for edge features
#         if edge_attr.shape[-1] % mean_vec_edge.shape[0] != 0:
#             raise ValueError(
#                 f"[ERROR] Flattened edge feature dim ({edge_attr.shape[-1]}) is not a "
#                 f"multiple of mean_vec_edge dim ({mean_vec_edge.shape[0]})"
#             )

#         # Normalize edges
#         edge_attr = _normalize(edge_attr, mean_vec_edge, std_vec_edge)

#         # Encode
#         x = self.node_encoder(x)
#         edge_attr = self.edge_encoder(edge_attr)

#         # Message Passing
#         for i in range(self.num_layers):
#             x, edge_attr = self.processor[i](x, edge_index, edge_attr)

#         # Decode
#         out = self.decoder(x)
#         return out


# class CNN(nn.Module):
#     """- Uses only node features (data.x)
#     - Ignores graph connectivity and edge features
#     - Supports temporal feature bundling via k (same flattening as MGN)
#     - Uses Conv1d with channels = features
#     - Final convolution acts as the decoder
#     """

#     def __init__(self, config, input_dim_node, input_dim_edge, hidden_dim, output_dim, args):
#         super().__init__()

#         # Number of temporal steps bundled per node (k+1)
#         k = getattr(args, "k", 0)

#         # Effective number of input channels after temporal bundling
#         self.in_channels = input_dim_node * (k + 1)

#         # Architecture hyperparameters
#         depth = getattr(config.model, "num_layers", 4)
#         kernel_size = getattr(args, "kernel", 3)
#         dropout = getattr(args, "dropout", 0.0)
#         use_layernorm = getattr(args, "use_layernorm", False)

#         if kernel_size % 2 == 0:
#             raise ValueError("kernel_size must be odd to preserve feature length")

#         if depth < 1:
#             raise ValueError("num_layers (depth) must be >= 1")

#         padding = kernel_size // 2
#         layers = []

#         # Node type encoding (optional)
#         # If enabled, the last `num_node_types` channels are treated
#         # as categorical one-hot encodings and are not normalized.
#         self.use_node_type = getattr(args, "use_node_type", False)
#         self.num_node_types = getattr(args, "num_node_types", 0)

#         # Special case: depth == 1
#         # Direct mapping from input features to output features
#         if depth == 1:
#             layers.append(
#                 nn.Conv1d(
#                     in_channels=self.in_channels,
#                     out_channels=output_dim,
#                     kernel_size=kernel_size,
#                     padding=padding,
#                 )
#             )
#             self.net = nn.Sequential(*layers)
#             return

#         # First convolution: (F * (k+1)) -> hidden_dim
#         layers.append(
#             nn.Conv1d(
#                 in_channels=self.in_channels,
#                 out_channels=hidden_dim,
#                 kernel_size=kernel_size,
#                 padding=padding,
#             )
#         )
#         if use_layernorm:
#             # Normalize over (channels, length); length is 1
#             layers.append(nn.LayerNorm([hidden_dim, 1]))
#         layers.append(nn.ReLU())
#         if dropout > 0:
#             layers.append(nn.Dropout(dropout))

#         # Intermediate hidden layers
#         for _ in range(depth - 2):
#             layers.append(
#                 nn.Conv1d(
#                     in_channels=hidden_dim,
#                     out_channels=hidden_dim,
#                     kernel_size=kernel_size,
#                     padding=padding,
#                 )
#             )
#             if use_layernorm:
#                 layers.append(nn.LayerNorm([hidden_dim, 1]))
#             layers.append(nn.ReLU())
#             if dropout > 0:
#                 layers.append(nn.Dropout(dropout))

#         # Final convolution: hidden_dim -> output_dim
#         # Acts as the decoding head
#         layers.append(
#             nn.Conv1d(
#                 in_channels=hidden_dim,
#                 out_channels=output_dim,
#                 kernel_size=kernel_size,
#                 padding=padding,
#             )
#         )

#         self.net = nn.Sequential(*layers)

#     def forward(self, data, mean_vec_x, std_vec_x, *unused):
#         """data.x is expected to contain temporally bundled features.
#         Any shape that flattens to [N, F*(k+1)] is accepted.
#         """
#         x = data.x

#         # Normalize node features
#         # If using node types: normalize only continuous features, keep last C unchanged.
#         if self.use_node_type:
#             C = self.num_node_types
#             x_cont = x[..., :-C]
#             x_type = x[..., -C:]  # keep one-hot untouched

#             x_cont = _normalize(x_cont, mean_vec_x[:-C], std_vec_x[:-C])
#             x = torch.cat([x_cont, x_type], dim=-1)
#         else:
#             x = _normalize(x, mean_vec_x, std_vec_x)

#         # Flatten temporal dimension (same convention as MGN)
#         x = x.view(x.size(0), -1)

#         # Safety check on feature dimension
#         if x.size(1) != self.in_channels:
#             raise ValueError(f"Expected {self.in_channels} input features per node, got {x.size(1)}")

#         # Conv1d expects [N, C, L]; here L = 1
#         x = x.unsqueeze(-1)

#         # Apply convolutional network
#         out = self.net(x)

#         # Remove length dimension -> [N, output_dim]
#         return out.squeeze(-1)


# class GCN(nn.Module):
#     """- Uses node features and graph connectivity
#     - Ignores edge features
#     - Supports temporal feature bundling via k
#     - Final GCN layer acts as decoder
#     """

#     def __init__(self, config, input_dim_node, input_dim_edge, hidden_dim, output_dim, args):
#         super().__init__()

#         # Temporal bundling
#         k = getattr(args, "k", 0)
#         self.in_channels = input_dim_node * (k + 1)

#         depth = getattr(config.model, "num_layers", 4)
#         dropout = getattr(args, "dropout", 0.0)
#         use_layernorm = getattr(args, "use_layernorm", False)

#         # Node type encoding (optional)
#         # If enabled, the last `num_node_types` channels are treated
#         # as categorical one-hot encodings and are not normalized.
#         self.use_node_type = getattr(args, "use_node_type", False)
#         self.num_node_types = getattr(args, "num_node_types", 0)

#         if depth < 1:
#             raise ValueError("num_layers must be >= 1")

#         self.dropout = dropout
#         self.use_layernorm = use_layernorm

#         self.convs = nn.ModuleList()
#         self.norms = nn.ModuleList()

#         # Special case: single-layer GCN (direct input -> output)
#         if depth == 1:
#             self.convs.append(GCNConv(self.in_channels, output_dim, add_self_loops=True, normalize=True))
#         else:
#             # First layer: input -> hidden
#             self.convs.append(GCNConv(self.in_channels, hidden_dim, add_self_loops=True, normalize=True))
#             if use_layernorm:
#                 self.norms.append(nn.LayerNorm(hidden_dim))

#             # Hidden layers
#             for _ in range(depth - 2):
#                 self.convs.append(GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True))
#                 if use_layernorm:
#                     self.norms.append(nn.LayerNorm(hidden_dim))

#             # Last layer: hidden -> output
#             self.convs.append(GCNConv(hidden_dim, output_dim, add_self_loops=True, normalize=True))

#     def forward(self, data, mean_vec_x, std_vec_x, *unused):
#         """data.x may contain temporally bundled features."""
#         x = data.x

#         # Normalize node features
#         # If using node types: normalize only continuous features, keep last C unchanged.
#         if self.use_node_type:
#             C = self.num_node_types
#             x_cont = x[..., :-C]
#             x_type = x[..., -C:]  # keep one-hot untouched

#             x_cont = _normalize(x_cont, mean_vec_x[:-C], std_vec_x[:-C])
#             x = torch.cat([x_cont, x_type], dim=-1)
#         else:
#             x = _normalize(x, mean_vec_x, std_vec_x)

#         # Flatten temporal dimension
#         x = x.view(x.size(0), -1)

#         # Safety check
#         if x.size(1) != self.in_channels:
#             raise ValueError(f"Expected {self.in_channels} input features, got {x.size(1)}")

#         edge_index = data.edge_index

#         # GCN layers
#         for i, conv in enumerate(self.convs):
#             x = conv(x, edge_index)

#             # No activation / norm after final layer
#             if i < len(self.convs) - 1:
#                 if self.use_layernorm:
#                     x = self.norms[i](x)
#                 x = torch.relu(x)
#                 if self.dropout > 0:
#                     x = torch.dropout(x, p=self.dropout, train=self.training)

#         return x


# class NetworkFactory:
#     # TODO(tvl) check input arg names for networks.
#     # TODO(tvl) rename x_nodes to x_dims : Use the term "node" for elements in the ice mesh, and the term "dim" for elements in the MGN / CNN / GCN
#     @staticmethod
#     def _create_mgn_network(config, num_input_nodes, num_input_edges, num_hidden_dim, num_output_dim, args):
#         return MeshGraphNet(config, num_input_nodes, num_input_edges, num_hidden_dim, num_output_dim, args)

#     @staticmethod
#     def _create_cnn_network(config, num_input_nodes, num_input_edges, num_hidden_dim, num_output_dim, args):
#         return CNN(config, num_input_nodes, num_input_edges, num_hidden_dim, num_output_dim, args)

#     @staticmethod
#     def _create_gcn_network(config, num_input_nodes, num_input_edges, num_hidden_dim, num_output_dim, args):
#         return GCN(config, num_input_nodes, num_input_edges, num_hidden_dim, num_output_dim, args)

#     @staticmethod
#     def _get_factory(model_type):
#         if model_type == "MGN":
#             return NetworkFactory._create_mgn_network
#         elif model_type == "CNN":
#             return NetworkFactory._create_cnn_network
#         elif model_type == "GCN":
#             return NetworkFactory._create_gcn_network
#         else:
#             raise ValueError(f"Unknown model_type: {model_type}")

#     @staticmethod
#     def create_network(config, num_input_nodes, num_input_edges, num_output_dim, args, device):
#         factory = NetworkFactory._get_factory(config.model.model_type)
#         model = factory(config, num_input_nodes, num_input_edges, config.model.hidden_dim, num_output_dim, args)
#         return model.to(device)


# # DATASET

# # TODO(tvl) move into dataset class.
# # TODO(tvl) also def load (no concatenate) function.


# def load_concat(files, dataset_dir):
#     """Load multiple dataset files and concatenate all contained graph samples
#     into a single list, while keeping the source trajectory name per sample.
#     """
#     data_list = []
#     trajectory_names = []

#     for f in files:
#         path = Path(dataset_dir) / f
#         part = torch.load(path, weights_only=False)

#         if not isinstance(part, (list, tuple)):
#             raise TypeError(f"{f} did not load as list/tuple; got {type(part)}")

#         part = list(part)
#         data_list.extend(part)
#         trajectory_names.extend([f] * len(part))

#     return data_list, trajectory_names  # TODO(tvl) should this be a dict instead?


# def select_k_and_features(dataset, k, selected_features_x, selected_features_y, trajectory_names=None):
#     """Select the last (k + 1) timesteps from node features x and keep only the
#     specified feature indices for x and y, discarding samples with invalid targets.
#     If trajectory_names is provided, keep it aligned with the filtered dataset.
#     """
#     new_dataset = []
#     new_trajectory_names = [] if trajectory_names is not None else None

#     for i, data in enumerate(dataset):
#         if not hasattr(data, "y") or data.y is None or data.y.numel() == 0:
#             continue

#         data.x = data.x[:, -(k + 1) :, selected_features_x]
#         data.y = data.y[:, selected_features_y]
#         new_dataset.append(data)

#         if trajectory_names is not None:
#             new_trajectory_names.append(trajectory_names[i])

#     if trajectory_names is not None:
#         return new_dataset, new_trajectory_names
#     return new_dataset


# # TRAINING


# def compute_stats(data_list, eps=1e-8, stats=None):
#     """Compute featurewise mean/std for node features (x), edge features (edge_attr),
#     and targets (y), pooled over all graphs in data_list.

#     Supports time-dependent tensors shaped [N, T, F] by using only the last (current)
#     timestep: x[:, -1, :].

#     If stats is provided, updates existing running stats using a pooled-variance
#     merge (keeps numerical stability and avoids storing all past samples).
#     """
#     all_x, all_edge_attr, all_y = [], [], []

#     for i, dp in enumerate(data_list):
#         try:
#             if getattr(dp, "x", None) is not None:
#                 x = dp.x
#                 # Time series node features: keep last timestep only
#                 if x.dim() == 3:
#                     x = x[:, -1, :]

#                 all_x.append(x)

#             if getattr(dp, "edge_attr", None) is not None:
#                 all_edge_attr.append(dp.edge_attr)

#             if getattr(dp, "y", None) is not None:
#                 y = dp.y
#                 all_y.append(y)

#         except Exception as e:
#             warnings.warn(f"Skipping data point {i} due to error: {e}")

#     # Require that every modality is present somewhere in the dataset
#     if not all_x or not all_edge_attr or not all_y:
#         raise ValueError("Missing required data in dataset (x, edge_attr, or y).")

#     # Stack all graphs together so stats are computed globally across the dataset
#     all_x = torch.cat(all_x, dim=0)  # [sum_nodes, Fx]
#     all_edge_attr = torch.cat(all_edge_attr, dim=0)  # [sum_edges, Fe]
#     all_y = torch.cat(all_y, dim=0)  # [sum_nodes_or_graphs, Fy]

#     # New-batch stats (population variance with unbiased=False)
#     mean_x_new = all_x.mean(dim=0)
#     var_x_new = all_x.var(dim=0, unbiased=False)

#     mean_e_new = all_edge_attr.mean(dim=0)
#     var_e_new = all_edge_attr.var(dim=0, unbiased=False)

#     mean_y_new = all_y.mean(dim=0)
#     var_y_new = all_y.var(dim=0, unbiased=False)

#     # Counts used for merging
#     n_x_new = int(all_x.shape[0])
#     n_e_new = int(all_edge_attr.shape[0])
#     n_y_new = int(all_y.shape[0])

#     if stats is None:
#         # Clamp std to avoid division by zero during normalization
#         std_x = var_x_new.sqrt().clamp(min=eps)
#         std_e = var_e_new.sqrt().clamp(min=eps)
#         std_y = var_y_new.sqrt().clamp(min=eps)

#         counts = {
#             "x": n_x_new,
#             "e": n_e_new,
#             "y": n_y_new,
#         }
#         return mean_x_new, std_x, mean_e_new, std_e, mean_y_new, std_y, counts

#     # Unpack previous running stats
#     mean_x_old, std_x_old, mean_e_old, std_e_old, mean_y_old, std_y_old, counts = stats

#     # n_old = int(train_count.item())
#     n_x_old = int(counts["x"])
#     n_e_old = int(counts["e"])
#     n_y_old = int(counts["y"])

#     n_x_tot = n_x_old + n_x_new
#     n_e_tot = n_e_old + n_e_new
#     n_y_tot = n_y_old + n_y_new

#     if n_x_tot == 0 or n_e_tot == 0 or n_y_tot == 0:
#         raise ValueError("One of the totals is zero; cannot update stats.")

#     # Convert old std back to variance for merging
#     var_x_old = std_x_old.pow(2)
#     var_e_old = std_e_old.pow(2)
#     var_y_old = std_y_old.pow(2)

#     # Merge means with weighted average
#     mean_x = (n_x_old * mean_x_old + n_x_new * mean_x_new) / n_x_tot
#     mean_e = (n_e_old * mean_e_old + n_e_new * mean_e_new) / n_e_tot
#     mean_y = (n_y_old * mean_y_old + n_y_new * mean_y_new) / n_y_tot

#     # Merge variances using pooled-variance formula (accounts for mean shift)
#     var_x = (
#         n_x_old * (var_x_old + (mean_x_old - mean_x).pow(2)) + n_x_new * (var_x_new + (mean_x_new - mean_x).pow(2))
#     ) / n_x_tot

#     var_e = (
#         n_e_old * (var_e_old + (mean_e_old - mean_e).pow(2)) + n_e_new * (var_e_new + (mean_e_new - mean_e).pow(2))
#     ) / n_e_tot

#     var_y = (
#         n_y_old * (var_y_old + (mean_y_old - mean_y).pow(2)) + n_y_new * (var_y_new + (mean_y_new - mean_y).pow(2))
#     ) / n_y_tot

#     # Final std with clamp for numerical safety
#     std_x = var_x.sqrt().clamp(min=eps)
#     std_e = var_e.sqrt().clamp(min=eps)
#     std_y = var_y.sqrt().clamp(min=eps)

#     updated_counts = {
#         "x": n_x_tot,
#         "e": n_e_tot,
#         "y": n_y_tot,
#     }
#     return mean_x, std_x, mean_e, std_e, mean_y, std_y, updated_counts


# def pre_process(config: Config):
#     dataset_dir = config.data.root_dir / config.data.mesh_subdir
#     checkpoint_dir = config.data.root_dir / config.data.checkpoint_subdir

#     # Collect all trajectory files (at least 2 files required for train/val/test split)
#     all_files = sorted(f for f in os.listdir(dataset_dir) if f.startswith("rw_lhs_from"))
#     if not all_files:
#         raise FileNotFoundError(f"No .pt files starting with 'rw' found in {dataset_dir}")

#     # Split by files: 60% train, 20% val, 20% test
#     test_ratio = config.model.train_ratio + config.model.validation_ratio
#     if 0.0 > config.model.train_ratio or config.model.train_ratio > 1.0:
#         raise ValueError(f"Train ratio out of bounds: {config.model.train_ratio}")
#     if 0.0 > config.model.validation_ratio or config.model.validation_ratio > 1.0:
#         raise ValueError(f"Validation ratio out of bounds: {config.model.validation_ratio}")
#     if 0.0 > test_ratio or test_ratio > 1.0:
#         raise ValueError(f"Test ratio out of bounds: {test_ratio}")

#     # random.seed(42)  # for reproducibility of the file split
#     random.shuffle(all_files)
#     n_total = len(all_files)
#     n_train = int(round(config.model.train_ratio * n_total))
#     n_val = int(round(config.model.validation_ratio * n_total))

#     train_files = all_files[:n_train]
#     val_files = all_files[n_train : n_train + n_val]
#     test_files = all_files[n_train + n_val :]
#     test_filepaths = [dataset_dir / f for f in test_files]

#     print(f"Found {n_total} files.")
#     print(f"Train files: {len(train_files)} | Val files: {len(val_files)} | Test files: {len(test_files)}")

#     # Load and concatenate the trajectories samples
#     train_dataset, train_traj_names = load_concat(train_files, dataset_dir)
#     val_dataset, val_traj_names = load_concat(val_files, dataset_dir)
#     test_dataset, test_traj_names = load_concat(test_files, dataset_dir)

#     print(f"Training samples: {len(train_dataset)}")
#     print(f"Validation samples: {len(val_dataset)}")
#     print(f"Test samples: {len(test_dataset)}")

#     # Extrat dt
#     dt = train_dataset[0].x[0, 0, -1].item()

#     # Select features and temporal slices #TODO(tvl) make these into function arguments? A: yes
#     selected_features_x = [0, 1, 6, 7, 8, 10, 11, 16]
#     selected_features_y = [0, 1, 6]

#     train_dataset, train_traj_names = select_k_and_features(
#         train_dataset, args.k, selected_features_x, selected_features_y, trajectory_names=train_traj_names
#     )
#     val_dataset, val_traj_names = select_k_and_features(
#         val_dataset, args.k, selected_features_x, selected_features_y, trajectory_names=val_traj_names
#     )
#     test_dataset, test_traj_names = select_k_and_features(
#         test_dataset, args.k, selected_features_x, selected_features_y, trajectory_names=test_traj_names
#     )

#     # Create a lookup table for selected variable names and units
#     # selected_variables = {
#     #     0: ("Depth-averaged longitudinal velocity u", "m yr⁻¹"),
#     #     1: ("Depth-averaged lateral velocity v", "m yr⁻¹"),
#     #     2: ("Ice thickness h", "m"),
#     #     3: ("Bedrock elevation b", "m"),
#     #     4: ("Surface elevation s", "m"),
#     #     5: ("Accumulation rate", "m yr⁻¹"),
#     #     6: ("Basal melt rate", "m yr⁻¹"),
#     #     7: ("Height above flotation HAF", "m")
#     # }

#     # Define device
#     device = args.device if torch.cuda.is_available() else "cpu"
#     config.model.device = device
#     args.device = device
#     print(f"device: {device}")

#     # Calculate normalization statistics from training data
#     if args.resume_from_weights:  # update when resuming from weights to ensure consistency with original training stats
#         if not config.data.pretrained_filename:
#             raise FileNotFoundError("Trying to resume from weights without config.data.pretrained_filename")
#         stats_path = checkpoint_dir / config.data.pretrained_filename.replace(".pt", "_stats.pt")
#         old_stats = torch.load(stats_path)
#         updated_stats = compute_stats(data_list=train_dataset, stats=old_stats)

#     else:  # normal case: compute stats from current training data
#         updated_stats = compute_stats(data_list=train_dataset)

#     stats_list = updated_stats[:6]
#     train_count = updated_stats[6]

#     print(stats_list)
#     print(f"Number of training samples: {train_count}")
#     print(f"Number of validation samples: {len(val_dataset)}")
#     print(train_dataset[0])

#     # Check the number of model parameters (modular)
#     model = NetworkFactory.create_network(  # TODO(tvl) return this model instead of creating another one later in train(...)? A: yes
#         config,
#         num_input_nodes=train_dataset[0].x.shape[-1],
#         num_input_edges=train_dataset[0].edge_attr.shape[1],
#         num_output_dim=train_dataset[0].y.shape[1],
#         args=args,
#         device=config.model.device,
#     )

#     # Calculate total and trainable parameters
#     # num_params = sum(p.numel() for p in model.parameters())
#     num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

#     print(f"Model type: {config.model.model_type}")
#     print(f"Trainable parameters: {num_trainable:,}")

#     return (
#         test_filepaths,
#         dt,
#         selected_features_x,
#         selected_features_y,
#         train_dataset,
#         val_dataset,
#         stats_list,
#         train_count,
#     )


# def build_optimizer(args, params):
#     weight_decay = args.weight_decay
#     filter_fn = filter(lambda p: p.requires_grad, params)

#     if args.opt == "adam":
#         optimizer = optim.Adam(filter_fn, lr=args.lr, weight_decay=weight_decay)
#     elif args.opt == "sgd":
#         optimizer = optim.SGD(filter_fn, lr=args.lr, momentum=0.95, weight_decay=weight_decay)
#     elif args.opt == "rmsprop":
#         optimizer = optim.RMSprop(filter_fn, lr=args.lr, weight_decay=weight_decay)
#     elif args.opt == "adagrad":
#         optimizer = optim.Adagrad(filter_fn, lr=args.lr, weight_decay=weight_decay)

#     if args.opt_scheduler == "none":
#         scheduler = None

#     elif args.opt_scheduler == "step":
#         scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.opt_decay_step, gamma=args.opt_decay_rate)

#     elif args.opt_scheduler == "cos":
#         scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.opt_restart)

#     elif args.opt_scheduler == "plateau":
#         scheduler = optim.lr_scheduler.ReduceLROnPlateau(
#             optimizer,
#             mode="min",
#             factor=args.opt_decay_rate,
#             patience=args.opt_decay_step,
#             threshold=args.opt_threshold,
#             threshold_mode="abs",
#             min_lr=getattr(args, "min_lr", 0.0),
#         )

#     else:
#         raise ValueError(f"Unsupported scheduler type: {args.opt_scheduler}")

#     return scheduler, optimizer


# def validate(loader, device, model, mean_vec_x, std_vec_x, mean_vec_edge, std_vec_edge, mean_vec_y, std_vec_y, delta_t):
#     # Accumulate sum of squared errors for y in normalized space
#     total_sse_y = 0.0
#     total_count_y = 0

#     # Accumulate absolute error for next-state x in original space
#     total_abs_error_x_next = None
#     total_count_x_next = 0

#     # Switch model to evaluation mode
#     model.eval()

#     # Disable gradient tracking for validation
#     with torch.no_grad():
#         for data in loader:
#             # Move batch to device
#             data = data.to(device)

#             # Forward pass: model predicts normalized y
#             y_pred_norm = model(data, mean_vec_x, std_vec_x, mean_vec_edge, std_vec_edge)

#             # Normalize ground-truth y and compute error in normalized space
#             y_gt_norm = _normalize(data.y, mean_vec_y, std_vec_y)
#             y_error_norm = y_pred_norm - y_gt_norm

#             # Accumulate squared error and element count
#             total_sse_y += (y_error_norm**2).sum().item()
#             total_count_y += y_error_norm.numel()

#             # Extract current x from last timestep and main features
#             x_current = data.x[:, -1, :3]

#             # Compute next-state x using forward Euler step
#             y_pred = _unnormalize(y_pred_norm, mean_vec_y, std_vec_y)

#             x_next_pred = x_current + delta_t * y_pred
#             x_next_gt = x_current + delta_t * data.y

#             # Compute absolute error per feature for x_next
#             abs_error_x_next = (x_next_pred - x_next_gt).abs().sum(dim=0).cpu().numpy()

#             # Accumulate absolute error across batches
#             if total_abs_error_x_next is None:
#                 total_abs_error_x_next = abs_error_x_next
#             else:
#                 total_abs_error_x_next += abs_error_x_next

#             # Count number of nodes contributing to x error
#             total_count_x_next += x_next_pred.shape[0]

#     # Final RMSE for y in normalized space
#     rmse_y_norm = np.sqrt(total_sse_y / total_count_y)

#     # Final MAE for next-state x in original space
#     mae_x_next = total_abs_error_x_next / total_count_x_next

#     return rmse_y_norm, mae_x_next


# @torch.no_grad()
# def compute_weights(batch, dyn_features_slice=slice(0, 3), eps=1e-12, clamp_min=0.25, clamp_max=4.0):
#     """Computes weights by measuring how much each feature at each node changes
#     (or its magnitude), compares this to the average within the same graph,
#     and assigns higher weights to relatively more dynamic features. The weights
#     are normalized per graph and per feature, and then clamped to avoid extremes.
#     (This method can still be optimized)

#     Returns w: [N, F] node-feature weights, normalized per-graph per feature.
#     """
#     x = batch.x  # [N, T, F]
#     y = batch.y  # [N, Fy]

#     if x.dim() == 3 and x.size(1) >= 2:
#         delta = x[:, -1, dyn_features_slice] - x[:, -2, dyn_features_slice]  # [N, D]
#         dyn = torch.abs(delta)  # [N, D]
#     else:
#         dyn = torch.abs(y)  # [N, F]

#     dyn = dyn + eps

#     batch_index = batch.batch  # [N]
#     g = int(batch_index.max().item()) + 1  # number of graphs

#     # Initialize sums and counts
#     sum_dyn = torch.zeros((g, dyn.size(1)), device=dyn.device)
#     count = torch.zeros((g, dyn.size(1)), device=dyn.device)

#     # Accumulate per graph per feature
#     sum_dyn.index_add_(0, batch_index, dyn)
#     count.index_add_(0, batch_index, torch.ones_like(dyn))

#     mean_dyn = sum_dyn / (count + eps)  # [G, F]

#     # Normalize per graph per feature
#     w = dyn / (mean_dyn[batch_index] + eps)  # [N, F]

#     # Clamp
#     w = w.clamp(min=clamp_min, max=clamp_max)

#     return w


# def train(
#     train_dataset, validation_dataset, device, stats_list, train_count, args, config
# ):  # TODO(tvl) replace device by config.model.device

#     postprocess_dir_train = config.data.root_dir / config.data.train_subdir
#     checkpoint_dir = config.data.root_dir / config.data.checkpoint_subdir
#     model_dir = config.data.root_dir / config.data.model_subdir

#     """
#     Performs a training loop on the dataset for MeshGraphNets. Also calls
#     validation functions. Checks every epoch if the current model is better than the previous best model.
#     """
#     # Make model name based on args
#     model_name = make_model_name(config, args)

#     # Prepare the data loaders
#     train_loader = DataLoader(train_dataset, batch_size=config.model.batch_size, shuffle=args.shuffle)
#     validation_loader = DataLoader(validation_dataset, batch_size=config.model.batch_size, shuffle=args.shuffle)

#     # Unpack statistics and move to device
#     [mean_vec_x, std_vec_x, mean_vec_edge, std_vec_edge, mean_vec_y, std_vec_y] = stats_list
#     (mean_vec_x, std_vec_x, mean_vec_edge, std_vec_edge, mean_vec_y, std_vec_y) = (
#         mean_vec_x.to(device),
#         std_vec_x.to(device),
#         mean_vec_edge.to(device),
#         std_vec_edge.to(device),
#         mean_vec_y.to(device),
#         std_vec_y.to(device),
#     )

#     # Extract the number of features
#     num_node_features = train_dataset[0].x.shape[-1]
#     num_edge_features = train_dataset[0].edge_attr.shape[1]
#     num_output_features = train_dataset[0].y.shape[1]

#     # Initialize the  model and optimizer
#     model = NetworkFactory.create_network(
#         config,
#         num_input_nodes=num_node_features,
#         num_input_edges=num_edge_features,
#         num_output_dim=num_output_features,
#         args=args,
#         device=device,
#     )
#     scheduler, opt = build_optimizer(args, model.parameters())

#     # Load trained weights if resuming from a checkpoint
#     if args.resume_from_weights:
#         state = torch.load(checkpoint_dir / config.data.pretrained_filename, map_location=device)
#         model.load_state_dict(state)

#     # Initialize losses and learning rates
#     losses, validation_losses, mae, lrs = [], [], [], []

#     # Keep track of best model
#     best_validation_loss = np.inf
#     best_model = None

#     # Time-based stopping
#     # Set args.max_train_time (seconds) to stop after a time budget
#     max_time_s = getattr(args, "max_train_time", None)
#     start_time = time.monotonic()
#     stop_training = False

#     # Choose whether to use weighted loss
#     use_weighted_loss = getattr(args, "use_weighted_loss", False)

#     for epoch in trange(config.model.epochs, desc="Training", unit="Epochs"):
#         # Initialize epoch
#         sum_squared_errors_epoch = 0
#         epoch_node_count = 0

#         # Initialize epoch (weighted loss)
#         # sum_wmse_num_epoch = 0.0   # numerator
#         # sum_wmse_den_epoch = 0.0   # denominator
#         sum_wse_num_epoch = 0.0  # numerator
#         sum_wse_den_epoch = 0.0  # denominator

#         # Training mode
#         model.train()

#         for batch in train_loader:
#             # Check time budget (stop mid-epoch if exceeded)
#             if max_time_s is not None:
#                 if time.monotonic() - start_time >= max_time_s:
#                     print(f"Stopping: reached time limit of {max_time_s:.1f}s during epoch {epoch}.")
#                     stop_training = True
#                     break

#             batch = batch.to(device)  # shape: [batch_size x N, T, F]
#             opt.zero_grad()

#             # Noise imputation
#             x_noisy = batch.x + args.sigma_noise * torch.randn_like(batch.x)
#             batch.x = x_noisy

#             # Forward pass
#             pred = model(batch, mean_vec_x, std_vec_x, mean_vec_edge, std_vec_edge)

#             # Normalize ground truth and compute RMSE directly
#             gt_tensor = batch.y
#             gt_norm = _normalize(gt_tensor, mean_vec_y, std_vec_y)

#             # Calculate batch loss
#             if use_weighted_loss:
#                 # Calculate squared error per node
#                 se = (pred - gt_norm) ** 2  # [N, F]

#                 # Compute weights
#                 w = compute_weights(batch).to(se.device)  # [N, F]

#                 # Apply weights
#                 weighted_mse = (w * se).sum() / (w.sum() + 1e-12)
#                 batch_loss = torch.sqrt(weighted_mse)
#             else:
#                 squared_errors = (pred - gt_norm) ** 2  # [N, F]
#                 batch_loss = torch.sqrt(squared_errors.mean())

#             # Calculate gradients and update weights using backpropagation
#             batch_loss.backward()
#             opt.step()

#             # Update the epoch loss and node count
#             if use_weighted_loss:
#                 sum_wse_num_epoch += (w * se).sum().detach().item()
#                 sum_wse_den_epoch += w.sum().detach().item()

#             else:
#                 sum_squared_errors_epoch += squared_errors.sum().detach().item()
#                 epoch_node_count += squared_errors.numel()

#         # Stop training if no batches were processed
#         if use_weighted_loss:
#             # if sum_wmse_den_epoch == 0:
#             if sum_wse_den_epoch == 0:
#                 break
#         else:
#             if epoch_node_count == 0:  # when training is stopped due to time budget, not batches have been processed
#                 break

#         # Calculate epoch training loss (RMSE) and append to list
#         if use_weighted_loss:
#             epoch_train_loss = (sum_wse_num_epoch / (sum_wse_den_epoch + 1e-12)) ** 0.5
#         else:
#             epoch_train_loss = (sum_squared_errors_epoch / epoch_node_count) ** 0.5

#         losses.append(epoch_train_loss)

#         # Validation mode
#         model.eval()
#         validation_loss, mae_current = validate(  # Use training stats for normalization
#             validation_loader,
#             device,
#             model,
#             mean_vec_x,
#             std_vec_x,
#             mean_vec_edge,
#             std_vec_edge,
#             mean_vec_y,
#             std_vec_y,
#             delta_t=args.delta_t if hasattr(args, "delta_t") else 1,
#         )

#         # Append validation losses
#         validation_losses.append(
#             validation_loss if not isinstance(validation_loss, torch.Tensor) else validation_loss.item()
#         )
#         mae.append(mae_current)

#         # Check directory for saving best model
#         checkpoint_dir.mkdir(parents=True, exist_ok=True)

#         # Save best model + training stats
#         if validation_losses[-1] < best_validation_loss:
#             best_validation_loss = validation_losses[-1]
#             best_model = copy.deepcopy(model)

#             model_path = checkpoint_dir / f"{model_name}.pt"
#             torch.save(best_model.state_dict(), model_path)

#             stats_path = checkpoint_dir / f"{model_name}_stats.pt"
#             torch.save(
#                 [
#                     mean_vec_x.detach().cpu(),
#                     std_vec_x.detach().cpu(),
#                     mean_vec_edge.detach().cpu(),
#                     std_vec_edge.detach().cpu(),
#                     mean_vec_y.detach().cpu(),
#                     std_vec_y.detach().cpu(),
#                     train_count,
#                 ],
#                 stats_path,
#             )

#         # Learning rate for this epoch
#         current_lr = opt.param_groups[0]["lr"]
#         lrs.append(current_lr)

#         # Log epoch results: train and validation loss in normalized space, MAE in original space.
#         mae_vals = mae[-1]
#         mae_str = "[" + ", ".join(f"{v:.3f}" for v in mae_vals) + "]"

#         print(
#             f"Epoch {epoch} at learning rate {opt.param_groups[0]['lr']}: "
#             f"train loss={epoch_train_loss:.3f}, validation loss={validation_losses[-1]:.3f}, "
#             f"MAE={mae_str}"
#         )

#         # Set learning rate for next epoch based on scheduler
#         if scheduler is not None:
#             if args.opt_scheduler == "plateau":
#                 scheduler.step(validation_losses[-1])
#             else:
#                 scheduler.step()

#         # If time budget exceeded mid-epoch, stop after finishing logging/validation/saving
#         if stop_training:
#             break

#     # Save the results
#     postprocess_dir_train.mkdir(parents=True, exist_ok=True)

#     base = f"{model_name}_training_results"

#     np.savez(
#         postprocess_dir_train / (base + ".npz"),
#         train_losses=np.asarray(losses, dtype=float),
#         validation_losses=np.asarray(validation_losses, dtype=float),
#         mae=np.asarray(mae, dtype=float),
#         lrs=np.asarray(lrs, dtype=float),
#         best_validation_loss=float(best_validation_loss),
#     )

#     # Also save the best model to safe storage.
#     if model_dir != checkpoint_dir:
#         model_dir.mkdir(parents=True, exist_ok=True)

#         model_path = model_dir / f"{model_name}.pt"
#         torch.save(best_model.state_dict(), model_path)

#         stats_path = model_dir / f"{model_name}_stats.pt"
#         torch.save(
#             [
#                 mean_vec_x.detach().cpu(),
#                 std_vec_x.detach().cpu(),
#                 mean_vec_edge.detach().cpu(),
#                 std_vec_edge.detach().cpu(),
#                 mean_vec_y.detach().cpu(),
#                 std_vec_y.detach().cpu(),
#                 train_count,
#             ],
#             stats_path,
#         )
#     else:
#         print("Warning: best models kept in checkpoint directory.")

#     return validation_losses, losses, np.array(mae), best_model, best_validation_loss, validation_loader


# # TODO(tvl) merge with train(...)? A; yes
# def call_train(config: Config, train_dataset, val_dataset, device, stats_list, train_count, args):
#     val_losses, train_losses, mae, best_model, best_val_loss, val_loader = train(
#         train_dataset, val_dataset, device, stats_list, train_count, args, config
#     )

#     print(f"Min validation set loss: {min(val_losses)}")
#     print(f"Minimum training loss: {min(train_losses)}")
#     print(f"Minimum MAE variables: {mae}")


# # INFERENCE


# def infer_single_step(config: Config, test_filepaths, store_time=True):
#     model_dir = config.data.root_dir / config.data.model_subdir
#     postprocess_dir_test = config.data.root_dir / config.data.test_subdir

#     # Define models to test (adapt accordingly)
#     # models_to_test = {
#     #     "normal model 64 trajectories": "mMGN_nl4_bs8_hd56_ep100_optadam_schnone_ds7_dr0.5_wd0.0001_lr0.0001_ot0.0001_min_lr1e-08_tr0.8_k0_shT_enc2_dec2_proc2_mtt3600_tdnoise.pt",
#     #     "normal model 320 trajectories": "mMGN_nl4_bs8_hd56_ep100_optadam_schnone_ds7_dr0.5_wd0.0001_lr0.0001_ot0.0001_min_lr1e-08_tr0.8_k0_shT_enc2_dec2_proc2_mtt3600_td320_datasets_with_noise.pt",
#     #     "Normal model 960 trajectories": "mMGN_nl4_bs8_hd56_ep1000_optadam_schnone_ds7_dr0.5_wd0.0001_lr0.0001_ot0.0001_min_lr1e-08_tr0.8_k0_shT_enc2_dec2_proc2_mtt20000_td960_datasets_with_noise.pt",
#     #     "Large model 1024 trajectories": "mMGN_nl8_bs8_hd128_ep1000_optadam_schnone_ds7_dr0.5_wd0.0001_lr0.0001_ot0.0001_min_lr1e-08_tr0.8_k0_shT_enc3_dec3_proc3_mtt20000_td1024_noise_large_model.pt",
#     # }

#     models_to_test = {
#         # "default": "mMGN_nl8_bs8_hd56_ep1000_optadam_schnone_ds7_dr0.5_wd0.0001_lr0.0001_ot0.0001_min_lr1e-08_tr0.8_k0_shT_enc2_dec2_proc2_mtt1800_td64traj_lhs.pt"
#         # "default": "mMGN_nl4_bs8_hd56_ep500_optadam_schplateau_ds5_dr0.5_wd0.0001_lr0.001_ot0.0001_min_lr1e-08_tr0.8_k0_shT_sbT_enc2_dec2_proc2_mtt100000_td8km_SMB.pt"
#         "default": "mMGN_nl4_bs8_hd56_ep5_optadam_schnone_ds7_dr0.5_wd0.0001_lr0.0001_ot0.0001_min_lr1e-08_tr0.8_k0_sn0.001_shT_wlT_enc2_dec2_proc2_mtt1800_td64traj_lhs.pt"
#         # mMGN_nl4_bs8_hd56_ep500_optadam_schplateau_ds5_dr0.5_wd0.0001_lr0.001_ot0.0001_min_lr1e-08_tr0.8_k4_shT_sbT_enc2_dec2_proc2_mtt100000_td8km_SMB
#     }

#     # Main loop over models for inference and model-specific normalization
#     for run_name, ckpt_file in models_to_test.items():
#         # Reconstruct model arguments from checkpoint naming scheme
#         model_config_eval, args_eval = args_from_model_name(ckpt_file)
#         args_eval.device = model_config_eval.device = config.model.device
#         print(f"args_eval.device: {args_eval.device}")
#         k = int(args_eval.k)

#         # Resolve checkpoint path and validate existence
#         model_path = model_dir / ckpt_file
#         if not model_path.is_file():
#             raise FileNotFoundError(f"Checkpoint not found: {model_path}")

#         # Load model-specific normalization statistics saved during training
#         stats_path = (
#             config.data.root_dir / config.data.checkpoint_subdir / ckpt_file.replace(".pt", "_stats.pt")
#         )  # TODO(tvl) replace by model dir
#         if not stats_path.is_file():
#             raise FileNotFoundError(f"Stats file not found for run '{run_name}': {stats_path}")

#         mean_x_m, std_x_m, mean_e_m, std_e_m, mean_y_m, std_y_m, train_count = torch.load(
#             stats_path, map_location="cpu"
#         )

#         # Use one trajectory file to extract feature dimensions for model initialization
#         sample_dataset = torch.load(test_filepaths[0], weights_only=False)
#         sample_dataset = select_k_and_features(sample_dataset, k, list(range(8)), list(range(3)))

#         # Extract the feature dimensions for model initialization
#         num_node_features = sample_dataset[0].x.shape[-1]
#         num_edge_features = sample_dataset[0].edge_attr.shape[-1]
#         num_output_features = sample_dataset[0].y.shape[-1]

#         # Instantiate model architecture and load trained weights
#         model = NetworkFactory.create_network(
#             config, num_node_features, num_edge_features, num_output_features, args_eval, device=args_eval.device
#         )

#         # Count trainable parameters for reporting
#         num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

#         state = torch.load(model_path, map_location=args_eval.device)
#         model.load_state_dict(state)
#         model.to(args_eval.device)
#         model.eval()

#         # Loop over trajectory files, not over the concatenated dataset samples
#         for fp in test_filepaths:
#             fp = Path(fp)

#             # Initialize results dictionary for this trajectory only
#             results = {}

#             # Load this single trajectory
#             test_dataset_single = torch.load(fp, weights_only=False)

#             # Create a ground-truth view with k = 0
#             test_dataset_gt = select_k_and_features(test_dataset_single, 0, list(range(8)), list(range(3)))

#             # Create the model-specific inference view
#             test_dataset_sel = select_k_and_features(test_dataset_single, k, list(range(8)), list(range(3)))

#             # Loader is used only to iterate deterministically over this trajectory
#             test_loader_gt = DataLoader(test_dataset_gt, batch_size=1, shuffle=False)
#             test_loader = DataLoader(test_dataset_sel, batch_size=1, shuffle=False)

#             # Lists for collecting per-timestep ground truth tensors
#             y_list, x_list = [], []

#             # Disable gradient tracking since this is pure preprocessing
#             with torch.no_grad():
#                 for data in test_loader_gt:
#                     # True target at time t, already in physical units
#                     y_list.append(data.y.cpu())

#                     # True state at t+1 computed from last input state and true y
#                     x_next = (data.x[:, -1, :3] + dt * data.y[:, :3]).cpu()
#                     x_list.append(x_next)

#             # Stack over time to obtain tensors shaped [T, N, F]
#             gt_y = torch.stack(y_list, dim=0)
#             gt_x = torch.stack(x_list, dim=0)

#             # Mesh geometry is assumed to be identical for all samples
#             first = next(iter(test_loader_gt))
#             mesh_pos = first.mesh_pos.detach().cpu()
#             cells = first.cells.long().detach().cpu()

#             # Store mesh and ground truth once at the top level
#             results["mesh"] = {"mesh_pos": mesh_pos, "cells": cells}
#             results["gt"] = {
#                 "y": gt_y,
#                 "x": gt_x,
#                 "trajectory_name": fp.stem,
#             }

#             # Normalize ground truth using statistics of the current model
#             y_norm = _normalize(gt_y, mean_y_m, std_y_m)
#             x_norm = _normalize(gt_x, mean_x_m[:3], std_x_m[:3])

#             # Lists for collecting predictions across all test timesteps
#             y_hat_norm_list, y_hat_list, x_hat_list = [], [], []

#             start = time.time()

#             # Forward pass through this trajectory
#             with torch.no_grad():
#                 for data in tqdm(test_loader, desc=f"Testing ({run_name}) - {fp.stem}"):
#                     data = data.to(args_eval.device)

#                     # Ensure that the model sees exactly k+1 timesteps
#                     data.x = data.x[:, -(k + 1) :, :]

#                     # Predict normalized target using model-specific stats
#                     y_hat_norm = model(
#                         data,
#                         mean_x_m.to(args_eval.device),
#                         std_x_m.to(args_eval.device),
#                         mean_e_m.to(args_eval.device),
#                         std_e_m.to(args_eval.device),
#                     )

#                     # Convert prediction back to physical units
#                     y_hat = _unnormalize(y_hat_norm, mean_y_m.to(args_eval.device), std_y_m.to(args_eval.device))

#                     # Compute predicted next-step state in physical space
#                     x_hat = data.x[:, -1, :3] + dt * y_hat[:, :3]

#                     # Move results to CPU for storage
#                     y_hat_norm_list.append(y_hat_norm.detach().cpu())
#                     y_hat_list.append(y_hat.detach().cpu())
#                     x_hat_list.append(x_hat.detach().cpu())

#             # Total inference time for this model on this trajectory
#             test_time = time.time() - start

#             # Stack predictions over time
#             y_hat_norm = torch.stack(y_hat_norm_list, dim=0)
#             y_hat = torch.stack(y_hat_list, dim=0)
#             x_hat = torch.stack(x_hat_list, dim=0)

#             # Normalize predicted states using this model's training statistics
#             x_hat_norm = _normalize(x_hat, mean_x_m[:3], std_x_m[:3])

#             # Store all outputs for this run
#             results[run_name] = {
#                 "y_hat": y_hat,
#                 "y_hat_norm": y_hat_norm,
#                 "y_norm": y_norm,
#                 "x_hat": x_hat,
#                 "x_hat_norm": x_hat_norm,
#                 "x_norm": x_norm,
#                 "trajectory_name": fp.stem,
#                 "test_time": test_time
#                 if store_time
#                 else -1,  # Note(tvl) storing test_time disabled when comparing output to notebook output.
#                 "num_params": num_trainable,
#             }

#             # Save one file per trajectory
#             postprocess_dir_test.mkdir(parents=True, exist_ok=True)

#             save_path = postprocess_dir_test / f"{Path(ckpt_file).stem}__{fp.stem}_onestep_results.pt"
#             torch.save(results, save_path)
#             print(f"Saved to: {save_path}")


# def check_output(config: Config):
#     postprocess_dir_test = config.data.root_dir / config.data.test_subdir

#     # path = Path(postprocess_dir_test) / "scaling_models.pt"
#     path = (
#         Path(postprocess_dir_test)
#         / "mMGN_nl4_bs8_hd56_ep5_optadam_schnone_ds7_dr0.5_wd0.0001_lr0.0001_ot0.0001_min_lr1e-08_tr0.8_k0_sn0.001_shT_wlT_enc2_dec2_proc2_mtt1800_td64traj_lhs__rw_lhs_from_SMB0.29_gT3.12e-03__T100_traj001_onestep_results.pt"
#     )
#     # path = Path(postprocess_dir_test) / "mMGN_nl4_bs8_hd56_ep5_optadam_schnone_ds7_dr0.5_wd0.0001_lr0.0001_ot0.0001_min_lr1e-08_tr0.8_k0_sn0.001_shT_wlT_enc2_dec2_proc2_mtt1800_td64traj_lhs__rw_lhs_from_SMB0.19_gT2.97e-03__T100_traj002_onestep_results.pt"
#     results = torch.load(path, map_location="cpu")
#     print(results.keys())
#     print(results["gt"].keys())
#     print(results["mesh"]["mesh_pos"].shape)
#     print(results["mesh"]["cells"].shape)


# def rollout(config: Config, test_filepaths, selected_features_x, selected_features_y):
#     model_dir = config.data.root_dir / config.data.model_subdir
#     postprocess_dir_test = config.data.root_dir / config.data.test_subdir

#     # Define the path to the model checkpoint
#     model_name = "mMGN_nl4_bs8_hd56_ep5_optadam_schnone_ds7_dr0.5_wd0.0001_lr0.0001_ot0.0001_min_lr1e-08_tr0.8_k0_sn0.001_shT_wlT_enc2_dec2_proc2_mtt1800_td64traj_lhs.pt"
#     # model_name = "mMGN_nl4_bs8_hd56_ep500_optadam_schplateau_ds5_dr0.5_wd0.0001_lr0.001_ot0.0001_min_lr1e-08_tr0.8_k0_shT_sbT_enc2_dec2_proc2_mtt100000_td8km_SMB.pt"
#     # model_name = "mMGN_nl4_bs8_hd56_ep5_optadam_schnone_ds7_dr0.5_wd0.0001_lr0.0001_ot0.0001_min_lr1e-08_tr0.8_k0_sn0.001_shT_wlT_enc2_dec2_proc2_mtt1800_td64traj_lhs.pt"
#     model_path = model_dir / model_name

#     device = config.model.device  # TODO(tvl) remove forwarding var?

#     # Build model
#     model_config, args_test = args_from_model_name(model_path.name)
#     model = NetworkFactory.create_network(
#         config,
#         num_input_nodes=train_dataset[0].x.shape[-1],
#         num_input_edges=train_dataset[0].edge_attr.shape[-1],
#         num_output_dim=train_dataset[0].y.shape[-1],
#         args=args_test,
#         device=device,
#     ).to(device)

#     # Load model weights
#     model.load_state_dict(torch.load(model_path, map_location=device))

#     # Load normalization stats
#     stats_path = model_path.with_suffix("").name + "_stats.pt"
#     stats = torch.load(model_dir / stats_path)[:6]
#     mean_vec_x, std_vec_x, mean_vec_edge, std_vec_edge, mean_vec_y, std_vec_y = [s.to(device) for s in stats]

#     # Set model to evaluation mode
#     model.eval()

#     # Check metadata
#     num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

#     for fp in test_filepaths:
#         fp = Path(fp)

#         test_dataset = torch.load(fp, weights_only=False)
#         test_dataset = select_k_and_features(test_dataset, args_test.k, selected_features_x, selected_features_y)

#         timesteps = len(test_dataset)

#         const_edge_index = test_dataset[0].edge_index.detach().cpu()
#         const_cells = test_dataset[0].cells.detach().cpu()
#         const_mesh_pos = test_dataset[0].mesh_pos.detach().cpu()

#         data = test_dataset[0].to(device)

#         # Initialize storage for predictions, ground truth, errors and test time
#         all_x_t_next, all_y_pred, all_y_pred_norm = [], [], []
#         all_x_t_next_gt, all_y_gt, all_y_gt_norm = [], [], []
#         all_se_y_norm, all_ae_y, all_ae_x = [], [], []
#         all_test_time = []

#         # Store initial condition (t = 0)
#         x_init = test_dataset[0].x[:, -1, :3].detach().cpu()
#         y_init = test_dataset[0].y.detach().cpu()

#         with torch.no_grad():
#             for t in tqdm(range(timesteps - 1), desc=f"Testing ({fp.stem}"):  # f"Testing ({run_name}) - {fp.stem}"):
#                 # Extract current state
#                 x_t = data.x[:, -1, :3]  # [N,3]

#                 # Make predictions for y and next state
#                 y_pred_norm = model(data, mean_vec_x, std_vec_x, mean_vec_edge, std_vec_edge)
#                 y_pred = _unnormalize(y_pred_norm, mean_vec_y, std_vec_y)
#                 x_tp1 = x_t + dt * y_pred

#                 # Compute ground truth for y and next state
#                 y_gt = test_dataset[t].y.to(device)
#                 y_gt_norm = _normalize(y_gt, mean_vec_y, std_vec_y)
#                 x_tp1_gt = test_dataset[t + 1].x[:, -1, :3].to(device)

#                 # Compute errors
#                 se_y_norm = (y_pred_norm - y_gt_norm) ** 2
#                 ae_y = (y_pred - y_gt).abs()
#                 ae_x = (x_tp1 - x_tp1_gt).abs()

#                 # Prepare input for next step
#                 data_next = test_dataset[t + 1].clone().to(device)
#                 data_next.x[:, -1, :3] = x_tp1
#                 data = data_next

#                 # Store results for this timestep (CPU)
#                 all_x_t_next.append(x_tp1.detach().cpu())
#                 all_y_pred_norm.append(y_pred_norm.detach().cpu())
#                 all_y_pred.append(y_pred.detach().cpu())

#                 all_x_t_next_gt.append(x_tp1_gt.detach().cpu())
#                 all_y_gt_norm.append(y_gt_norm.detach().cpu())
#                 all_y_gt.append(y_gt.detach().cpu())

#                 all_se_y_norm.append(se_y_norm.detach().cpu())
#                 all_ae_y.append(ae_y.detach().cpu())
#                 all_ae_x.append(ae_x.detach().cpu())

#                 all_test_time.append(torch.tensor(t * dt))

#         # Package results
#         results = {
#             # initial condition (needed for plots)
#             "x_init": x_init,
#             "y_init": y_init,
#             # predictions
#             "x_t_next": torch.stack(all_x_t_next, dim=0),
#             "y_pred_norm": torch.stack(all_y_pred_norm, dim=0),
#             "y_pred": torch.stack(all_y_pred, dim=0),
#             # ground truth
#             "x_t_next_gt": torch.stack(all_x_t_next_gt, dim=0),
#             "y_gt_norm": torch.stack(all_y_gt_norm, dim=0),
#             "y_gt": torch.stack(all_y_gt, dim=0),
#             # errors
#             "se_y_norm": torch.stack(all_se_y_norm, dim=0),  # [T-1, N, out_dim]
#             "ae_y": torch.stack(all_ae_y, dim=0),  # [T-1, N, out_dim]
#             "ae_x": torch.stack(all_ae_x, dim=0),  # [T-1, N, 3]
#             # constants (saved once)
#             "edge_index": const_edge_index,  # [2, E]
#             "cells": const_cells,  # [Nc, 3]
#             "mesh_pos": const_mesh_pos,  # [N, 2]
#             # metadata
#             "test_time": torch.stack(all_test_time, dim=0),
#             "dt": dt,
#             "num_trainable_params": num_trainable_params,
#             "model_name": model_name,
#         }

#         # Save
#         out_path = (
#             Path(postprocess_dir_test) / f"{model_path.with_suffix('').name}__{fp.stem}_rollout_saved.pt"
#         )  # TODO(tvl) should probably save to another directory instead of with some suffix A: yes, but check new implementation
#         torch.save(results, out_path)
#         print("Saved to:", out_path)


# # Testing...
# if __name__ == "__main__":
#     print("exec main")
#     config = Config.from_yaml("tests/icegraph_model_config.yaml")
#     reset_seeds(config)

#     (
#         test_filepaths,
#         dt,
#         selected_features_x,
#         selected_features_y,
#         train_dataset,
#         val_dataset,
#         stats_list,
#         train_count,
#     ) = pre_process(config)
#     call_train(config, train_dataset, val_dataset, config.model.device, stats_list, train_count, args)
#     infer_single_step(config, test_filepaths, store_time=False)
#     check_output(config)
#     rollout(
#         config, test_filepaths, selected_features_x, selected_features_y
#     )  # TODO(tvl) make it so pre_process stores output to read later? A: yes

#     test_path = config.data.root_dir / "results_test"
#     gt_path = config.data.root_dir / "results_small"
#     command = ["./tests/compare.sh", test_path, gt_path]
#     process = subprocess.run(command, capture_output=True)
#     sout = f"{process.stdout}".replace("\\n", "\n")
#     print(sout)
#     print(f"exit code: {process.returncode}")

#     # dataset_dir = config.data.root_dir / config.data.mesh_subdir
#     # model_dir = config.data.root_dir / config.data.model_subdir
#     # checkpoint_dir = config.data.root_dir / config.data.checkpoint_subdir
#     # postprocess_dir_train = config.data.root_dir / config.data.train_subdir
#     # postprocess_dir_test = config.data.root_dir / config.data.test_subdir
#     # pretrained_filename: './mMGN_nl4_bs8_hd56_ep100_optadam_schnone_ds7_dr0.5_wd0.0001_lr0.0001_ot0.0001_min_lr1e-08_tr0.8_k0_shT_enc2_dec2_proc2_mtt3600_td320_datasets_with_noise.pt',
