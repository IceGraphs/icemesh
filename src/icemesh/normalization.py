"""### 3.3 Normalization.

All normalization statistics are computed from the training split only.

- **Node features:** mean and standard deviation per channel over all
  nodes, using only the current (last) input time step. Encoding
  channels are included in the statistics but never normalized
  (`normalize_node_features`).
- **Edge features:** mean and standard deviation of `[dx, dy,
  distance]`.
- **Targets:** mean and standard deviation of the three target channels.

Standard deviations are clamped to at least `eps` to avoid division by
zero.

The statistics are passed around as a list `[mean_x, std_x, mean_edge,
std_edge, mean_y, std_y, counts]` (the format of the metadata file) and,
on the compute device, as a dictionary created by `stats_to_device`.
"""

import warnings
import torch


def _compute_stats(data_list, eps=1e-8):
    """Compute graph features.

    Compute the featurewise mean and standard deviation of the node
    features (x), edge features (edge_attr) and targets (y), pooled over
    all graphs.

    Node features with a time dimension [N, T, F] use only the last
    (current) time step. Sums are accumulated in float64, so no large
    concatenated tensors are needed.

    Args:
        data_list: Iterable of PyG Data objects (for example a
            TrajectoryWindowDataset).
        eps: Lower bound of the standard deviations.

    Returns:
        (mean_x, std_x, mean_edge, std_edge, mean_y, std_y, counts) with
        counts = {"x": n_x, "e": n_edge, "y": n_y}.

    Used by: compute_training_stats.
    """
    keys = ("x", "e", "y")
    sums = dict.fromkeys(keys)
    sqsums = dict.fromkeys(keys)
    counts_new = dict.fromkeys(keys, 0)

    def accumulate(key, tensor):
        tensor = tensor.reshape(-1, tensor.shape[-1]).double()

        if sums[key] is None:
            sums[key] = torch.zeros(tensor.shape[-1], dtype=torch.float64)
            sqsums[key] = torch.zeros(tensor.shape[-1], dtype=torch.float64)

        sums[key] += tensor.sum(dim=0)
        sqsums[key] += tensor.pow(2).sum(dim=0)
        counts_new[key] += tensor.shape[0]

    for i, data in enumerate(data_list):
        try:
            if getattr(data, "x", None) is not None:
                x = data.x

                # Time series of node features: only the current time
                # step
                if x.dim() == 3:
                    x = x[:, -1, :]

                accumulate("x", x)

            if getattr(data, "edge_attr", None) is not None:
                accumulate("e", data.edge_attr)

            if getattr(data, "y", None) is not None:
                accumulate("y", data.y)

        except Exception as exc:
            warnings.warn(f"Skipping data point {i} due to error: {exc}", stacklevel=1)

    if any(counts_new[key] == 0 for key in keys):
        raise ValueError("Missing required data in dataset (x, edge_attr, or y).")

    # Statistics of the new data (population variance)
    mean_new, var_new = {}, {}

    for key in keys:
        n = counts_new[key]
        mean = sums[key] / n
        var = (sqsums[key] / n - mean.pow(2)).clamp(min=0.0)
        mean_new[key], var_new[key] = mean.float(), var.float()

    return (
        mean_new["x"],
        var_new["x"].sqrt().clamp(min=eps),
        mean_new["e"],
        var_new["e"].sqrt().clamp(min=eps),
        mean_new["y"],
        var_new["y"].sqrt().clamp(min=eps),
        dict(counts_new),
    )


def _normalize(tensor, mean_vec, std_vec):
    """Normalize featurewise along the last dimension.

    The computation is (tensor - mean) / std.

    `mean_vec` and `std_vec` have shape [F] with F = tensor.shape[-1];
    any leading dimensions are broadcast.

    Used by: normalize_node_features, MeshGraphNet, loss_terms,
    evaluate_single_step_trajectory, evaluate_rollout_trajectory.
    """
    return (tensor - mean_vec) / std_vec


def _unnormalize(tensor, mean_vec, std_vec):
    """Inverse of normalize: tensor * std + mean.

    Used by: loss_terms, rollout_squared_errors,
    evaluate_single_step_trajectory, evaluate_rollout_trajectory.
    """
    return tensor * std_vec + mean_vec


def _normalize_node_features(x, mean_vec_x, std_vec_x, encoding_blocks):
    """Normalize node features [..., F].

    Specifically the features that end with categorical encoding blocks.

    The continuous channels are normalized. Every used encoding block is
    appended unchanged and every unused block is dropped, so the model
    does not see it. Without encoding channels all features are
    normalized.

    Args:
        x: Node features [..., F].
        mean_vec_x: Mean of at least the F - C continuous channels (C =
            number of encoding channels).
        std_vec_x: Standard deviation of at least the F - C continuous
            channels (C = number of encoding channels).
        encoding_blocks: Output of node_encoding_blocks(args).

    Returns:
        Model input [..., F'] with F' = node_input_dim(F, args).

    Used by: MeshGraphNet.forward, CNN.forward.
    """
    F = x.shape[-1]
    C = 0

    for name, num_channels, used in encoding_blocks:
        if num_channels < 0:
            raise ValueError(f"The {name} block cannot have {num_channels} channels")

        if used and num_channels == 0:
            raise ValueError(
                f"The {name} block is used, so it needs a positive number of channels"
            )

        C += num_channels

    if C >= F:
        raise ValueError(
            f"{C} encoding channels leave no continuous features in {F} node features"
        )

    # Encodings are never normalized, so the statistics only need to
    # cover the continuous channels
    if mean_vec_x.shape[0] < F - C:
        raise ValueError(
            f"Normalization statistics have {mean_vec_x.shape[0]} node features but data.x "
            f"has {F - C} continuous features"
        )

    if C == 0:
        return _normalize(x, mean_vec_x, std_vec_x)

    parts = [_normalize(x[..., : F - C], mean_vec_x[: F - C], std_vec_x[: F - C])]
    start = F - C

    for _, num_channels, used in encoding_blocks:
        if used:
            # Keep the categorical encodings unchanged
            parts.append(x[..., start : start + num_channels])

        start += num_channels

    return torch.cat(parts, dim=-1)


def _stats_to_device(stats_list, device):
    """Move the statistics to a device.

    Convert the statistics list [mean_x, std_x, mean_edge, std_edge,
    mean_y, std_y, counts] to a dictionary of tensors on `device` with
    the keys mean_x, std_x, mean_edge, std_edge, mean_y and std_y.

    Used by: train, prepare_model_for_inference.
    """
    names = ("mean_x", "std_x", "mean_edge", "std_edge", "mean_y", "std_y")

    return {
        name: tensor.to(device)
        for name, tensor in zip(names, stats_list[:6], strict=True)
    }
