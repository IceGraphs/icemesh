"""Mesh evaluation metrics."""

import numpy as np
import torch
from scipy.spatial import cKDTree
from icemesh.nb_constants import H_IDX
from icemesh.nb_constants import RHO_ICE
from icemesh.nb_constants import RHO_OCEAN
from icemesh.nb_constants import SEA_LEVEL
from icemesh.nb_targets import _height_above_flotation


def _barycentric_interpolate(node_values, vertex_index, barycentric_weights):
    """Interpolate node values [N] or [N, F].

    To evaluation points with barycentric weights.

    On the device of `node_values`.

    Args:
        node_values: Values at the model nodes.
        vertex_index: [P, 3] model nodes surrounding every evaluation
            point.
        barycentric_weights: [P, 3] weights of these nodes.

    Returns:
        Values at the evaluation points, [P] or [P, F].

    Used by: evaluate_rollout_trajectory.
    """
    squeeze_output = False

    if node_values.ndim == 1:
        node_values = node_values.unsqueeze(-1)
        squeeze_output = True

    if node_values.ndim != 2:
        raise ValueError(
            "node_values must have shape [num_nodes] or [num_nodes, num_features]"
        )

    vertex_index = vertex_index.to(node_values.device)
    barycentric_weights = barycentric_weights.to(
        device=node_values.device, dtype=node_values.dtype
    )

    # Weighted sum over the three surrounding nodes
    interpolated_values = (
        node_values[vertex_index] * barycentric_weights.unsqueeze(-1)
    ).sum(dim=1)

    return interpolated_values.squeeze(-1) if squeeze_output else interpolated_values


def _barycentric_interpolate_time_series(
    node_values, vertex_index, barycentric_weights
):
    """Interpolate a node time series [T, N, F].

    To evaluation points, on the CPU.

    Args:
        node_values: [T, N, F] values at the model nodes.
        vertex_index: [P, 3] model nodes surrounding every evaluation
            point.
        barycentric_weights: [P, 3] weights of these nodes.

    Returns:
        [T, P, F] values at the evaluation points.

    Used by: evaluate_single_step_trajectory,
    evaluate_rollout_trajectory.
    """
    node_values = node_values.detach().cpu()

    if node_values.ndim != 3:
        raise ValueError(
            f"Expected node_values with shape [T, N, F], received {tuple(node_values.shape)}"
        )

    vertex_index = vertex_index.detach().cpu().long()
    barycentric_weights = barycentric_weights.detach().cpu().to(dtype=node_values.dtype)

    vertex_values = node_values[:, vertex_index, :]  # [T, P, 3, F]
    weights = barycentric_weights.unsqueeze(0).unsqueeze(-1)  # [1, P, 3, 1]

    return (vertex_values * weights).sum(dim=2)


def _area_weighted_mean(values, point_area_weights):
    """Compute the area-weighted mean.

    Over the first dimension (evaluation points) of `values`, with
    weights normalized to a sum of one.

    Used by: calculate_area_weighted_errors.
    """
    if values.shape[0] != point_area_weights.shape[0]:
        raise ValueError(
            f"The number of sampled values and area weights differs: {values.shape[0]} versus {point_area_weights.shape[0]}"
        )

    weights = point_area_weights.to(device=values.device, dtype=values.dtype)
    weights = weights / weights.sum()

    while weights.ndim < values.ndim:
        weights = weights.unsqueeze(-1)

    return (values * weights).sum(dim=0)


def _calculate_area_weighted_errors(prediction, target, point_area_weights):
    """Compute pointwise and area-weighted errors.

    Of one time step [P, F].

    On the device and in the dtype of the inputs.

    Returns:
        Dictionary with squared_error [P, F], absolute_error [P, F],
        rmse [F] and mae [F].

    Used by: evaluate_rollout_trajectory.
    """
    difference = prediction - target
    squared_error = difference.square()
    absolute_error = difference.abs()

    return {
        "squared_error": squared_error,
        "absolute_error": absolute_error,
        "rmse": torch.sqrt(_area_weighted_mean(squared_error, point_area_weights)),
        "mae": _area_weighted_mean(absolute_error, point_area_weights),
    }


def _area_weighted_errors_over_points(prediction, target, point_area_weights):
    """Compute pointwise and area-weighted errors.

    Of a time series [T, P, F].

    In float64 on the CPU.

    Returns:
        (squared error [T, P, F], absolute error [T, P, F],
        area-weighted RMSE [T, F], area-weighted MAE [T, F]).

    Used by: evaluate_single_step_trajectory, evaluation_metrics.
    """
    prediction = prediction.detach().cpu().double()
    target = target.detach().cpu().double()

    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction and target shapes differ: {tuple(prediction.shape)} versus {tuple(target.shape)}"
        )

    if prediction.ndim != 3:
        raise ValueError("Expected prediction and target with shape [T, P, F]")

    point_area_weights = point_area_weights.detach().cpu().double()

    if point_area_weights.numel() != prediction.shape[1]:
        raise ValueError(
            f"Expected {prediction.shape[1]} point weights, received {point_area_weights.numel()}"
        )

    # Normalized weights, broadcast over time and features
    normalized_weights = (point_area_weights / point_area_weights.sum()).reshape(
        1, -1, 1
    )

    difference = prediction - target
    squared_error = difference.square()
    absolute_error = difference.abs()

    area_weighted_rmse = torch.sqrt((normalized_weights * squared_error).sum(dim=1))
    area_weighted_mae = (normalized_weights * absolute_error).sum(dim=1)

    return squared_error, absolute_error, area_weighted_rmse, area_weighted_mae


# Regions of the per-region errors (section 3.12), in this order in the
# result arrays
EVALUATION_REGIONS = ("grounded", "grounding_line", "floating")


def _thickness_above_flotation(bed, h):
    """Compute the ice thickness above flotation.

    This is max(h - max(sea level - b, 0) rho_ocean / rho_ice, 0): the
    part of the ice column that contributes to sea level when it melts.

    Used by: integrated_ice_quantities.
    """
    return torch.clamp(
        h - torch.clamp(SEA_LEVEL - bed, min=0.0) * RHO_OCEAN / RHO_ICE, min=0.0
    )


def _centreline_grounding_line(h, bed, points, tolerance=1.0):
    """Return the grounding-line position along the centreline.

    For every time step.

    These include: the first transition from grounded (HAF > 0) to
    floating ice when moving in +x along the nodes with the smallest y,
    linearly interpolated between the two nodes. NaN when the centreline
    has no such transition.

    Args:
        h: Thickness [T, P] at the reference nodes.
        bed: Bedrock [T, P] at the reference nodes.
        points: Reference node coordinates [P, 2].
        tolerance: Distance from the smallest y within which a node
            belongs to the centreline [m].

    Returns:
        float64 tensor [T] in metres.

    Used by: integrated_ice_quantities.
    """
    points = points.detach().cpu().double()
    on_line = (points[:, 1] - points[:, 1].min()).abs() <= tolerance
    line_index = torch.nonzero(on_line).squeeze(1)
    line_index = line_index[torch.argsort(points[line_index, 0])]
    x_line = points[line_index, 0]

    haf = _height_above_flotation(
        bed[:, line_index].double(), h[:, line_index].double()
    )  # [T, L]
    positions = torch.full((haf.shape[0],), float("nan"), dtype=torch.float64)

    for t in range(haf.shape[0]):
        transitions = torch.nonzero((haf[t, :-1] > 0) & (haf[t, 1:] <= 0)).squeeze(1)

        if transitions.numel() > 0:
            i = int(transitions[0])
            fraction = haf[t, i] / (haf[t, i] - haf[t, i + 1])
            positions[t] = x_line[i] + fraction * (x_line[i + 1] - x_line[i])

    return positions


def _integrated_ice_quantities(h, bed, points, point_area_weights):
    """Compute the integrated quantities of every time step.

    At the reference nodes.

    These include: volume above flotation (sum of area times thickness
    above flotation), grounded area (HAF > 0) and the centreline
    grounding-line position. Volumes and areas refer to the modelled
    domain.

    Args:
        h: Thickness [T, P].
        bed: Bedrock [T, P].
        points: Reference node coordinates [P, 2].
        point_area_weights: Area represented by every reference node [P]
            in m2.

    Returns:
        Dictionary with volume_above_flotation [T] (m3), grounded_area
        [T] (m2) and grounding_line_x [T] (m), float64.

    Used by: evaluation_metrics, reference_quantities.
    """
    h = h.detach().cpu().double()
    bed = bed.detach().cpu().double()
    weights = point_area_weights.detach().cpu().double()

    grounded = _height_above_flotation(bed, h) > 0

    return {
        "volume_above_flotation": (_thickness_above_flotation(bed, h) * weights).sum(
            dim=-1
        ),
        "grounded_area": (grounded.double() * weights).sum(dim=-1),
        "grounding_line_x": _centreline_grounding_line(h, bed, points),
    }


def _evaluation_region_masks(h, bed, points, band):
    """Assign every reference node to one region per time step.

    From the true state.

    These include: "grounding_line" (within `band` metres of a node of
    the opposite kind, grounded or floating), "grounded" (HAF > 0,
    outside the band) and "floating" (outside the band). Without
    grounding line the band is empty.

    Args:
        h: True thickness [T, P].
        bed: True bedrock [T, P].
        points: Reference node coordinates [P, 2].
        band: Half-width of the grounding-line zone in metres.

    Returns:
        Boolean tensor [T, R, P] in the order of EVALUATION_REGIONS.

    Used by: evaluate_single_step_trajectory,
    evaluate_rollout_trajectory.
    """
    points_numpy = points.detach().cpu().double().numpy()
    grounded = (
        _height_above_flotation(bed.detach().cpu().double(), h.detach().cpu().double())
        > 0
    ).numpy()
    masks = np.zeros(
        (grounded.shape[0], len(EVALUATION_REGIONS), grounded.shape[1]), dtype=bool
    )

    for t in range(grounded.shape[0]):
        g = grounded[t]
        distance = np.full(g.shape, np.inf)

        # Distance of every node to the nearest node of the opposite
        # kind
        if g.any() and (~g).any():
            distance[g] = cKDTree(points_numpy[~g]).query(points_numpy[g], k=1)[0]
            distance[~g] = cKDTree(points_numpy[g]).query(points_numpy[~g], k=1)[0]

        zone = distance <= band
        masks[t, 0] = g & ~zone
        masks[t, 1] = zone
        masks[t, 2] = ~g & ~zone

    return torch.from_numpy(masks)


def _area_weighted_region_errors(prediction, target, point_area_weights, region_masks):
    """Compute the area-weighted RMSE and MAE.

    Per time step, region and channel.

    Regions without nodes in a time step give NaN.

    Args:
        prediction: [T, P, F] at the reference nodes.
        target: [T, P, F] at the reference nodes.
        point_area_weights: [P].
        region_masks: Boolean [T, R, P] from evaluation_region_masks.

    Returns:
        (rmse [T, R, F], mae [T, R, F]) in float64.

    Used by: evaluation_metrics.
    """
    difference = prediction.detach().cpu().double() - target.detach().cpu().double()
    weights = (
        region_masks.double() * point_area_weights.detach().cpu().double()
    )  # [T, R, P]
    total = weights.sum(dim=-1, keepdim=True)  # [T, R, 1]
    total = torch.where(total > 0, total, torch.full_like(total, float("nan")))

    rmse = torch.sqrt(
        torch.einsum("trp,tpf->trf", weights, difference.square()) / total
    )
    mae = torch.einsum("trp,tpf->trf", weights, difference.abs()) / total

    return rmse, mae


def _evaluation_metrics(
    prediction, target, bed, points, point_area_weights, region_masks
):
    """Compute the comparison metrics.

    Of predicted states against the true states at the reference nodes.

    These include: area-weighted RMSE and MAE of u, v, h over the whole
    domain and per region, and the integrated quantities of the
    predicted thickness. Used in the same way for the model, the
    interpolation floor and the baselines, so that all are comparable.

    Args:
        prediction: States u, v, h [T, P, 3] at the reference nodes.
        target: States u, v, h [T, P, 3] at the reference nodes.
        bed: True bedrock [T, P].
        points: Reference node coordinates [P, 2].
        point_area_weights: [P].
        region_masks: Boolean [T, R, P].

    Returns:
        Dictionary with rmse_x_area_interp and mae_x_area_interp [T, 3],
        rmse_x_region and mae_x_region [T, R, 3],
        volume_above_flotation, grounded_area and grounding_line_x [T].

    Used by: evaluate_single_step_trajectory,
    evaluate_rollout_trajectory.
    """
    prediction = prediction.detach().cpu().double()
    target = target.detach().cpu().double()

    _, _, rmse, mae = _area_weighted_errors_over_points(
        prediction, target, point_area_weights
    )
    rmse_region, mae_region = _area_weighted_region_errors(
        prediction, target, point_area_weights, region_masks
    )

    return {
        "rmse_x_area_interp": rmse,
        "mae_x_area_interp": mae,
        "rmse_x_region": rmse_region,
        "mae_x_region": mae_region,
        **_integrated_ice_quantities(
            prediction[..., H_IDX], bed, points, point_area_weights
        ),
    }


def _reference_quantities(target, bed, points, point_area_weights, region_masks):
    """Give the reference quantities.

    Return the true integrated quantities and the area of every region
    per time step, for comparison with evaluation_metrics.

    Returns:
        Dictionary with volume_above_flotation, grounded_area,
        grounding_line_x [T], region_area [T, R] (m2) and region_names.

    Used by: evaluate_single_step_trajectory,
    evaluate_rollout_trajectory.
    """
    weights = point_area_weights.detach().cpu().double()

    return {
        **_integrated_ice_quantities(target[..., H_IDX], bed, points, weights),
        "region_area": (region_masks.double() * weights).sum(dim=-1),
        "region_names": list(EVALUATION_REGIONS),
    }


def _constant_tendency_states(current, previous, steps=None):
    """Return the constant-tendency baseline.

    This is the last observed change current - previous is continued.
    Without `steps` one step ahead (current + change, per time step);
    with `steps` the rollout current + k * change for k = 1 ... steps.
    Negative thickness is set to 0.

    Args:
        current: States u, v, h ([T, N, 3], or [N, 3] with steps).
        previous: States u, v, h ([T, N, 3], or [N, 3] with steps).
        steps: Number of rollout steps, or None.

    Returns:
        [T, N, 3] or [steps, N, 3].

    Used by: evaluate_single_step_trajectory,
    evaluate_rollout_trajectory.
    """
    change = current - previous

    if steps is None:
        states = current + change
    else:
        k = torch.arange(1, steps + 1, dtype=current.dtype).reshape(-1, 1, 1)
        states = current.unsqueeze(0) + k * change.unsqueeze(0)

    states = states.clone()
    states[..., H_IDX] = states[..., H_IDX].clamp(min=0.0)

    return states


def _area_weighted_rms(values, node_area_weights):
    """Return the area-weighted root mean square of node values [N].

    Used by: evaluate_rollout_trajectory.
    """
    weights = node_area_weights.to(device=values.device, dtype=values.dtype)
    return torch.sqrt((weights * values.square()).sum() / weights.sum())
