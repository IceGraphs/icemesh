r"""### 3.5 Mesh operators and continuity residual.

The physics loss evaluates the residual of the ice-thickness continuity
equation at every node:

$$ r = \frac{\partial h}{\partial t} + \frac{\partial (uh)}{\partial x}
+ \frac{\partial (vh)}{\partial y} - \left(\mathrm{SMB} - \mathrm{basal\
melt}\right) $$

The flux derivatives are constant per triangle (linear barycentric
interpolation of the nodal values) and are averaged to the nodes with
the triangle areas as weights. The residual is scaled by the standard
deviation of the `dh/dt` target only; no mean is subtracted, because the
residual itself must go to zero.

The flux uses the predicted next state, so the predicted velocities are
constrained as well as `dh/dt`. The basal melt is the melt of the step t
→ t+1, stored per sample as `data.basal_melt` (section 3.7); it is never
a model input.

Kori-ULB data does not satisfy the discrete continuity equation exactly
(yearly forward differences, a different spatial discretization, the
grounding line). `physics_loss_floor` computes the physics loss of the
true targets; the physics loss of a model should approach this floor,
not fall far below it.
"""

import numpy as np
import torch
from icemesh.nb_constants import H_IDX
from icemesh.nb_constants import SMB_IDX
from icemesh.nb_constants import U_IDX
from icemesh.nb_constants import V_IDX


def _compute_triangle_gradients(mesh_pos, face, nodal_field, eps=1e-12):
    """Compute the constant spatial gradients.

    Compute the constant spatial gradient of a nodal field within each
    triangle, using linear barycentric interpolation.

    Args:
        mesh_pos: Node coordinates [num_nodes, 2].
        face: Triangle connectivity [num_triangles, 3].
        nodal_field: Scalar field [num_nodes] or fields [num_nodes,
            num_features].
        eps: Minimum absolute determinant (degenerate triangles).

    Returns:
        Gradients [num_triangles, 2] for a scalar field, or
        [num_triangles, num_features, 2] for several fields.

    Used by: continuity_residual.
    """
    if mesh_pos.ndim != 2 or mesh_pos.shape[1] < 2:
        raise ValueError(
            f"mesh_pos must have shape [num_nodes, 2], received {tuple(mesh_pos.shape)}"
        )

    if face.ndim != 2 or face.shape[1] != 3:
        raise ValueError(
            f"face must have shape [num_triangles, 3], received {tuple(face.shape)}"
        )

    if nodal_field.ndim not in (1, 2):
        raise ValueError(
            f"nodal_field must have shape [num_nodes] or [num_nodes, num_features], received {tuple(nodal_field.shape)}"
        )

    if nodal_field.shape[0] != mesh_pos.shape[0]:
        raise ValueError(
            f"mesh_pos contains {mesh_pos.shape[0]} nodes, but nodal_field contains {nodal_field.shape[0]} values"
        )

    if not mesh_pos.is_floating_point() or not nodal_field.is_floating_point():
        raise TypeError("mesh_pos and nodal_field must use floating-point dtypes")

    # Use the device and dtype of the nodal field for all calculations
    face = face.to(device=nodal_field.device, dtype=torch.long)
    mesh_pos = mesh_pos.to(device=nodal_field.device, dtype=nodal_field.dtype)

    if face.numel() > 0:
        minimum_index = int(face.min().item())
        maximum_index = int(face.max().item())

        if minimum_index < 0 or maximum_index >= mesh_pos.shape[0]:
            raise IndexError(
                f"face contains node indices outside the valid range [0, {mesh_pos.shape[0] - 1}]"
            )

    # Coordinates of the three vertices of every triangle
    triangle_positions = mesh_pos[face, :2]

    x1, y1 = triangle_positions[:, 0, 0], triangle_positions[:, 0, 1]
    x2, y2 = triangle_positions[:, 1, 0], triangle_positions[:, 1, 1]
    x3, y3 = triangle_positions[:, 2, 0], triangle_positions[:, 2, 1]

    # Twice the signed triangle area
    determinant = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)

    # Replace near-zero determinants while keeping their sign
    determinant_sign = torch.where(
        determinant < 0, -torch.ones_like(determinant), torch.ones_like(determinant)
    )
    safe_determinant = torch.where(
        determinant.abs() < eps, determinant_sign * eps, determinant
    )

    triangle_values = nodal_field[face]

    if nodal_field.ndim == 1:
        # Scalar field: values [num_triangles, 3]
        f1, f2, f3 = triangle_values[:, 0], triangle_values[:, 1], triangle_values[:, 2]

        dfdx = (f1 * (y2 - y3) + f2 * (y3 - y1) + f3 * (y1 - y2)) / safe_determinant
        dfdy = (f1 * (x3 - x2) + f2 * (x1 - x3) + f3 * (x2 - x1)) / safe_determinant

        return torch.stack([dfdx, dfdy], dim=-1)

    # Several fields: values [num_triangles, 3, num_features]
    f1, f2, f3 = (
        triangle_values[:, 0, :],
        triangle_values[:, 1, :],
        triangle_values[:, 2, :],
    )

    dfdx = (
        f1 * (y2 - y3).unsqueeze(1)
        + f2 * (y3 - y1).unsqueeze(1)
        + f3 * (y1 - y2).unsqueeze(1)
    ) / safe_determinant.unsqueeze(1)
    dfdy = (
        f1 * (x3 - x2).unsqueeze(1)
        + f2 * (x1 - x3).unsqueeze(1)
        + f3 * (x2 - x1).unsqueeze(1)
    ) / safe_determinant.unsqueeze(1)

    return torch.stack([dfdx, dfdy], dim=-1)


def _compute_triangle_areas(mesh_pos, face, eps=1e-12):
    """Compute the absolute area of every triangle.

    Compute the absolute area of every triangle of a two-dimensional
    mesh and raise an error for degenerate triangles (area < eps).

    Args:
        mesh_pos: Node coordinates [num_nodes, 2].
        face: Triangle connectivity [num_triangles, 3].
        eps: Minimum permitted triangle area.

    Returns:
        Triangle areas [num_triangles].

    Used by: continuity_residual.
    """
    if mesh_pos.ndim != 2 or mesh_pos.shape[1] < 2:
        raise ValueError(
            f"mesh_pos must have shape [num_nodes, 2], received {tuple(mesh_pos.shape)}"
        )

    if face.ndim != 2 or face.shape[1] != 3:
        raise ValueError(
            f"face must have shape [num_triangles, 3], received {tuple(face.shape)}"
        )

    if not mesh_pos.is_floating_point():
        raise TypeError("mesh_pos must use a floating-point dtype")

    if eps <= 0:
        raise ValueError(f"eps must be positive, received {eps}")

    face = face.to(device=mesh_pos.device, dtype=torch.long)

    if face.numel() > 0:
        minimum_index = int(face.min().item())
        maximum_index = int(face.max().item())

        if minimum_index < 0 or maximum_index >= mesh_pos.shape[0]:
            raise IndexError(
                f"face contains node indices outside the valid range [0, {mesh_pos.shape[0] - 1}]"
            )

    triangle_positions = mesh_pos[face, :2]

    edge_01 = triangle_positions[:, 1, :] - triangle_positions[:, 0, :]
    edge_02 = triangle_positions[:, 2, :] - triangle_positions[:, 0, :]

    # The absolute two-dimensional cross product equals twice the
    # triangle area
    twice_signed_area = edge_01[:, 0] * edge_02[:, 1] - edge_01[:, 1] * edge_02[:, 0]
    triangle_areas = 0.5 * twice_signed_area.abs()

    degenerate_mask = triangle_areas < eps

    if torch.any(degenerate_mask):
        raise ValueError(
            f"Found {int(degenerate_mask.sum().item())} degenerate triangles with areas smaller than {eps}"
        )

    return triangle_areas


def _average_triangle_values_to_nodes(
    num_nodes, face, tri_values, triangle_areas=None, eps=1e-12
):
    """Transfer triangle values to the nodes.

    Transfer triangle values to the nodes by averaging over all incident
    triangles, weighted by area when `triangle_areas` is given and
    equally otherwise. Nodes without incident triangles receive zero.

    Args:
        num_nodes: Number of graph nodes.
        face: Triangle connectivity [num_triangles, 3].
        tri_values: Triangle values [num_triangles] or [num_triangles,
            num_features].
        triangle_areas: Optional areas [num_triangles] or
            [num_triangles, 1].
        eps: Minimum denominator.

    Returns:
        Node values [num_nodes] or [num_nodes, num_features].

    Used by: continuity_residual.
    """
    if num_nodes < 1:
        raise ValueError(f"num_nodes must be positive, received {num_nodes}")

    if face.ndim != 2 or face.shape[1] != 3:
        raise ValueError(
            f"face must have shape [num_triangles, 3], received {tuple(face.shape)}"
        )

    if tri_values.ndim not in (1, 2):
        raise ValueError(
            f"tri_values must have shape [T] or [T, F], received {tuple(tri_values.shape)}"
        )

    if face.shape[0] != tri_values.shape[0]:
        raise ValueError(
            f"face contains {face.shape[0]} triangles, but tri_values contains {tri_values.shape[0]} values"
        )

    if not tri_values.is_floating_point():
        raise TypeError("tri_values must use a floating-point dtype")

    face = face.to(device=tri_values.device, dtype=torch.long)

    if face.numel() > 0:
        minimum_index = int(face.min().item())
        maximum_index = int(face.max().item())

        if minimum_index < 0 or maximum_index >= num_nodes:
            raise IndexError(
                f"face contains node indices outside the valid range [0, {num_nodes - 1}]"
            )

    # Scalar values are handled as [T, 1]
    input_was_scalar = tri_values.ndim == 1
    tri_values_2d = tri_values.unsqueeze(dim=1) if input_was_scalar else tri_values

    num_triangles = face.shape[0]
    num_features = tri_values_2d.shape[1]

    if triangle_areas is None:
        weights = torch.ones(
            (num_triangles, 1), dtype=tri_values.dtype, device=tri_values.device
        )
    else:
        weights = triangle_areas.to(
            device=tri_values.device, dtype=tri_values.dtype
        ).reshape(-1, 1)

        if weights.shape[0] != num_triangles:
            raise ValueError(
                f"triangle_areas contains {weights.shape[0]} values, but face contains {num_triangles} triangles"
            )

        if torch.any(weights < 0):
            raise ValueError("triangle_areas must be non-negative")

    node_sum = torch.zeros(
        (num_nodes, num_features), dtype=tri_values.dtype, device=tri_values.device
    )
    node_weight = torch.zeros(
        (num_nodes, 1), dtype=tri_values.dtype, device=tri_values.device
    )

    weighted_values = tri_values_2d * weights

    # Every triangle contributes its value and weight to each of its
    # vertices
    for vertex_index in range(3):
        node_indices = face[:, vertex_index]
        node_sum.index_add_(0, node_indices, weighted_values)
        node_weight.index_add_(0, node_indices, weights)

    node_values = node_sum / node_weight.clamp_min(eps)

    return node_values[:, 0] if input_was_scalar else node_values


def _continuity_residual(data, dhdt, next_state=None):
    """Compute the residual of the ice-thickness continuity equation.

    Compute the residual of the ice-thickness continuity equation at
    every node:
        r = dh/dt + d(uh)/dx + d(vh)/dy - (SMB - basal melt)

    Args:
        data: Sample or batch with x, face, mesh_pos and (newer files)
            basal_melt.
        dhdt: Thickness rate in physical units [num_nodes].
        next_state: Optional [num_nodes, 3] u, v, h at t+1 in physical
            units. When given, the flux uses this (predicted) next
            state, so the predicted velocities enter the residual.
            Without it, the flux uses the current input time step.

    Returns:
        Residual [num_nodes] in m/yr.

    Used by: loss_terms, physics_loss_floor,
    evaluate_rollout_trajectory.
    """
    x_t = data.x[:, -1, :]

    if next_state is None:
        u, v, h = x_t[:, U_IDX], x_t[:, V_IDX], x_t[:, H_IDX]
    else:
        u, v, h = next_state[:, 0], next_state[:, 1], next_state[:, 2]

    # Net source term. The melt of the step is stored separately
    # (data.basal_melt), because input channel 6 holds the melt input.
    source = x_t[:, SMB_IDX] - data.basal_melt

    face = data.face.T.long()
    num_nodes = data.mesh_pos.shape[0]

    # x-derivative of uh and y-derivative of vh per triangle
    duhdx_tri = _compute_triangle_gradients(data.mesh_pos, face, u * h)[:, 0]
    dvhdy_tri = _compute_triangle_gradients(data.mesh_pos, face, v * h)[:, 1]

    triangle_areas = _compute_triangle_areas(mesh_pos=data.mesh_pos, face=face)

    duhdx = _average_triangle_values_to_nodes(
        num_nodes=num_nodes,
        face=face,
        tri_values=duhdx_tri,
        triangle_areas=triangle_areas,
    )
    dvhdy = _average_triangle_values_to_nodes(
        num_nodes=num_nodes,
        face=face,
        tri_values=dvhdy_tri,
        triangle_areas=triangle_areas,
    )

    return dhdt + duhdx + dvhdy - source


def _physics_loss_floor(loader, device, std_vec_y):
    """Compute the physics RMSE.

    Compute the physics RMSE of the true dh/dt targets, scaled like the
    physics loss. The flux uses the true next state, as the physics loss
    uses the predicted next state. A model can only push the physics
    loss below this floor by moving away from the true dh/dt.

    Returns:
        RMSE as a float, or NaN for an empty loader.

    Used by: train.
    """
    total_sse = 0.0
    total_count = 0

    with torch.no_grad():
        for data in loader:
            data = data.to(device)

            # The last target channel is the true dh/dt
            next_state = (
                data.future_states[:, 0, :]
                if getattr(data, "future_states", None) is not None
                else None
            )
            scaled_residual = (
                _continuity_residual(data, data.y[:, -1], next_state=next_state)
                / std_vec_y[-1]
            )

            total_sse += scaled_residual.pow(2).sum().item()
            total_count += scaled_residual.numel()

    if total_count == 0:
        return np.nan

    return float(np.sqrt(total_sse / total_count))
