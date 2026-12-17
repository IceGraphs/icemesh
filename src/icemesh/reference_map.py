"""Reference map utilities."""

from pathlib import Path
import matplotlib.tri as mtri
import netCDF4
import numpy as np
import torch
from scipy.spatial import cKDTree
from icemesh.nb_trajectory_files import _load_trajectory_for_model


def _face_to_triangle_matrix(face):
    """Return triangle connectivity.

    As a CPU long tensor [num_triangles, 3].

    From either the PyG layout [3, num_triangles] or [num_triangles, 3].

    Used by: evaluation_triangle_areas,
    create_reference_node_barycentric_map, load_reference_trajectory,
    evaluation_map_results, evaluate_single_step_trajectory,
    evaluate_rollout_trajectory.
    """
    face = face.detach().cpu().long()

    if face.ndim != 2:
        raise ValueError(
            f"Expected a two-dimensional face tensor, received {tuple(face.shape)}"
        )

    if face.shape[0] == 3:
        return face.T.contiguous()

    if face.shape[1] == 3:
        return face.contiguous()

    raise ValueError(
        f"Cannot determine triangle orientation from face shape {tuple(face.shape)}"
    )


def _evaluation_triangle_areas(mesh_pos, face):
    """Compute the area of every triangle.

    Returned in float64 on the CPU for the evaluation weights.

    Unlike compute_triangle_areas (physics loss), no error is raised for
    degenerate triangles.

    Returns:
        (connectivity [num_triangles, 3], areas [num_triangles]).

    Used by: calculate_nodal_area_weights.
    """
    mesh_pos = mesh_pos.detach().cpu().to(torch.float64)
    triangle_face = _face_to_triangle_matrix(face)

    p0 = mesh_pos[triangle_face[:, 0]]
    p1 = mesh_pos[triangle_face[:, 1]]
    p2 = mesh_pos[triangle_face[:, 2]]

    # The absolute two-dimensional cross product equals twice the area
    twice_area = torch.abs(
        (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
        - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    )

    return triangle_face, 0.5 * twice_area


def _calculate_nodal_area_weights(mesh_pos, face):
    """Compute the area represented by every node.

    Each triangle contributes one third of its area to each of its three
    vertices.

    Returns:
        float64 tensor [num_nodes].

    Used by: create_reference_node_barycentric_map,
    create_identity_reference_map, evaluate_rollout_trajectory.
    """
    mesh_pos = mesh_pos.detach().cpu().to(torch.float64)
    triangle_face, triangle_areas = _evaluation_triangle_areas(
        mesh_pos=mesh_pos, face=face
    )

    node_area_weights = torch.zeros(mesh_pos.shape[0], dtype=torch.float64)
    contribution = triangle_areas / 3.0

    for local_vertex in range(3):
        node_area_weights.index_add_(0, triangle_face[:, local_vertex], contribution)

    return node_area_weights


def _create_reference_node_barycentric_map(
    model_mesh_pos, model_face, reference_mesh_pos, reference_face
):
    """Create a barycentric map.

    Map the nodes of the original regular mesh onto the mesh used by
    the model.

    For every reference node, find the containing triangle of the model
    mesh and its barycentric interpolation weights. Reference nodes
    outside the model triangulation (tiny boundary differences after
    MMG2D remeshing) use the nearest model node. The area weights are
    computed from the original regular mesh.

    Returns:
        Evaluation map with the keys points, triangle_index,
        vertex_index, barycentric_weights, point_area_weights,
        total_domain_area, num_points, sampling_method and outside_mask.

    Used by: evaluation_reference_map.
    """
    model_mesh_pos = model_mesh_pos.detach().cpu().to(torch.float64)
    reference_mesh_pos = reference_mesh_pos.detach().cpu().to(torch.float64)
    model_face = _face_to_triangle_matrix(model_face)

    # Triangle of the model mesh that contains every reference node (-1:
    # outside)
    triangulation = mtri.Triangulation(
        model_mesh_pos[:, 0].numpy(),
        model_mesh_pos[:, 1].numpy(),
        triangles=model_face.numpy(),
    )

    triangle_index_numpy = np.asarray(
        triangulation.get_trifinder()(
            reference_mesh_pos[:, 0].numpy(), reference_mesh_pos[:, 1].numpy()
        ),
        dtype=np.int64,
    )

    outside_numpy = triangle_index_numpy < 0

    safe_triangle_index = triangle_index_numpy.copy()
    safe_triangle_index[outside_numpy] = 0

    triangle_index = torch.from_numpy(triangle_index_numpy).long()
    vertex_index = model_face[torch.from_numpy(safe_triangle_index).long()].clone()

    # Barycentric weights of every reference node in its triangle
    a = model_mesh_pos[vertex_index[:, 0]]
    b = model_mesh_pos[vertex_index[:, 1]]
    c = model_mesh_pos[vertex_index[:, 2]]
    p = reference_mesh_pos

    denominator = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (
        a[:, 1] - c[:, 1]
    )
    denominator = torch.where(
        denominator.abs() < 1.0e-30, torch.ones_like(denominator), denominator
    )

    weight_a = (
        (b[:, 1] - c[:, 1]) * (p[:, 0] - c[:, 0])
        + (c[:, 0] - b[:, 0]) * (p[:, 1] - c[:, 1])
    ) / denominator
    weight_b = (
        (c[:, 1] - a[:, 1]) * (p[:, 0] - c[:, 0])
        + (a[:, 0] - c[:, 0]) * (p[:, 1] - c[:, 1])
    ) / denominator
    weight_c = 1.0 - weight_a - weight_b

    barycentric_weights = torch.stack([weight_a, weight_b, weight_c], dim=1)

    # Nearest model node for reference nodes just outside the model mesh
    if np.any(outside_numpy):
        tree = cKDTree(model_mesh_pos.numpy())
        _, nearest_numpy = tree.query(
            reference_mesh_pos[torch.from_numpy(outside_numpy)].numpy(), k=1
        )

        nearest = torch.from_numpy(np.asarray(nearest_numpy)).long()
        outside = torch.from_numpy(outside_numpy)

        vertex_index[outside] = nearest[:, None].repeat(1, 3)
        barycentric_weights[outside] = torch.tensor(
            [1.0, 0.0, 0.0], dtype=torch.float64
        )

    # Area represented by every original regular node
    point_area_weights = _calculate_nodal_area_weights(
        mesh_pos=reference_mesh_pos, face=reference_face
    )

    return {
        "points": reference_mesh_pos,
        "triangle_index": triangle_index,
        "vertex_index": vertex_index,
        "barycentric_weights": barycentric_weights,
        "point_area_weights": point_area_weights,
        "total_domain_area": point_area_weights.sum(),
        "num_points": int(reference_mesh_pos.shape[0]),
        "sampling_method": "original_regular_nodes",
        "outside_mask": torch.from_numpy(outside_numpy),
    }


def _create_identity_reference_map(mesh_pos, face):
    """Return the identity evaluation map.

    Return the identity evaluation map for a model mesh that already is
    the original regular mesh (same keys as
    create_reference_node_barycentric_map; every node interpolates from
    itself with weight 1).

    Used by: evaluation_reference_map.
    """
    mesh_pos = mesh_pos.detach().cpu().to(torch.float64)
    number_of_nodes = int(mesh_pos.shape[0])

    # Repeated indices allow the reuse of the barycentric interpolation
    node_index = torch.arange(number_of_nodes, dtype=torch.long)
    vertex_index = torch.stack([node_index, node_index, node_index], dim=1)

    barycentric_weights = torch.zeros((number_of_nodes, 3), dtype=torch.float64)
    barycentric_weights[:, 0] = 1.0

    point_area_weights = _calculate_nodal_area_weights(mesh_pos=mesh_pos, face=face)

    return {
        "points": mesh_pos,
        "triangle_index": torch.full((number_of_nodes,), -1, dtype=torch.long),
        "vertex_index": vertex_index,
        "barycentric_weights": barycentric_weights,
        "point_area_weights": point_area_weights,
        "total_domain_area": point_area_weights.sum(),
        "num_points": number_of_nodes,
        "sampling_method": "original_regular_nodes",
        "outside_mask": torch.zeros(number_of_nodes, dtype=torch.bool),
    }


def _load_reference_trajectory(
    trajectory_path, samples, past_steps, model_args, reference_dir=None
):
    """Return the trajectory that serves as the evaluation reference.

    A test file on an irregular mesh names its regular source file in
    the global attribute `reference_trajectory` (a file name, resolved
    in `reference_dir`, by default the folder of the test file, or an
    absolute path). The reference is loaded with the same settings as
    the test file, and its samples must have the same start times.
    Without the attribute the test samples themselves are the reference.

    Args:
        trajectory_path: Path of the test trajectory.
        samples: Test samples of the trajectory
            (load_trajectory_for_model).
        past_steps: History length of the model.
        model_args: Settings of the model.
        reference_dir: Folder of the reference files, or None.

    Returns:
        Dictionary with is_remeshed, reference_path, mesh_pos [P, 2]
        (float64), face [T, 3], x [S, P, H, F], y [S, P, 3] and
        future_states [S, P, K, 3].

    Used by: evaluate_single_step_trajectory,
    evaluate_rollout_trajectory.
    """
    trajectory_path = Path(trajectory_path)

    with netCDF4.Dataset(trajectory_path) as dataset:
        reference_name = (
            dataset.getncattr("reference_trajectory")
            if "reference_trajectory" in dataset.ncattrs()
            else ""
        )

    if not str(reference_name).strip():
        reference_samples, reference_path, is_remeshed = samples, trajectory_path, False
    else:
        reference_path = Path(str(reference_name).strip())

        if not reference_path.is_absolute():
            reference_path = (
                Path(reference_dir or trajectory_path.parent) / reference_path
            )

        if not reference_path.is_file():
            raise FileNotFoundError(
                f"{trajectory_path.name}: reference trajectory {reference_path} not found "
                "(attribute reference_trajectory, EVALUATION['reference_dir'])"
            )

        reference_samples, _ = _load_trajectory_for_model(
            reference_path, past_steps, model_args
        )
        is_remeshed = True

        test_times = [int(sample.time_index) for sample in samples]
        reference_times = [int(sample.time_index) for sample in reference_samples]

        if test_times != reference_times:
            raise ValueError(
                f"{trajectory_path.name} and its reference {reference_path.name} have different start times "
                f"({len(test_times)} and {len(reference_times)} samples)"
            )

    return {
        "is_remeshed": is_remeshed,
        "reference_path": str(reference_path),
        "mesh_pos": reference_samples[0].mesh_pos.detach().cpu().to(torch.float64),
        "face": _face_to_triangle_matrix(reference_samples[0].face),
        "x": torch.stack([sample.x.detach().cpu() for sample in reference_samples]),
        "y": torch.stack([sample.y.detach().cpu() for sample in reference_samples]),
        "future_states": torch.stack(
            [sample.future_states.detach().cpu() for sample in reference_samples]
        ),
    }


def _evaluation_reference_map(mesh_pos, face, reference):
    """Map the model mesh to the original regular nodes.

    This includes barycentric interpolation for a remeshed trajectory,
    the identity for a regular one.

    Used by: evaluate_single_step_trajectory,
    evaluate_rollout_trajectory.
    """
    if reference["is_remeshed"]:
        return _create_reference_node_barycentric_map(
            model_mesh_pos=mesh_pos,
            model_face=face,
            reference_mesh_pos=reference["mesh_pos"],
            reference_face=reference["face"],
        )

    return _create_identity_reference_map(mesh_pos=mesh_pos, face=face)


def _evaluation_map_results(evaluation_map, reference):
    """Return the results that describe the evaluation points.

    This includes the evaluation map (interp_* keys), the original
    regular reference mesh, the mesh type of the test trajectory and the
    reference file name.

    Used by: evaluate_single_step_trajectory,
    evaluate_rollout_trajectory.
    """
    return {
        "interp_points": evaluation_map["points"],
        "interp_triangle_index": evaluation_map["triangle_index"],
        "interp_vertex_index": evaluation_map["vertex_index"],
        "interp_barycentric_weights": evaluation_map["barycentric_weights"],
        "interp_point_area_weights": evaluation_map["point_area_weights"],
        "interp_total_domain_area": evaluation_map["total_domain_area"],
        "interp_num_points": evaluation_map["num_points"],
        "interp_sampling_method": evaluation_map["sampling_method"],
        "interp_outside_mask": evaluation_map["outside_mask"],
        "reference_mesh_pos": reference["mesh_pos"],
        "reference_face": _face_to_triangle_matrix(reference["face"]),
        "test_mesh_type": "irregular" if reference["is_remeshed"] else "regular",
        "reference_trajectory": Path(reference["reference_path"]).name,
    }
