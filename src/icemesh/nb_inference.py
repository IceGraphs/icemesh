"""### 3.13 Single-step and rollout evaluation.

**Single-step** (`evaluate_single_step_trajectory`). Every sample of a
test trajectory is predicted from its true input state: one prediction
of `y`, and the next state from the prediction (forward Euler, or the
velocities themselves for `velocity_target = "state"`). Five untimed
warm-up passes precede the measurements; the runtime of every step
includes the forward pass, the unnormalization and the state update,
with CUDA synchronization before and after.

**Rollout** (`evaluate_rollout_trajectory`). Starting from the input
history of the first sample, the model is applied to its own predictions
until the end of the trajectory. After every step the next input
snapshot is built as during training (section 3.6): predicted `u`, `v`,
`h`, the prescribed forcing of the next step, recomputed surface, HAF
and melt input. Errors are stored at every step, together with a
grounding-line diagnostic `s - h - b`, which is zero on grounded ice and
positive on floating ice, and the mass-balance residual of the predicted
and the true step. Trajectories with fewer than two samples are skipped.

Both functions evaluate the errors at the original regular nodes
(section 3.12), add the interpolation floor, the baselines (single-step:
persistence and constant tendency; rollout: constant tendency), the
errors per region and the integrated quantities, and return the result
dictionary plus the total, mean and standard deviation of the runtime
per step. `evaluate_models` runs one of them for every checkpoint and
test trajectory, writes one result file per pair and prints the
runtimes. The contents of the result files are listed in section 6.
"""

import time
from collections import defaultdict
from pathlib import Path
import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm
from icemesh.nb_configuration import EVALUATION
from icemesh.nb_configuration import MODEL_DIR
from icemesh.nb_configuration import ROLLOUT_MODELS
from icemesh.nb_configuration import SINGLE_STEP_MODELS
from icemesh.nb_configuration import TESTING_RESULTS_DIR
from icemesh.nb_constants import BED_IDX
from icemesh.nb_constants import H_IDX
from icemesh.nb_file_io import _make_result_filename
from icemesh.nb_file_io import _save_results_to_netcdf
from icemesh.nb_mesh_evaluation import _area_weighted_errors_over_points
from icemesh.nb_mesh_evaluation import _area_weighted_rms
from icemesh.nb_mesh_evaluation import _barycentric_interpolate
from icemesh.nb_mesh_evaluation import _barycentric_interpolate_time_series
from icemesh.nb_mesh_evaluation import _calculate_area_weighted_errors
from icemesh.nb_mesh_evaluation import _constant_tendency_states
from icemesh.nb_mesh_evaluation import _evaluation_metrics
from icemesh.nb_mesh_evaluation import _evaluation_region_masks
from icemesh.nb_mesh_evaluation import _reference_quantities
from icemesh.nb_mesh_operators import _continuity_residual
from icemesh.nb_normalization import _normalize
from icemesh.nb_normalization import _unnormalize
from icemesh.nb_reference_map import _calculate_nodal_area_weights
from icemesh.nb_reference_map import _evaluation_map_results
from icemesh.nb_reference_map import _evaluation_reference_map
from icemesh.nb_reference_map import _face_to_triangle_matrix
from icemesh.nb_reference_map import _load_reference_trajectory
from icemesh.nb_targets import _ice_surface
from icemesh.nb_targets import _next_input_snapshot
from icemesh.nb_targets import _next_state_from_prediction
from icemesh.nb_targets import _predict
from icemesh.nb_targets import _velocity_target_mode
from icemesh.nb_testing import _prepare_model_for_inference
from icemesh.nb_trajectory_files import _load_trajectory_for_model


def _evaluate_single_step_trajectory(
    trajectory_path, run_name, context, evaluation=None
):
    """Evaluate a single step trajectory.

    Evaluate one model on every sample of a test trajectory with
    one-step predictions from the true input states (see the description
    above).

    Args:
        trajectory_path: Path of the test trajectory.
        run_name: Label of the model; the model results are stored under
            this key.
        context: Context of prepare_model_for_inference.
        evaluation: EVALUATION settings (reference_dir,
            grounding_line_band).

    Returns:
        (results, total runtime, mean runtime per step, standard
        deviation of the runtime per step).

    Used by: section 6.1 (through evaluate_models).
    """
    trajectory_path = Path(trajectory_path)

    model = context["model"]
    device = context["device"]
    dt = context["dt"]
    stats = context["stats"]
    stats_cpu = context["stats_cpu"]
    velocity_target = _velocity_target_mode(context["args"])

    # Test samples with the history length and settings of the
    # checkpoint
    test_dataset, _ = _load_trajectory_for_model(
        trajectory_path, context["past_steps"], context["args"]
    )

    if len(test_dataset) == 0:
        raise ValueError(f"Test trajectory {trajectory_path.name} is empty")

    evaluation = evaluation or {}

    # Ground truth at the original regular nodes
    reference = _load_reference_trajectory(
        trajectory_path,
        test_dataset,
        context["past_steps"],
        context["args"],
        evaluation.get("reference_dir"),
    )

    if reference["y"].shape[0] != len(test_dataset):
        raise ValueError(
            f"{trajectory_path.name}: the reference trajectory has {reference['y'].shape[0]} samples, "
            f"the test trajectory {len(test_dataset)}"
        )

    # Batch size one: every sample is one model step
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # Ground truth on the model mesh
    gt_y = torch.stack([sample.y.cpu() for sample in test_dataset], dim=0)  # [T, N, 3]
    gt_x = torch.stack(
        [sample.x[:, -1, :].cpu() for sample in test_dataset], dim=0
    )  # [T, N, F]
    gt_x_next = torch.stack(
        [sample.future_states[:, 0, :].cpu() for sample in test_dataset], dim=0
    )  # [T, N, 3]

    # Static mesh of the trajectory and the evaluation map to the
    # original regular nodes
    mesh_pos = test_dataset[0].mesh_pos.detach().cpu()
    face = _face_to_triangle_matrix(test_dataset[0].face)

    evaluation_map = _evaluation_reference_map(
        mesh_pos=mesh_pos, face=face, reference=reference
    )
    vertex_index = evaluation_map["vertex_index"]
    barycentric_weights = evaluation_map["barycentric_weights"]
    point_area_weights = evaluation_map["point_area_weights"]

    results = {
        "mesh": {"mesh_pos": mesh_pos, "face": face},
        "gt": {
            "y": gt_y,
            "x": gt_x,
            "gt_x_next": gt_x_next,
            "trajectory_name": trajectory_path.name,
        },
        **_evaluation_map_results(evaluation_map, reference),
    }

    # Ground truth normalized with the statistics of this model
    y_norm = _normalize(gt_y, stats_cpu["mean_y"], stats_cpu["std_y"])
    x_norm = _normalize(gt_x[:, :, :3], stats_cpu["mean_x"][:3], stats_cpu["std_x"][:3])

    # Untimed warm-up passes (CUDA kernels, memory allocation)
    with torch.no_grad():
        warmup_data = next(iter(test_loader)).to(device)

        for _ in range(5):
            warmup_y = _unnormalize(
                _predict(model, warmup_data, stats), stats["mean_y"], stats["std_y"]
            )
            _ = _next_state_from_prediction(
                warmup_data.x[:, -1, :3], warmup_y[:, :3], dt, velocity_target
            )

        if device.type == "cuda":
            torch.cuda.synchronize()

    predicted_y_normalized, predicted_y, predicted_next_states, runtimes = (
        [],
        [],
        [],
        [],
    )

    with torch.no_grad():
        for data in tqdm(
            test_loader,
            desc=f"Testing ({run_name}) - {trajectory_path.name}",
            unit="step",
            leave=False,
        ):
            data = data.to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()

            start_time = time.perf_counter()

            # Prediction, unnormalization and state update are timed
            # together
            y_hat_norm = _predict(model, data, stats)
            y_hat = _unnormalize(y_hat_norm, stats["mean_y"], stats["std_y"])
            x_hat = _next_state_from_prediction(
                data.x[:, -1, :3], y_hat[:, :3], dt, velocity_target
            )

            if device.type == "cuda":
                torch.cuda.synchronize()

            runtimes.append(
                torch.tensor(time.perf_counter() - start_time, dtype=torch.float64)
            )

            predicted_y_normalized.append(y_hat_norm.detach().cpu())
            predicted_y.append(y_hat.detach().cpu())
            predicted_next_states.append(x_hat.detach().cpu())

    runtime_per_step = torch.stack(runtimes, dim=0)
    test_time = runtime_per_step.sum()
    mean_time_per_step = runtime_per_step.mean()
    std_time_per_step = runtime_per_step.std(unbiased=False)

    y_hat_norm = torch.stack(predicted_y_normalized, dim=0)
    y_hat = torch.stack(predicted_y, dim=0)
    x_hat = torch.stack(predicted_next_states, dim=0)
    x_hat_norm = _normalize(x_hat, stats_cpu["mean_x"][:3], stats_cpu["std_x"][:3])

    # Predictions at the original regular nodes
    y_hat_interp = _barycentric_interpolate_time_series(
        y_hat, vertex_index, barycentric_weights
    )
    x_hat_interp = _barycentric_interpolate_time_series(
        x_hat, vertex_index, barycentric_weights
    )

    # The ground truth exists exactly at the original regular nodes
    gt_y_interp = reference["y"][:, :, :3].to(dtype=y_hat_interp.dtype)
    gt_x_next_interp = reference["future_states"][:, :, 0, :3].to(
        dtype=x_hat_interp.dtype
    )

    # Normalization after interpolation (equivalent, because
    # normalization is affine)
    y_hat_norm_interp = _normalize(
        y_hat_interp, stats_cpu["mean_y"], stats_cpu["std_y"]
    )
    y_norm_interp = _normalize(gt_y_interp, stats_cpu["mean_y"], stats_cpu["std_y"])
    x_hat_norm_interp = _normalize(
        x_hat_interp, stats_cpu["mean_x"][:3], stats_cpu["std_x"][:3]
    )
    gt_x_next_norm_interp = _normalize(
        gt_x_next_interp, stats_cpu["mean_x"][:3], stats_cpu["std_x"][:3]
    )

    # Pointwise and area-weighted errors: normalized y, normalized and
    # physical next state
    (
        se_y_norm_interp,
        ae_y_norm_interp,
        rmse_y_norm_area_interp,
        mae_y_norm_area_interp,
    ) = _area_weighted_errors_over_points(
        y_hat_norm_interp, y_norm_interp, point_area_weights
    )
    (
        se_x_norm_interp,
        ae_x_norm_interp,
        rmse_x_norm_area_interp,
        mae_x_norm_area_interp,
    ) = _area_weighted_errors_over_points(
        x_hat_norm_interp, gt_x_next_norm_interp, point_area_weights
    )
    se_x_interp, ae_x_interp, rmse_x_area_interp, mae_x_area_interp = (
        _area_weighted_errors_over_points(
            x_hat_interp, gt_x_next_interp, point_area_weights
        )
    )

    # Regions and integrated quantities from the true next state at the
    # regular nodes
    reference_bed = reference["x"][:, :, -1, BED_IDX].double()
    reference_next = gt_x_next_interp.double()
    region_masks = _evaluation_region_masks(
        reference_next[..., H_IDX],
        reference_bed,
        reference["mesh_pos"],
        evaluation.get("grounding_line_band", 10.0e3),
    )

    def metrics(prediction_interp):
        return _evaluation_metrics(
            prediction_interp,
            reference_next,
            reference_bed,
            reference["mesh_pos"],
            point_area_weights,
            region_masks,
        )

    def interpolate(node_values):
        return _barycentric_interpolate_time_series(
            node_values, vertex_index, barycentric_weights
        )

    # Model-free comparisons, computed on the model mesh and
    # interpolated like the predictions: interpolation floor (true next
    # state), persistence (current state) and constant tendency
    x_now = gt_x[:, :, :3]
    x_previous = torch.empty_like(x_now)
    x_previous[1:] = x_now[:-1]
    x_previous[0] = (
        test_dataset[0].x[:, -2, :3] if test_dataset[0].x.shape[1] > 1 else x_now[0]
    )

    results["reference"] = _reference_quantities(
        reference_next,
        reference_bed,
        reference["mesh_pos"],
        point_area_weights,
        region_masks,
    )
    results["interpolation_floor"] = metrics(interpolate(gt_x_next))
    results["persistence"] = metrics(interpolate(x_now))
    results["constant_tendency"] = metrics(
        interpolate(_constant_tendency_states(x_now, x_previous))
    )

    model_metrics = metrics(x_hat_interp)

    results[run_name] = {
        # Fields on the model mesh
        "y_hat": y_hat,
        "y_hat_norm": y_hat_norm,
        "y_norm": y_norm,
        "x_hat": x_hat,
        "x_hat_norm": x_hat_norm,
        "x_norm": x_norm,
        # Fields at the original regular nodes
        "y_hat_interp": y_hat_interp,
        "y_hat_norm_interp": y_hat_norm_interp,
        "y_gt_interp": gt_y_interp,
        "x_hat_interp": x_hat_interp,
        "x_hat_norm_interp": x_hat_norm_interp,
        "x_gt_next_interp": gt_x_next_interp,
        # Pointwise errors
        "se_y_norm_interp": se_y_norm_interp,
        "ae_y_norm_interp": ae_y_norm_interp,
        "se_x_norm_interp": se_x_norm_interp,
        "ae_x_norm_interp": ae_x_norm_interp,
        "se_x_interp": se_x_interp,
        "ae_x_interp": ae_x_interp,
        # Area-weighted metrics per time step and feature
        "rmse_y_norm_area_interp": rmse_y_norm_area_interp,
        "mae_y_norm_area_interp": mae_y_norm_area_interp,
        "rmse_x_norm_area_interp": rmse_x_norm_area_interp,
        "mae_x_norm_area_interp": mae_x_norm_area_interp,
        "rmse_x_area_interp": rmse_x_area_interp,
        "mae_x_area_interp": mae_x_area_interp,
        # Errors per region and integrated quantities of the predicted
        # next state
        "rmse_x_region": model_metrics["rmse_x_region"],
        "mae_x_region": model_metrics["mae_x_region"],
        "volume_above_flotation": model_metrics["volume_above_flotation"],
        "grounded_area": model_metrics["grounded_area"],
        "grounding_line_x": model_metrics["grounding_line_x"],
        "trajectory_name": trajectory_path.name,
        # Runtimes (forward pass, unnormalization and state update)
        "test_time": test_time,
        "test_time_per_step": runtime_per_step,
        "mean_test_time_per_step": mean_time_per_step,
        "std_test_time_per_step": std_time_per_step,
        "num_params": context["num_trainable"],
        "model_name": context["checkpoint_file"],
    }

    return results, test_time, mean_time_per_step, std_time_per_step


def _evaluate_rollout_trajectory(trajectory_path, run_name, context, evaluation=None):
    """Evaluate one model autoregressively.

    Over a complete test trajectory (see the description above).

    Args:
        trajectory_path: Path of the test trajectory.
        run_name: Label of the model (progress messages).
        context: Context of prepare_model_for_inference.
        evaluation: EVALUATION settings (reference_dir,
            grounding_line_band).

    Returns:
        (results, total runtime, mean runtime per step, standard
        deviation of the runtime per step), or None when the trajectory
        has fewer than two samples.

    Used by: section 6.2 (through evaluate_models).
    """
    trajectory_path = Path(trajectory_path)
    trajectory_name = trajectory_path.name

    model = context["model"]
    device = context["device"]
    dt = context["dt"]
    stats = context["stats"]
    velocity_target = _velocity_target_mode(context["args"])

    mean_state_x, std_state_x = stats["mean_x"][:3], stats["std_x"][:3]

    # Test samples with the history length and settings of the
    # checkpoint
    samples, _ = _load_trajectory_for_model(
        trajectory_path, context["past_steps"], context["args"]
    )
    samples = list(samples)
    timesteps = len(samples)

    if timesteps < 2:
        print(f"Skipping {trajectory_name}: fewer than two usable graph samples")
        return None

    evaluation = evaluation or {}

    # Ground truth at the original regular nodes
    reference = _load_reference_trajectory(
        trajectory_path,
        samples,
        context["past_steps"],
        context["args"],
        evaluation.get("reference_dir"),
    )

    # The rollout requires a fixed node correspondence through time
    number_of_nodes = int(samples[0].x.shape[0])

    for sample_index, sample in enumerate(samples):
        if sample.x.shape[0] != number_of_nodes:
            raise ValueError(
                f"Trajectory {trajectory_name} changes node count at sample {sample_index}. "
                "The rollout requires fixed node correspondence"
            )

    first_sample = samples[0]

    # Static mesh of the trajectory
    edge_index = first_sample.edge_index.detach().cpu()
    face = _face_to_triangle_matrix(first_sample.face)
    mesh_pos = first_sample.mesh_pos.detach().cpu()

    # Evaluation map to the original regular nodes, on the compute
    # device
    evaluation_map = _evaluation_reference_map(
        mesh_pos=mesh_pos, face=face, reference=reference
    )
    vertex_index = evaluation_map["vertex_index"].to(device)
    barycentric_weights = evaluation_map["barycentric_weights"].to(device)
    point_area_weights = evaluation_map["point_area_weights"].to(device)

    print(f"Original reference nodes: {evaluation_map['num_points']}")
    print(
        f"Reference nodes requiring boundary fallback: {int(evaluation_map['outside_mask'].sum())}"
    )

    def interpolate(node_values):
        return _barycentric_interpolate(node_values, vertex_index, barycentric_weights)

    # Area of every model-mesh node, for the mass-balance residual
    node_area_weights = _calculate_nodal_area_weights(mesh_pos=mesh_pos, face=face).to(
        device
    )

    # The rollout starts from the true input history of the first sample
    rollout_x = first_sample.x.clone().to(device)
    x_init = first_sample.x[:, -1, :3].detach().cpu()
    y_init = first_sample.y.detach().cpu()

    # One list per stored quantity, one CPU tensor per rollout step
    records = defaultdict(list)

    def keep(name, tensor):
        records[name].append(tensor.detach().cpu())

    # Untimed warm-up passes (CUDA kernels, memory allocation)
    with torch.no_grad():
        warmup_data = first_sample.clone().to(device)

        for _ in range(5):
            y_warm = _unnormalize(
                _predict(model, warmup_data, stats), stats["mean_y"], stats["std_y"]
            )
            _ = _next_state_from_prediction(
                warmup_data.x[:, -1, :3], y_warm[:, :3], dt, velocity_target
            )

        if device.type == "cuda":
            torch.cuda.synchronize()

    with torch.no_grad():
        for timestep in tqdm(
            range(timesteps - 1),
            desc=f"Testing - {trajectory_name}",
            unit="step",
            leave=False,
        ):
            current_sample = samples[timestep]

            # Mesh and melt attributes of the current sample with the
            # predicted input history
            rollout_data = current_sample.clone().to(device)
            rollout_data.x = rollout_x

            x_t = rollout_x[:, -1, :3]

            if device.type == "cuda":
                torch.cuda.synchronize()

            start_time = time.perf_counter()

            # Prediction, unnormalization and state update are timed
            # together
            y_pred_norm = _predict(model, rollout_data, stats)
            y_pred = _unnormalize(y_pred_norm, stats["mean_y"], stats["std_y"])
            x_tp1 = _next_state_from_prediction(x_t, y_pred[:, :3], dt, velocity_target)

            if device.type == "cuda":
                torch.cuda.synchronize()

            records["runtime"].append(
                torch.tensor(time.perf_counter() - start_time, dtype=torch.float64)
            )

            # One-step targets and errors on the model mesh
            y_gt = current_sample.y.to(device)
            y_gt_norm = _normalize(y_gt, stats["mean_y"], stats["std_y"])
            x_tp1_gt = current_sample.future_states[:, 0, :].to(device)

            se_y_norm = (y_pred_norm - y_gt_norm) ** 2
            se_x_norm = (
                _normalize(x_tp1, mean_state_x, std_state_x)
                - _normalize(x_tp1_gt, mean_state_x, std_state_x)
            ) ** 2
            ae_y = (y_pred - y_gt).abs()
            ae_x = (x_tp1 - x_tp1_gt).abs()

            # Input snapshot of the next step
            future_forcing = current_sample.future_forcings[:, 0, :].to(device)
            next_snapshot = _next_input_snapshot(
                rollout_x[:, -1, :], x_tp1, future_forcing, rollout_data
            )

            # Grounding-line diagnostic s - h - b on the model mesh
            # (zero on grounded ice)
            bed = next_snapshot[:, BED_IDX]
            h_pred = x_tp1[:, H_IDX]
            h_gt = x_tp1_gt[:, H_IDX]

            grounding_line = _ice_surface(bed, h_pred) - h_pred - bed
            grounding_line_gt = _ice_surface(bed, h_gt) - h_gt - bed

            # Predictions at the original regular nodes; the ground
            # truth exists there exactly
            x_tp1_interp = interpolate(x_tp1)
            y_pred_interp = interpolate(y_pred)
            grounding_line_interp = interpolate(grounding_line)

            x_tp1_gt_interp = reference["future_states"][timestep, :, 0, :3].to(
                device=device, dtype=x_tp1.dtype
            )
            y_gt_interp = reference["y"][timestep, :, :3].to(
                device=device, dtype=y_pred.dtype
            )

            reference_bed = reference["x"][timestep, :, -1, BED_IDX].to(
                device=device, dtype=x_tp1.dtype
            )
            reference_h = x_tp1_gt_interp[:, H_IDX]
            grounding_line_gt_interp = (
                _ice_surface(reference_bed, reference_h) - reference_h - reference_bed
            )

            # Normalization after interpolation (equivalent, because
            # normalization is affine)
            y_pred_norm_interp = _normalize(
                y_pred_interp, stats["mean_y"], stats["std_y"]
            )
            y_gt_norm_interp = _normalize(y_gt_interp, stats["mean_y"], stats["std_y"])

            # Pointwise and area-weighted errors: physical and
            # normalized state and target
            x_errors = _calculate_area_weighted_errors(
                x_tp1_interp, x_tp1_gt_interp, point_area_weights
            )
            y_errors = _calculate_area_weighted_errors(
                y_pred_interp, y_gt_interp, point_area_weights
            )
            x_norm_errors = _calculate_area_weighted_errors(
                _normalize(x_tp1_interp, mean_state_x, std_state_x),
                _normalize(x_tp1_gt_interp, mean_state_x, std_state_x),
                point_area_weights,
            )
            y_norm_errors = _calculate_area_weighted_errors(
                y_pred_norm_interp, y_gt_norm_interp, point_area_weights
            )

            # Mass-balance residual (continuity equation) of the
            # predicted step and of the true step on the model mesh,
            # both with the stored basal melt of the step
            x_t_gt = current_sample.x[:, -1, :3].to(device)
            true_data = current_sample.clone().to(device)
            residual = _continuity_residual(
                rollout_data, (x_tp1[:, H_IDX] - x_t[:, H_IDX]) / dt, next_state=x_tp1
            )
            residual_gt = _continuity_residual(
                true_data,
                (x_tp1_gt[:, H_IDX] - x_t_gt[:, H_IDX]) / dt,
                next_state=x_tp1_gt,
            )

            # Shift the history and append the predicted snapshot
            rollout_x = torch.cat(
                [rollout_x[:, 1:, :], next_snapshot.unsqueeze(1)], dim=1
            )

            # Fields and errors on the model mesh
            keep("x_t_next", x_tp1)
            keep("y_pred_norm", y_pred_norm)
            keep("y_pred", y_pred)
            keep("x_t_next_gt", x_tp1_gt)
            keep("y_gt_norm", y_gt_norm)
            keep("y_gt", y_gt)
            keep("se_y_norm", se_y_norm)
            keep("se_x_norm", se_x_norm)
            keep("ae_y", ae_y)
            keep("ae_x", ae_x)
            keep("grounding_line", grounding_line)
            keep("grounding_line_gt", grounding_line_gt)

            # Fields and errors at the original regular nodes
            keep("x_t_next_interp", x_tp1_interp)
            keep("x_t_next_gt_interp", x_tp1_gt_interp)
            keep("y_pred_interp", y_pred_interp)
            keep("y_gt_interp", y_gt_interp)
            keep("y_pred_norm_interp", y_pred_norm_interp)
            keep("y_gt_norm_interp", y_gt_norm_interp)
            keep("se_x_norm_interp", x_norm_errors["squared_error"])
            keep("se_y_norm_interp", y_norm_errors["squared_error"])
            keep("ae_x_interp", x_errors["absolute_error"])
            keep("ae_y_interp", y_errors["absolute_error"])
            keep("grounding_line_interp", grounding_line_interp)
            keep("grounding_line_gt_interp", grounding_line_gt_interp)

            # Area-weighted metrics per step and feature
            keep("rmse_x_area_interp", x_errors["rmse"])
            keep("rmse_y_area_interp", y_errors["rmse"])
            keep("rmse_x_norm_area_interp", x_norm_errors["rmse"])
            keep("rmse_y_norm_area_interp", y_norm_errors["rmse"])
            keep("mae_x_area_interp", x_errors["mae"])
            keep("mae_y_area_interp", y_errors["mae"])

            # Area-weighted RMS of the mass-balance residual [m/yr]
            keep("mass_residual_rms", _area_weighted_rms(residual, node_area_weights))
            keep(
                "mass_residual_rms_gt",
                _area_weighted_rms(residual_gt, node_area_weights),
            )

            records["physical_time"].append(
                torch.tensor((timestep + 1) * dt, dtype=torch.float64)
            )

    runtime_per_step = torch.stack(records.pop("runtime"), dim=0)
    total_runtime = runtime_per_step.sum()
    mean_runtime_per_step = runtime_per_step.mean()
    std_runtime_per_step = runtime_per_step.std(unbiased=False)

    results = {
        "x_init": x_init,
        "y_init": y_init,
        # Step-wise quantities stacked to [steps, ...]
        **{name: torch.stack(values, dim=0) for name, values in records.items()},
        **_evaluation_map_results(evaluation_map, reference),
        "edge_index": edge_index,
        "face": face,
        "mesh_pos": mesh_pos,
        "test_time": total_runtime,
        "test_time_per_step": runtime_per_step,
        "mean_test_time_per_step": mean_runtime_per_step,
        "std_test_time_per_step": std_runtime_per_step,
        "dt": dt,
        "num_trainable_params": context["num_trainable"],
        "model_name": context["checkpoint_file"],
        "trajectory_name": trajectory_name,
        "filtered_timesteps": timesteps,
    }

    # Regions and integrated quantities from the true state after every
    # step
    steps = results["x_t_next_interp"].shape[0]
    reference_bed = reference["x"][:steps, :, -1, BED_IDX].double()
    reference_next = results["x_t_next_gt_interp"].double()
    point_area_weights_cpu = evaluation_map["point_area_weights"]
    region_masks = _evaluation_region_masks(
        reference_next[..., H_IDX],
        reference_bed,
        reference["mesh_pos"],
        evaluation.get("grounding_line_band", 10.0e3),
    )

    def metrics(prediction_interp):
        return _evaluation_metrics(
            prediction_interp,
            reference_next,
            reference_bed,
            reference["mesh_pos"],
            point_area_weights_cpu,
            region_masks,
        )

    def interpolate_series(node_values):
        return _barycentric_interpolate_time_series(
            node_values,
            evaluation_map["vertex_index"],
            evaluation_map["barycentric_weights"],
        )

    model_metrics = metrics(results["x_t_next_interp"])

    for key in (
        "rmse_x_region",
        "mae_x_region",
        "volume_above_flotation",
        "grounded_area",
        "grounding_line_x",
    ):
        results[key] = model_metrics[key]

    # Constant tendency: the last change before the start is continued
    # (without history frames: the first true step, which makes its
    # first step exact)
    x_start = first_sample.x[:, -1, :3].detach().cpu()

    if first_sample.x.shape[1] > 1:
        x_before = first_sample.x[:, -2, :3].detach().cpu()
    else:
        x_before = 2.0 * x_start - first_sample.future_states[:, 0, :].detach().cpu()

    results["reference"] = _reference_quantities(
        reference_next,
        reference_bed,
        reference["mesh_pos"],
        point_area_weights_cpu,
        region_masks,
    )
    results["interpolation_floor"] = metrics(interpolate_series(results["x_t_next_gt"]))
    results["constant_tendency"] = metrics(
        interpolate_series(_constant_tendency_states(x_start, x_before, steps))
    )

    return results, total_runtime, mean_runtime_per_step, std_runtime_per_step


def _evaluate_models(
    models_to_test,
    evaluate_trajectory,
    output_dir,
    suffix,
    result_type,
    test_filepaths,
    args,
    model_dir,
    evaluation=None,
):
    """Evaluate the trained models.

    Evaluate every checkpoint on every test trajectory, write one result
    file per checkpoint and trajectory, and print the runtimes.

    Args:
        models_to_test: {label: checkpoint file} (section 2).
        evaluate_trajectory: evaluate_single_step_trajectory or
            evaluate_rollout_trajectory.
        output_dir: Directory of the result files.
        suffix: File-name suffix ("single_step" or "rollout").
        result_type: Value of the result_type attribute ("single_step"
            or "rollout").
        test_filepaths: Paths of the test trajectories.
        args: Current settings (fallback values, see
            prepare_model_for_inference).
        model_dir: Directory of the checkpoints.
        evaluation: EVALUATION settings (section 2).

    Used by: sections 6.1 and 6.2.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not test_filepaths:
        raise ValueError("No test trajectory files were provided")

    for run_name, checkpoint_file in models_to_test.items():
        print(f"\nPreparing {result_type} model: {run_name}")

        context = _prepare_model_for_inference(
            run_name, checkpoint_file, test_filepaths, args, model_dir
        )

        print(f"Device: {context['device']}")
        print(f"Past steps: {context['past_steps']}")
        print(f"Trainable parameters: {context['num_trainable']:,}")

        trajectory_runtimes = []

        for trajectory_path in tqdm(
            test_filepaths, desc=f"Trajectories ({run_name})", unit="trajectory"
        ):
            outcome = evaluate_trajectory(
                trajectory_path, run_name, context, evaluation
            )

            # Trajectories without enough samples for a rollout are
            # skipped
            if outcome is None:
                continue

            results, total_runtime, mean_runtime_per_step, std_runtime_per_step = (
                outcome
            )

            # Shortened identifiers for the result file name
            model_identifier = context["model_path"].stem.replace("_schplateau", "")
            trajectory_identifier = Path(trajectory_path).stem.replace("__T100", "")

            save_path = output_dir / _make_result_filename(
                model_identifier, trajectory_identifier, suffix
            )
            _save_results_to_netcdf(
                results=results, output_path=save_path, result_type=result_type
            )

            trajectory_runtimes.append(total_runtime.detach().cpu())

            print(f"Saved to: {save_path}")
            print(f"Total timed inference: {total_runtime.item():.6f} s")
            print(f"Mean time per step: {mean_runtime_per_step.item():.6e} s")
            print(f"Standard deviation per step: {std_runtime_per_step.item():.6e} s")

        if not trajectory_runtimes:
            raise ValueError(f"No test trajectories were evaluated for {run_name}")

        trajectory_runtimes = torch.stack(trajectory_runtimes)

        print(f"\nRuntime summary for {run_name}")
        print(
            f"Average inference per trajectory: {trajectory_runtimes.mean().item():.6f} s"
        )
        print(
            f"Standard deviation per trajectory: {trajectory_runtimes.std(unbiased=False).item():.6f} s"
        )
        print(f"Number of trajectories: {len(trajectory_runtimes)}")


def run_evaluation(args, result_type, test_filepaths):
    """## 6. Testing.

    Every checkpoint in `SINGLE_STEP_MODELS` and `ROLLOUT_MODELS` is
    evaluated on every test trajectory of section 4.2. Each checkpoint
    is rebuilt from its own metadata file (settings and normalization
    statistics), so models with different architectures, history lengths
    or training data can be compared on the same trajectories. One
    result file is written per checkpoint and trajectory; all files
    assume that the mesh is static within a trajectory.

    **Single-step result file**
    (`.../predictions/single_step/<model>__<trajectory>_single_step.nc`).
    T is the number of samples, N the number of model-mesh nodes, P the
    number of original regular nodes and F the number of input channels.

    | Variable | Shape | Content |
    |---|---|---|
    | `mesh__mesh_pos`, `mesh__face` | [N, 2], [faces, 3] | model mesh |
    | `gt__y` | [T, N, 3] | true target on the model mesh (physical
    units) |
    | `gt__x` | [T, N, F] | true current input snapshot |
    | `gt__gt_x_next` | [T, N, 3] | true next state `u`, `v`, `h` |
    | `interp_*` | | evaluation map: points, containing triangle,
    vertices, barycentric weights, area weights, total area, outside
    mask |
    | `reference_mesh_pos`, `reference_face` | [P, 2], [faces, 3] |
    original regular mesh |
    | `<label>__y_hat`, `<label>__y_hat_norm` | [T, N, 3] | predicted
    target (physical, normalized) |
    | `<label>__y_norm` | [T, N, 3] | true target, normalized with the
    statistics of this model |
    | `<label>__x_hat`, `<label>__x_hat_norm`, `<label>__x_norm` |
    [T, N, 3] | predicted next state (physical, normalized) and
    normalized true current state |
    | `<label>__y_hat_interp`, `<label>__y_hat_norm_interp`,
    `<label>__y_gt_interp` | [T, P, 3] | predicted and true target at
    the regular nodes |
    | `<label>__x_hat_interp`, `<label>__x_hat_norm_interp`,
    `<label>__x_gt_next_interp` | [T, P, 3] | predicted and true next
    state at the regular nodes |
    | `<label>__se_*_interp`, `<label>__ae_*_interp` | [T, P, 3] |
    pointwise squared and absolute errors (`y_norm`, `x_norm`, `x`) |
    | `<label>__rmse_*_area_interp`, `<label>__mae_*_area_interp` |
    [T, 3] | area-weighted RMSE and MAE per sample and channel |
    | `<label>__test_time`, `<label>__test_time_per_step`,
    `<label>__mean_test_time_per_step`,
    `<label>__std_test_time_per_step` | | runtimes in seconds |
    | `<label>__rmse_x_region`, `<label>__mae_x_region` | [T, 3, 3] |
    area-weighted RMSE and MAE of the next state per sample, region
    (grounded, grounding line, floating) and channel |
    | `<label>__volume_above_flotation`, `<label>__grounded_area`,
    `<label>__grounding_line_x` | [T] | integrated quantities of the
    predicted next state (m³, m², m) |
    | `reference__volume_above_flotation`, `reference__grounded_area`,
    `reference__grounding_line_x` | [T] | the same quantities of the
    true next state |
    | `reference__region_area` | [T, 3] | area of every region (m²) |
    | `interpolation_floor__*`, `persistence__*`, `constant_tendency__*`
    | | the metrics of the floor and the two baselines:
    `rmse_x_area_interp`, `mae_x_area_interp` [T, 3], `rmse_x_region`,
    `mae_x_region` [T, 3, 3], `volume_above_flotation`, `grounded_area`,
    `grounding_line_x` [T] |

    Attributes: `attribute__gt__trajectory_name`,
        `attribute__test_mesh_type` (regular or irregular),
        `attribute__reference_trajectory`,
        `json__reference__region_names`, `attribute__interp_num_points`,
        `attribute__interp_sampling_method`,
        `attribute__<label>__num_params`,
        `attribute__<label>__model_name`,
        `attribute__<label>__trajectory_name`.

    **Rollout result file**
    (`.../predictions/rollout/<model>__<trajectory>_rollout.nc`). S = T
    - 1 is the number of rollout steps.

    | Variable | Shape | Content |
    |---|---|---|
    | `x_init`, `y_init` | [N, 3] | true initial state and target |
    | `x_t_next`, `x_t_next_gt` | [S, N, 3] | predicted and true state
    after every step |
    | `y_pred`, `y_pred_norm`, `y_gt`, `y_gt_norm` | [S, N, 3] |
    predicted and one-step true target (physical, normalized) |
    | `se_y_norm`, `se_x_norm`, `ae_y`, `ae_x` | [S, N, 3] | squared
    errors (normalized) and absolute errors (physical) on the model mesh
    |
    | `grounding_line`, `grounding_line_gt` | [S, N] | `s - h - b` from
    the predicted and the true thickness |
    | `*_interp` | [S, P, ·] | the same fields and errors at the
    original regular nodes |
    | `rmse_x_area_interp`, `rmse_y_area_interp`,
    `rmse_x_norm_area_interp`, `rmse_y_norm_area_interp`,
    `mae_x_area_interp`, `mae_y_area_interp` | [S, 3] | area-weighted
    metrics per step and channel |
    | `interp_*`, `reference_mesh_pos`, `reference_face` | | evaluation
    map and original regular mesh |
    | `edge_index`, `face`, `mesh_pos` | | model mesh |
    | `physical_time` | [S] | simulated time after every step in years |
    | `test_time`, `test_time_per_step`, `mean_test_time_per_step`,
    `std_test_time_per_step` | | runtimes in seconds |
    | `rmse_x_region`, `mae_x_region` | [S, 3, 3] | area-weighted RMSE
    and MAE of the state per step, region (grounded, grounding line,
    floating) and channel |
    | `volume_above_flotation`, `grounded_area`, `grounding_line_x` |
    [S] | integrated quantities of the predicted state (m³, m², m) |
    | `reference__volume_above_flotation`, `reference__grounded_area`,
    `reference__grounding_line_x`, `reference__region_area` | [S],
    [S, 3] | the same quantities of the true state and the area of every
    region |
    | `interpolation_floor__*`, `constant_tendency__*` | | the metrics
    of the floor and the constant-tendency baseline (same names and
    shapes as above) |
    | `mass_residual_rms`, `mass_residual_rms_gt` | [S] | area-weighted
    RMS of the continuity-equation residual of the predicted and the
    true step (m/yr) |

    Attributes: `attribute__dt`, `attribute__num_trainable_params`,
        `attribute__model_name`, `attribute__trajectory_name`,
        `attribute__filtered_timesteps`, `attribute__test_mesh_type`,
        `attribute__reference_trajectory`,
        `json__reference__region_names`, `attribute__interp_num_points`,
        `attribute__interp_sampling_method`.
    """
    match result_type:
        case "single_step":
            evaluate_trajectory = _evaluate_single_step_trajectory
            models_to_test = SINGLE_STEP_MODELS
        case "rollout":
            evaluate_trajectory = _evaluate_rollout_trajectory
            models_to_test = ROLLOUT_MODELS
        case _:
            raise ValueError(
                f"Unknown result_type {result_type} (expected: single_step, rollout)"
            )

    _evaluate_models(
        models_to_test=models_to_test,
        evaluate_trajectory=evaluate_trajectory,
        output_dir=TESTING_RESULTS_DIR / "predictions" / result_type,
        suffix=result_type,
        result_type=result_type,
        test_filepaths=test_filepaths,
        args=args,
        model_dir=MODEL_DIR,
        evaluation=EVALUATION,
    )
