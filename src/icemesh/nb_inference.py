"""### 3.13a Single-step evaluation.

**Single-step** (`evaluate_single_step_trajectory`). Every sample of a test trajectory is predicted from its true input state: one prediction of `y`, and the next state from the prediction (forward Euler, or the velocities themselves for `velocity_target = "state"`). Five untimed warm-up passes precede the measurements; the runtime of every step includes the forward pass, the unnormalization and the state update, with CUDA synchronization before and after.

Functions evaluate the errors at the original regular nodes (section 3.12), add the interpolation floor, the baselines (single-step: persistence and constant tendency; rollout: constant tendency), the errors per region and the integrated quantities, and return the result dictionary plus the total, mean and standard deviation of the runtime per step. `evaluate_models` runs one of them for every checkpoint and test trajectory, writes one result file per pair and prints the runtimes. The contents of the result files are listed in section 6.
"""

import time
from pathlib import Path
import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm
from icemesh.nb_constants import BED_IDX
from icemesh.nb_constants import H_IDX
from icemesh.nb_mesh_evaluation import area_weighted_errors_over_points
from icemesh.nb_mesh_evaluation import barycentric_interpolate_time_series
from icemesh.nb_mesh_evaluation import constant_tendency_states
from icemesh.nb_mesh_evaluation import evaluation_metrics
from icemesh.nb_mesh_evaluation import evaluation_region_masks
from icemesh.nb_mesh_evaluation import reference_quantities
from icemesh.nb_normalization import normalize
from icemesh.nb_normalization import unnormalize
from icemesh.nb_reference_map import evaluation_map_results
from icemesh.nb_reference_map import evaluation_reference_map
from icemesh.nb_reference_map import face_to_triangle_matrix
from icemesh.nb_reference_map import load_reference_trajectory
from icemesh.nb_targets import next_state_from_prediction
from icemesh.nb_targets import predict
from icemesh.nb_targets import velocity_target_mode
from icemesh.nb_trajectory_files import load_trajectory_for_model


def evaluate_single_step_trajectory(trajectory_path, run_name, context, evaluation=None):
    """Evaluate a single step trajectory.

    Evaluate one model on every sample of a test trajectory with one-step
    predictions from the true input states (see the description above).

    Args:
        trajectory_path: Path of the test trajectory.
        run_name: Label of the model; the model results are stored under
            this key.
        context: Context of prepare_model_for_inference.
        evaluation: EVALUATION settings (reference_dir, grounding_line_band).

    Returns:
        (results, total runtime, mean runtime per step, standard deviation of
        the runtime per step).

    Used by: section 6.1 (through evaluate_models).
    """
    trajectory_path = Path(trajectory_path)

    model = context["model"]
    device = context["device"]
    dt = context["dt"]
    stats = context["stats"]
    stats_cpu = context["stats_cpu"]
    velocity_target = velocity_target_mode(context["args"])

    # Test samples with the history length and settings of the checkpoint
    test_dataset, _ = load_trajectory_for_model(trajectory_path, context["past_steps"], context["args"])

    if len(test_dataset) == 0:
        raise ValueError(f"Test trajectory {trajectory_path.name} is empty")

    evaluation = evaluation or {}

    # Ground truth at the original regular nodes
    reference = load_reference_trajectory(
        trajectory_path, test_dataset, context["past_steps"], context["args"], evaluation.get("reference_dir")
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
    gt_x = torch.stack([sample.x[:, -1, :].cpu() for sample in test_dataset], dim=0)  # [T, N, F]
    gt_x_next = torch.stack([sample.future_states[:, 0, :].cpu() for sample in test_dataset], dim=0)  # [T, N, 3]

    # Static mesh of the trajectory and the evaluation map to the original regular nodes
    mesh_pos = test_dataset[0].mesh_pos.detach().cpu()
    face = face_to_triangle_matrix(test_dataset[0].face)

    evaluation_map = evaluation_reference_map(mesh_pos=mesh_pos, face=face, reference=reference)
    vertex_index = evaluation_map["vertex_index"]
    barycentric_weights = evaluation_map["barycentric_weights"]
    point_area_weights = evaluation_map["point_area_weights"]

    results = {
        "mesh": {"mesh_pos": mesh_pos, "face": face},
        "gt": {"y": gt_y, "x": gt_x, "gt_x_next": gt_x_next, "trajectory_name": trajectory_path.name},
        **evaluation_map_results(evaluation_map, reference),
    }

    # Ground truth normalized with the statistics of this model
    y_norm = normalize(gt_y, stats_cpu["mean_y"], stats_cpu["std_y"])
    x_norm = normalize(gt_x[:, :, :3], stats_cpu["mean_x"][:3], stats_cpu["std_x"][:3])

    # Untimed warm-up passes (CUDA kernels, memory allocation)
    with torch.no_grad():
        warmup_data = next(iter(test_loader)).to(device)

        for _ in range(5):
            warmup_y = unnormalize(predict(model, warmup_data, stats), stats["mean_y"], stats["std_y"])
            _ = next_state_from_prediction(warmup_data.x[:, -1, :3], warmup_y[:, :3], dt, velocity_target)

        if device.type == "cuda":
            torch.cuda.synchronize()

    predicted_y_normalized, predicted_y, predicted_next_states, runtimes = [], [], [], []

    with torch.no_grad():
        for data in tqdm(test_loader, desc=f"Testing ({run_name}) - {trajectory_path.name}", unit="step", leave=False):
            data = data.to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()

            start_time = time.perf_counter()

            # Prediction, unnormalization and state update are timed together
            y_hat_norm = predict(model, data, stats)
            y_hat = unnormalize(y_hat_norm, stats["mean_y"], stats["std_y"])
            x_hat = next_state_from_prediction(data.x[:, -1, :3], y_hat[:, :3], dt, velocity_target)

            if device.type == "cuda":
                torch.cuda.synchronize()

            runtimes.append(torch.tensor(time.perf_counter() - start_time, dtype=torch.float64))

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
    x_hat_norm = normalize(x_hat, stats_cpu["mean_x"][:3], stats_cpu["std_x"][:3])

    # Predictions at the original regular nodes
    y_hat_interp = barycentric_interpolate_time_series(y_hat, vertex_index, barycentric_weights)
    x_hat_interp = barycentric_interpolate_time_series(x_hat, vertex_index, barycentric_weights)

    # The ground truth exists exactly at the original regular nodes
    gt_y_interp = reference["y"][:, :, :3].to(dtype=y_hat_interp.dtype)
    gt_x_next_interp = reference["future_states"][:, :, 0, :3].to(dtype=x_hat_interp.dtype)

    # Normalization after interpolation (equivalent, because normalization is affine)
    y_hat_norm_interp = normalize(y_hat_interp, stats_cpu["mean_y"], stats_cpu["std_y"])
    y_norm_interp = normalize(gt_y_interp, stats_cpu["mean_y"], stats_cpu["std_y"])
    x_hat_norm_interp = normalize(x_hat_interp, stats_cpu["mean_x"][:3], stats_cpu["std_x"][:3])
    gt_x_next_norm_interp = normalize(gt_x_next_interp, stats_cpu["mean_x"][:3], stats_cpu["std_x"][:3])

    # Pointwise and area-weighted errors: normalized y, normalized and physical next state
    se_y_norm_interp, ae_y_norm_interp, rmse_y_norm_area_interp, mae_y_norm_area_interp = (
        area_weighted_errors_over_points(y_hat_norm_interp, y_norm_interp, point_area_weights)
    )
    se_x_norm_interp, ae_x_norm_interp, rmse_x_norm_area_interp, mae_x_norm_area_interp = (
        area_weighted_errors_over_points(x_hat_norm_interp, gt_x_next_norm_interp, point_area_weights)
    )
    se_x_interp, ae_x_interp, rmse_x_area_interp, mae_x_area_interp = area_weighted_errors_over_points(
        x_hat_interp, gt_x_next_interp, point_area_weights
    )

    # Regions and integrated quantities from the true next state at the regular nodes
    reference_bed = reference["x"][:, :, -1, BED_IDX].double()
    reference_next = gt_x_next_interp.double()
    region_masks = evaluation_region_masks(
        reference_next[..., H_IDX], reference_bed, reference["mesh_pos"], evaluation.get("grounding_line_band", 10.0e3)
    )

    def metrics(prediction_interp):
        return evaluation_metrics(
            prediction_interp, reference_next, reference_bed, reference["mesh_pos"], point_area_weights, region_masks
        )

    def interpolate(node_values):
        return barycentric_interpolate_time_series(node_values, vertex_index, barycentric_weights)

    # Model-free comparisons, computed on the model mesh and interpolated like the predictions:
    # interpolation floor (true next state), persistence (current state) and constant tendency
    x_now = gt_x[:, :, :3]
    x_previous = torch.empty_like(x_now)
    x_previous[1:] = x_now[:-1]
    x_previous[0] = test_dataset[0].x[:, -2, :3] if test_dataset[0].x.shape[1] > 1 else x_now[0]

    results["reference"] = reference_quantities(
        reference_next, reference_bed, reference["mesh_pos"], point_area_weights, region_masks
    )
    results["interpolation_floor"] = metrics(interpolate(gt_x_next))
    results["persistence"] = metrics(interpolate(x_now))
    results["constant_tendency"] = metrics(interpolate(constant_tendency_states(x_now, x_previous)))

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
        # Errors per region and integrated quantities of the predicted next state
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
