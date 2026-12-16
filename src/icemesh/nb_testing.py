"""Testing utilities.

**Model preparation.** `prepare_model_for_inference` restores a saved model for testing: it reads the settings from the metadata file (`load_model_args`), determines the history length and device, checks that the checkpoint was trained with the time step of the test data, loads the normalization statistics, aligns the encoding settings with the test data, rebuilds the architecture and loads the weights. The result is a *context* dictionary that the evaluation functions use:

| Key | Content |
|---|---|
| `args` | settings of the checkpoint |
| `model` | model in eval mode on `device` |
| `model_path`, `checkpoint_file` | checkpoint location and file name |
| `past_steps`, `dt`, `device` | history length, time step and compute device |
| `num_trainable` | number of trainable parameters |
| `stats`, `stats_cpu` | normalization statistics on the device and on the CPU (keys of `stats_to_device`) |

**Evaluation at the original regular nodes.** The ground truth comes from the simulator on its regular grid. All models and meshes are therefore evaluated at the nodes of the original regular mesh, where the ground truth exists exactly. For a test file on an irregular mesh, `load_reference_trajectory` loads the regular file named in its attribute `reference_trajectory` with the same settings and checks that both have the same start times. The predictions are interpolated to the regular nodes with barycentric interpolation inside the triangles of the model mesh; reference nodes that fall just outside the model mesh use the nearest model node. For a regular test file the reference is the file itself and the mapping is the identity.

The errors are area-weighted with the area that each regular node represents (one third of every adjacent triangle), so RMSE and MAE do not depend on node density or mesh resolution. Normalized errors are computed after the interpolation; because normalization is affine, this is equivalent to interpolating normalized values.

**Interpolation floor and baselines.** The interpolation floor is the true state on the test mesh, interpolated to the regular nodes and compared with the reference: the error of the mesh alone, without a model. The baselines need no model either: persistence keeps the current true state (single-step only, because over a rollout it only measures how far the ice changes), and constant tendency continues the last observed change (`constant_tendency_states`; negative thickness is set to 0). Floor and baselines are computed on the test mesh and interpolated like the predictions, and `evaluation_metrics` computes the same metrics for all of them.

**Regions.** `evaluation_region_masks` assigns every regular node per time step to one of three regions (`EVALUATION_REGIONS`), using the true state: the grounding-line zone contains the nodes within `grounding_line_band` of a node of the opposite kind (grounded, HAF > 0, or floating); the other grounded nodes form the region `grounded`, the other floating nodes the region `floating`. `area_weighted_region_errors` computes the area-weighted RMSE and MAE per region; a region without nodes gives NaN.

**Integrated quantities.** `integrated_ice_quantities` computes, at the regular nodes, the volume above flotation (sum of node area times `thickness_above_flotation`), the grounded area and the grounding-line position on the centreline (`centreline_grounding_line`: the first transition from grounded to floating ice in +x along the nodes with the smallest y, linearly interpolated). They refer to the modelled domain (for MISMIP+ the half domain, 0–40 km in y).

**Mass-balance residual.** During the rollout, `continuity_residual` (`nb_mesh_operators`) is evaluated on the model mesh for every predicted step and for the true step, with the stored basal melt of the step; `area_weighted_rms` reduces each to one value in m/yr.

**Result files.** `save_results_to_netcdf` flattens the nested result dictionary into one NetCDF file: nested keys are joined with `__` (for example `results["mesh"]["mesh_pos"]` becomes `mesh__mesh_pos`), tensors and arrays are stored as compressed variables with dimensions `<name>_dim_<i>`, strings and scalars as global attributes `attribute__<name>`, and other values (lists) as JSON text in `json__<name>`. File names are `<model>__<trajectory>_<suffix>.nc`; settings tokens that do not distinguish the compared runs (`sch`, `dr`, `wd`, `ot`, `sh`, `dev`) are removed from older checkpoint names to stay within the Windows limit of 255 characters.
"""

from pathlib import Path
import numpy as np
import torch
from icemesh.nb_metadata import load_model_args
from icemesh.nb_metadata import load_model_stats
from icemesh.nb_model_architecture import choose_model
from icemesh.nb_node_encoding import check_encoding_channels
from icemesh.nb_node_encoding import encoding_layout_for_model
from icemesh.nb_node_encoding import match_encodings_to_data
from icemesh.nb_node_encoding import num_encoding_channels
from icemesh.nb_normalization import stats_to_device
from icemesh.nb_trajectory_files import load_trajectory_for_model
from icemesh.nb_utilities import resolve_device


def resolve_model_past_steps(model_args, fallback_past_steps):
    """Return the history length of a saved model.

    The history length is model_args.past_steps, or `fallback_past_steps`
    for settings without it.

    Used by: prepare_model_for_inference.
    """
    if hasattr(model_args, "past_steps"):
        return int(model_args.past_steps)

    return int(fallback_past_steps)


def prepare_model_for_inference(
    run_name, checkpoint_file, test_filepaths, args, model_dir
):
    """Restore one saved model for single-step or rollout testing.

    The steps are described in the module description (*Model preparation*).
    The input and output dimensions are taken from the first sample of the
    first test trajectory.

    Args:
        run_name: Label of the model (error messages).
        checkpoint_file: Checkpoint file name in `model_dir`.
        test_filepaths: Paths of the test trajectories.
        args: Current settings; fallback for past_steps and device when the
            checkpoint settings do not contain them. args.dt is the time
            step of the test data (`dataset_time_step`).
        model_dir: Directory of the checkpoint and its metadata file.

    Returns:
        Context dictionary (see the module description).

    Used by: evaluate_models.
    """
    # Settings of the checkpoint (metadata file)
    model_args = load_model_args(model_dir, checkpoint_file)

    past_steps = resolve_model_past_steps(
        model_args=model_args, fallback_past_steps=args.past_steps
    )

    if not hasattr(model_args, "past_steps"):
        model_args.past_steps = past_steps

    # Device of the checkpoint settings, or the CPU when CUDA is not available
    device = resolve_device(getattr(model_args, "device", args.device))

    # The model must be applied with the time step it was trained with
    dt = float(args.dt)
    model_dt = getattr(model_args, "dt", None)

    if model_dt is not None and not np.isclose(float(model_dt), dt):
        raise ValueError(
            f"{run_name} was trained with a time step of {model_dt} years, "
            f"but the test data has snapshot_interval_years = {dt}"
        )

    model_path = Path(model_dir) / checkpoint_file

    if not model_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found:\n{model_path}")

    # Normalization statistics from the metadata file
    stats = load_model_stats(model_dir, model_path.name)

    if not isinstance(stats, (list, tuple)):
        raise TypeError(
            f"The statistics file for {run_name} does not contain a list or tuple"
        )

    if len(stats) < 6:
        raise ValueError(
            f"The statistics file for {run_name} contains only {len(stats)} objects"
        )

    # Model dimensions from one test sample
    sample_dataset, sample_metadata = load_trajectory_for_model(
        test_filepaths[0], past_steps, model_args
    )

    if len(sample_dataset) == 0:
        raise ValueError(f"Sample trajectory {Path(test_filepaths[0]).name} is empty")

    sample = sample_dataset[0]

    if getattr(sample, "edge_attr", None) is None:
        raise ValueError("The test sample does not contain edge_attr")

    num_node_features = int(sample.x.shape[-1])
    num_edge_features = int(sample.edge_attr.shape[-1])
    num_output_features = int(sample.y.shape[-1])

    # Align the encoding blocks of the checkpoint with the channels in the data
    match_encodings_to_data(
        model_args, encoding_layout_for_model(model_args, sample_metadata)
    )
    check_encoding_channels(
        sample_dataset[:1],
        num_encoding_channels(model_args),
        name=Path(test_filepaths[0]).name,
    )

    # Rebuild the architecture and restore the saved weights
    model = choose_model(
        num_node_features,
        num_edge_features,
        num_output_features,
        model_args,
        device=device,
    )

    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    num_trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )

    return {
        "args": model_args,
        "model": model,
        "model_path": model_path,
        "checkpoint_file": checkpoint_file,
        "past_steps": past_steps,
        "device": device,
        "dt": dt,
        "num_trainable": num_trainable,
        "stats_cpu": stats_to_device(stats, torch.device("cpu")),
        "stats": stats_to_device(stats, device),
    }
