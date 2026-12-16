"""Metadata files.

**Metadata file.** Every checkpoint `<name>.pt` has one metadata file `<name>_metadata.nc`:

| Content | Stored as |
|---|---|
| normalization statistics | variables `mean_x`, `std_x`, `mean_edge`, `std_edge`, `mean_y`, `std_y`; attribute `normalization_counts_json` |
| all settings (`vars(args)`) | attribute `args_json` |
| data split: source, file-name filter, split settings and the files of every split | key `data_split` in `args_json` |
| input, edge and target channel names | attributes `input_feature_names_json`, `edge_feature_names_json`, `target_feature_names_json` |
| datasets used (files, parameterizations, seeds, sample counts, years, value ranges) | attribute `datasets_json` |
| training information (best epoch, losses, training time, device, parameter count, physics floor) | attribute `training_json` |

Testing reads the statistics and settings from the metadata file (`load_model_args`, `load_model_stats`); a checkpoint without metadata file cannot be tested.
"""

import json
from datetime import datetime
from datetime import timezone
from pathlib import Path
import numpy as np
import torch
import xarray as xr
from icemesh.nb_constants import H_IDX
from icemesh.nb_constants import MELT_IDX
from icemesh.nb_constants import SMB_IDX
from icemesh.nb_constants import U_IDX
from icemesh.nb_constants import V_IDX
from icemesh.nb_utilities import objectview


def model_metadata_path(model_dir, checkpoint_file):
    """Return the path of the metadata file of a checkpoint file.

    For <name>.pt the metadata file is <name>_metadata.nc.

    Used by: train, load_model_metadata, required_model_metadata.
    """
    return Path(model_dir) / f"{Path(checkpoint_file).stem}_metadata.nc"


def describe_dataset(dataset):
    """Summarize a TrajectoryWindowDataset for the metadata file.

    The summary contains the numbers of trajectories, seeds and samples, the
    trajectories per parameterization, window settings, mesh size, years, value
    ranges and file names.

    Returns:
        Dictionary, or None for an empty or missing dataset.

    Used by: train.
    """
    if dataset is None or not hasattr(dataset, "sequences") or not dataset.sequences:
        return None

    sequences = dataset.sequences
    parameterizations = [
        str(s["metadata"].get("parameterization", "unknown")) for s in sequences
    ]
    seeds = {
        (
            s["metadata"].get("parameterization"),
            s["metadata"].get("smb"),
            s["metadata"].get("basal_melt_tuning_value"),
        )
        for s in sequences
    }

    def value_range(channel):
        """Return the minimum and maximum of one field channel over all trajectories."""
        return [
            float(min(s["fields"][..., channel].min() for s in sequences)),
            float(max(s["fields"][..., channel].max() for s in sequences)),
        ]

    return {
        "n_trajectories": len(sequences),
        "n_seeds": len(seeds),
        "trajectories_per_parameterization": {
            p: parameterizations.count(p) for p in sorted(set(parameterizations))
        },
        "n_samples_per_epoch": len(dataset),
        "n_start_times_total": sum(len(starts) for starts in dataset.start_times),
        "start_time_stride": dataset.stride,
        "past_steps": dataset.past_steps,
        "future_steps": dataset.future_steps,
        "n_nodes": int(sequences[0]["fields"].shape[1]),
        "time_steps_per_trajectory": [
            int(min(s["fields"].shape[0] for s in sequences)),
            int(max(s["fields"].shape[0] for s in sequences)),
        ],
        "years": [
            int(min(s["time_index"][0] for s in sequences)),
            int(max(s["time_index"][-1] for s in sequences)),
        ],
        "value_ranges": {
            "u [m/yr]": value_range(U_IDX),
            "v [m/yr]": value_range(V_IDX),
            "h [m]": value_range(H_IDX),
            "SMB [m/yr]": value_range(SMB_IDX),
            "melt forcing (scaled 0-1)": value_range(MELT_IDX),
        },
        "files": [s["name"] for s in sequences],
    }


def input_feature_names(dataset):
    """Return the names of the model input channels of a TrajectoryWindowDataset.

    The physical fields come first, then the static encodings. An empty list
    is returned when the dataset holds no trajectories.

    Used by: train.
    """
    if dataset is None or not hasattr(dataset, "sequences") or not dataset.sequences:
        return []

    sequence = dataset.sequences[0]
    field_names = json.loads(sequence["metadata"]["field_names_json"])

    return [field_names[i] for i in sequence["input_field_index"]] + list(
        sequence["static_names"]
    )


def save_model_metadata(
    path, args, stats_list, feature_names=None, datasets=None, training=None
):
    """Write the metadata file of a checkpoint (see the module description).

    Args:
        path: Destination <name>_metadata.nc.
        args: Settings; Path values are stored as strings.
        stats_list: [mean_x, std_x, mean_edge, std_edge, mean_y, std_y, counts].
        feature_names: Names of the input channels.
        datasets: Output of describe_dataset per split.
        training: Training information (see train).

    Used by: train.
    """
    mean_x, std_x, mean_edge, std_edge, mean_y, std_y, counts = stats_list

    def values(tensor):
        """Convert a tensor to a float64 NumPy array on the CPU."""
        return np.asarray(tensor.detach().cpu().numpy(), dtype=np.float64)

    settings = {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in vars(args).items()
    }

    if getattr(args, "velocity_target", "tendency") == "state":
        target_names = ["u", "v", "dh/dt"]
    else:
        target_names = ["du/dt", "dv/dt", "dh/dt"]

    dataset = xr.Dataset(
        data_vars={
            # Normalization statistics, computed from the training data
            "mean_x": (("input_feature",), values(mean_x)),
            "std_x": (("input_feature",), values(std_x)),
            "mean_edge": (("edge_feature",), values(mean_edge)),
            "std_edge": (("edge_feature",), values(std_edge)),
            "mean_y": (("target_feature",), values(mean_y)),
            "std_y": (("target_feature",), values(std_y)),
        },
        attrs={
            "title": "IceGraph model metadata",
            "description": (
                "Normalization statistics, all training settings (args_json), the datasets "
                "used (datasets_json) and training information (training_json) of the "
                "checkpoint with the same name (.pt)."
            ),
            "model_name": Path(path).name.replace("_metadata.nc", ""),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "args_json": json.dumps(settings),
            "normalization_counts_json": json.dumps(counts),
            "input_feature_names_json": json.dumps(feature_names or []),
            "edge_feature_names_json": json.dumps(["dx", "dy", "distance"]),
            "target_feature_names_json": json.dumps(target_names),
            "datasets_json": json.dumps(datasets or {}),
            "training_json": json.dumps(training or {}),
        },
    )

    dataset.to_netcdf(path)
    dataset.close()


def load_model_metadata(model_dir, checkpoint_file):
    """Read the metadata file <name>_metadata.nc of a checkpoint.

    Returns:
        Dictionary with "args" (objectview), "stats" (list as returned by
        compute_stats), "input_feature_names", "datasets" and "training", or
        None when the checkpoint has no metadata file.

    Used by: required_model_metadata.
    """
    path = model_metadata_path(model_dir, checkpoint_file)

    if not path.is_file():
        return None

    with xr.open_dataset(path) as open_dataset:
        dataset = open_dataset.load()

    def tensor(name):
        """Read one variable of the metadata file as a float32 tensor."""
        return torch.tensor(dataset[name].values, dtype=torch.float32)

    return {
        "args": objectview(json.loads(dataset.attrs["args_json"])),
        "stats": [
            tensor("mean_x"),
            tensor("std_x"),
            tensor("mean_edge"),
            tensor("std_edge"),
            tensor("mean_y"),
            tensor("std_y"),
            json.loads(dataset.attrs["normalization_counts_json"]),
        ],
        "input_feature_names": json.loads(
            dataset.attrs.get("input_feature_names_json", "[]")
        ),
        "datasets": json.loads(dataset.attrs.get("datasets_json", "{}")),
        "training": json.loads(dataset.attrs.get("training_json", "{}")),
    }


def required_model_metadata(model_dir, checkpoint_file):
    """Return the metadata of a checkpoint (load_model_metadata).

    Raise an error when the checkpoint has no metadata file.

    Used by: load_model_stats, load_model_args.
    """
    metadata = load_model_metadata(model_dir, checkpoint_file)

    if metadata is None:
        raise FileNotFoundError(
            f"{checkpoint_file} has no metadata file {model_metadata_path(model_dir, checkpoint_file).name} in {model_dir}. "
            "Every checkpoint needs this file for testing; it is written by train."
        )

    return metadata


def load_model_stats(model_dir, checkpoint_file):
    """Return the normalization statistics of a checkpoint from its metadata file.

    Used by: prepare_model_for_inference.
    """
    return required_model_metadata(model_dir, checkpoint_file)["stats"]


def load_model_args(model_dir, checkpoint_file):
    """Return the settings of a saved model from its metadata file.

    Used by: prepare_model_for_inference.
    """
    return required_model_metadata(model_dir, checkpoint_file)["args"]
