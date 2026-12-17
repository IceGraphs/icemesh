"""### 3.7 Trajectory files and on-the-fly samples.

**File format.** Every file holds one trajectory as a time series
(`format = "trajectory_sequence"`, written by the preprocessing).
Every time step is stored once:

| Variable | Dimensions | Content |
|---|---|---|
| `fields` | [time, node, 8] | physical fields in the channel order of
section 3.1; channel 6 holds the scaled melt forcing |
| `encodings` | [node, C] | static one-hot channels (node types,
parameterizations) |
| `basal_melt` | [time, node] | basal melt stored by Kori-ULB [m/yr] |
| `time_index` | [time] | simulation year of every snapshot |
| `mesh_x`, `mesh_y` | [node] | node coordinates [m] |
| `directed_edge_index` | [edge, 2] | source and target node of every
directed edge (both directions stored) |
| `edge_attr` | [edge, 3] | `[dx, dy, distance]` per edge |
| `face_nodes` | [face, 3] | triangles of the mesh |

Required attributes: `format`, `selected_feature_indices_json` (indices
into the concatenation of `fields` and `encodings`; all eight fields
must be selected in order), `field_names_json`, `encoding_names_json`
and `snapshot_interval_years`. Optional attributes: `trajectory_id`,
`parameterization`, `melt_forcing_name` and `melt_forcing_scaling_json`
(older names `melt_parameter_name`, `melt_parameter_scaling_json`;
linear bounds of the scaled melt forcing), `gammaT` and
`ocean_profile_json` (quadratic T_deep law, section 3.4); informative
attributes such as `smb` and `basal_melt_tuning_value` are not used.

**File check.** `trajectory_format_problems` checks every file when it
is loaded: required variables and attributes, dimensions, types and
shapes, finite values, non-negative thickness, the range of the scaled
melt parameter, the time axis (`time_index` steps equal to
`snapshot_interval_years`), node indices of edges and triangles, edges
in both directions, edge features consistent with the coordinates, the
one-hot encodings, and the optional melt-forcing scaling and
ocean-profile attributes. During loading (`load_split`) the file is also
compared with the settings (`num_node_types`, minimum length `past_steps
+ rollout_steps + 2`). All problems of a file are reported together.
`validate_trajectory_file(path)` runs the same check on a single file
without loading a dataset, for example to check a self-made file before
training.

**Time step.** `snapshot_interval_years` is the time step `dt` of the
model. It is not a setting: `dataset_time_step` reads it from the loaded
trajectories (section 4.3), which must all have the same value. Testing
requires that a checkpoint was trained with the time step of the test
data.

**Forcing convention.** Kori-ULB stores at time s the forcing of the
year that ended at s. The step s → s+1 is therefore driven by the
forcing stored at s+1, and every input frame s receives the SMB and melt
forcing of s+1.

**Samples.** `TrajectoryWindowDataset` builds a sample with start time t
only when it is requested (`build_window`), so only the time series are
kept in memory:

| Attribute | Shape | Content |
|---|---|---|
| `x` | [N, past_steps+1, F] | frames t-past_steps … t: physical fields
with the forcing of the next step, followed by the static encodings;
channel 6 holds the melt input |
| `y` | [N, 3] | `(state(t+1) - state(t)) / dt`, or `[u(t+1), v(t+1),
dh/dt]` for velocity_target "state" |
| `future_states` | [N, future_steps, 3] | true `u`, `v`, `h` at t+1 …
t+future_steps |
| `future_forcings` | [N, future_steps, 2] | SMB and scaled melt forcing
of the steps starting at t+1 … t+future_steps |
| `basal_melt` | [N] | melt of the step t → t+1, used only by the
physics loss |
| `melt_parameter`, `melt_bounds`, `melt_input_code`, `melt_gamma_t`,
`melt_ocean_profile` | [N], [N, 2], [N], [N], [N, 4] | scaled melt
forcing of the step and the data to recompute the melt input after noise
and in rollouts |
| `edge_index`, `edge_attr`, `mesh_pos`, `face` | | static mesh, shared
by all samples of a trajectory |
| `time_index`, `trajectory_id` | | year of the start time and
trajectory identifier |

Valid start times are t = past_steps … T-2-future_steps: the history
needs `past_steps` earlier frames, and the last future step needs the
forcing stored one step later. With `stride > 1` (training,
`start_time_stride`), only every stride-th start time per trajectory is
used, from a random offset that changes every epoch. Consecutive years
are nearly identical, so an epoch becomes `stride` times shorter while
over several epochs every year is used. Validation and testing use all
start times.

**Data split.** `resolve_data_split` selects the files in `DATASET_DIR`
with the file-name filter (`list_trajectory_files`,
`matches_dataset_pattern`) and splits them with `split_data` (section 2
and introduction, *Data split*). Mode `per_group` reads the group
attribute of every file without loading the data (`split_attributes`),
forms the groups (`group_files`) and assigns the files of each group
(`per_group_split`); mode `random` shuffles the files (`random_split`).
In test mode `test_mode_files` returns all selected files without a
split.

**Loading.** `configure_parameterizations` reads the basal-melt
parameterizations from the files (section 3.2), and `load_split` loads
one split as a `TrajectoryWindowDataset`. `load_trajectory_for_model`
prepares one test trajectory for a saved model (its history length,
parameterization selection, melt input and velocity target).
"""

import fnmatch
import json
import random
from collections import defaultdict
from pathlib import Path
import netCDF4
import numpy as np
import torch
import xarray as xr
from torch_geometric.data import Data
from tqdm import tqdm
from icemesh.nb_basal_melt import DEFAULT_OCEAN_PROFILE
from icemesh.nb_basal_melt import _melt_forcing_attribute
from icemesh.nb_basal_melt import _melt_input_mode
from icemesh.nb_basal_melt import _melt_input_values
from icemesh.nb_basal_melt import _mismip_melt
from icemesh.nb_basal_melt import _ocean_profile_from_attributes
from icemesh.nb_basal_melt import _quadratic_tdeep_melt
from icemesh.nb_constants import BED_IDX
from icemesh.nb_constants import FORCING_CHANNELS
from icemesh.nb_constants import H_IDX
from icemesh.nb_constants import HAF_IDX
from icemesh.nb_constants import MELT_IDX
from icemesh.nb_constants import MELT_LAW_CODES
from icemesh.nb_constants import STATE_CHANNELS
from icemesh.nb_node_encoding import _encoding_block_of
from icemesh.nb_node_encoding import _selected_parameterizations
from icemesh.nb_targets import _velocity_target_mode

# Variables of a trajectory_sequence file: (number of dimensions,
# "integer" or "number")
TRAJECTORY_VARIABLES = {
    "fields": (3, "number"),
    "encodings": (2, "number"),
    "basal_melt": (2, "number"),
    "time_index": (1, "integer"),
    "mesh_x": (1, "number"),
    "mesh_y": (1, "number"),
    "directed_edge_index": (2, "integer"),
    "edge_attr": (2, "number"),
    "face_nodes": (2, "integer"),
}

# Global attributes that every trajectory_sequence file must have
TRAJECTORY_ATTRIBUTES = (
    "format",
    "snapshot_interval_years",
    "field_names_json",
    "encoding_names_json",
    "selected_feature_indices_json",
)

NUM_FIELDS = 8  # physical fields per node (channel table of section 3.1)


def _trajectory_format_problems(dataset, args=None):
    """Check a trajectory file against the trajectory_sequence format.

    Check an opened trajectory file against the trajectory_sequence
    format (see the description above) and return the problems found as
    readable messages. An empty list means that the file can be used.

    The check covers the required variables and attributes, their
    dimensions, types and shapes, finite values, the index ranges of
    edges and triangles, the consistency of the edge features with the
    node coordinates, the time axis and the one-hot encodings. With
    `args`, the file is also checked against the settings: the number of
    node-type channels (num_node_types) and the minimum length of
    past_steps + rollout_steps + 2 snapshots.

    Args:
        dataset: Opened xarray Dataset of one trajectory file.
        args: Settings (objectview), or None for a format check only.

    Returns:
        List of problem descriptions.

    Used by: validate_trajectory_file, load_trajectory_sequence.
    """
    problems = []
    attrs = dataset.attrs

    if attrs.get("format") != "trajectory_sequence":
        problems.append(
            f"attribute 'format' is {attrs.get('format')!r}, expected 'trajectory_sequence'"
        )

    missing_variables = [
        name for name in TRAJECTORY_VARIABLES if name not in dataset.variables
    ]
    missing_attributes = [name for name in TRAJECTORY_ATTRIBUTES if name not in attrs]

    if missing_variables:
        problems.append(f"missing variables: {', '.join(missing_variables)}")

    if missing_attributes:
        problems.append(f"missing attributes: {', '.join(missing_attributes)}")

    if missing_variables or missing_attributes:
        return problems

    # Number of dimensions and data types
    for name, (ndim, kind) in TRAJECTORY_VARIABLES.items():
        variable = dataset[name]

        if variable.ndim != ndim:
            problems.append(f"'{name}' has {variable.ndim} dimensions, expected {ndim}")

        if kind == "integer" and not np.issubdtype(variable.dtype, np.integer):
            problems.append(
                f"'{name}' has type {variable.dtype}, expected an integer type"
            )
        elif kind == "number" and not np.issubdtype(variable.dtype, np.number):
            problems.append(
                f"'{name}' has type {variable.dtype}, expected a numeric type"
            )

    if problems:
        return problems

    # Shapes: T time steps, N nodes, E directed edges, C encoding
    # channels
    T, N, n_fields = dataset["fields"].shape
    E = dataset["directed_edge_index"].shape[0]
    C = dataset["encodings"].shape[1]

    expected_shapes = {
        "fields": (T, N, NUM_FIELDS),
        "encodings": (N, C),
        "basal_melt": (T, N),
        "time_index": (T,),
        "mesh_x": (N,),
        "mesh_y": (N,),
        "directed_edge_index": (E, 2),
        "edge_attr": (E, 3),
        "face_nodes": (dataset["face_nodes"].shape[0], 3),
    }

    for name, shape in expected_shapes.items():
        if tuple(dataset[name].shape) != shape:
            problems.append(
                f"'{name}' has shape {tuple(dataset[name].shape)}, expected {shape} "
                f"(T={T} time steps, N={N} nodes, E={E} edges, C={C} encoding channels)"
            )

    if problems:
        return problems

    # Attributes
    try:
        dt = float(attrs["snapshot_interval_years"])
    except (TypeError, ValueError):
        dt = None

    if dt is None or not np.isfinite(dt) or dt <= 0:
        problems.append(
            f"attribute 'snapshot_interval_years' must be a positive number, "
            f"received {attrs['snapshot_interval_years']!r}"
        )

    decoded = {}

    for name in (
        "field_names_json",
        "encoding_names_json",
        "selected_feature_indices_json",
    ):
        try:
            decoded[name] = json.loads(str(attrs[name]))
        except json.JSONDecodeError:
            problems.append(f"attribute '{name}' is not valid JSON")
            continue

        if not isinstance(decoded[name], list):
            problems.append(f"attribute '{name}' must be a JSON list")
            decoded.pop(name)

    field_names = decoded.get("field_names_json")
    encoding_names = decoded.get("encoding_names_json")
    selected = decoded.get("selected_feature_indices_json")

    if field_names is not None and len(field_names) != NUM_FIELDS:
        problems.append(
            f"'field_names_json' has {len(field_names)} names, expected {NUM_FIELDS}"
        )

    if encoding_names is not None and len(encoding_names) != C:
        problems.append(
            f"'encoding_names_json' has {len(encoding_names)} names, but 'encodings' has {C} channels"
        )
        encoding_names = None

    if selected is not None:
        if not all(isinstance(index, int) for index in selected):
            problems.append("'selected_feature_indices_json' must contain integers")
            selected = None
        elif selected[:NUM_FIELDS] != list(range(NUM_FIELDS)):
            problems.append(
                f"'selected_feature_indices_json' must start with 0 ... {NUM_FIELDS - 1} "
                f"(all physical fields, in order), received {selected[:NUM_FIELDS]}"
            )
            selected = None
        elif any(
            not NUM_FIELDS <= index < NUM_FIELDS + C for index in selected[NUM_FIELDS:]
        ) or (len(set(selected)) != len(selected)):
            problems.append(
                f"'selected_feature_indices_json' must continue with distinct encoding indices "
                f"between {NUM_FIELDS} and {NUM_FIELDS + C - 1}, received {selected[NUM_FIELDS:]}"
            )
            selected = None

    # Melt-forcing scaling and ocean profile (optional attributes)
    raw_scaling = _melt_forcing_attribute(attrs, "scaling_json")

    if raw_scaling is not None:
        try:
            scaling = json.loads(str(raw_scaling))
        except json.JSONDecodeError:
            scaling = None

        bounds = scaling.get("bounds") if isinstance(scaling, dict) else None

        if not (
            isinstance(bounds, list)
            and len(bounds) == 2
            and all(isinstance(b, (int, float)) for b in bounds)
        ):
            problems.append(
                'attribute melt_forcing_scaling_json must be a JSON object with "bounds": [min, max]'
            )

    raw_profile = attrs.get("ocean_profile_json")

    if raw_profile is not None and raw_profile != "":
        try:
            profile = json.loads(str(raw_profile))
        except json.JSONDecodeError:
            profile = None

        if (
            not isinstance(profile, dict)
            or any(key not in DEFAULT_OCEAN_PROFILE for key in profile)
            or any(not isinstance(value, (int, float)) for value in profile.values())
        ):
            problems.append(
                f"attribute ocean_profile_json must be a JSON object with numeric entries out of "
                f"{list(DEFAULT_OCEAN_PROFILE)}"
            )
        elif profile.get("profile_depth", 1.0) <= 0:
            problems.append("ocean_profile_json: profile_depth must be positive")

    # Values
    for name in ("fields", "basal_melt", "mesh_x", "mesh_y", "edge_attr", "encodings"):
        if not np.all(np.isfinite(dataset[name].values)):
            problems.append(f"'{name}' contains NaN or infinite values")

    fields = dataset["fields"].values

    if np.any(fields[..., H_IDX] < 0):
        problems.append("'fields' channel 2 (ice thickness) contains negative values")

    melt_channel = fields[..., MELT_IDX]

    if melt_channel.min() < -1e-6 or melt_channel.max() > 1 + 1e-6:
        problems.append(
            f"'fields' channel 6 (scaled melt forcing) must lie in [0, 1], "
            f"found [{melt_channel.min():.4g}, {melt_channel.max():.4g}]"
        )

    time_index = dataset["time_index"].values

    if T > 1 and dt is not None and dt > 0 and not np.allclose(np.diff(time_index), dt):
        problems.append(
            f"the steps of 'time_index' ({sorted(set(np.diff(time_index).tolist()))[:5]}) "
            f"differ from snapshot_interval_years ({dt})"
        )

    # Mesh: index ranges, both edge directions, edge features
    edge_index = dataset["directed_edge_index"].values.astype(np.int64)
    faces = dataset["face_nodes"].values.astype(np.int64)

    for name, indices in (("directed_edge_index", edge_index), ("face_nodes", faces)):
        if indices.size and (indices.min() < 0 or indices.max() >= N):
            problems.append(
                f"'{name}' contains node indices outside 0 ... {N - 1} (indices are 0-based)"
            )

    if not problems and E:
        source, target = edge_index[:, 0], edge_index[:, 1]

        if not np.all(np.isin(target * N + source, source * N + target)):
            problems.append(
                "'directed_edge_index' does not contain every edge in both directions"
            )

        mesh_x = dataset["mesh_x"].values.astype(np.float64)
        mesh_y = dataset["mesh_y"].values.astype(np.float64)
        edge_attr = dataset["edge_attr"].values.astype(np.float64)

        node_distance = np.hypot(
            mesh_x[target] - mesh_x[source], mesh_y[target] - mesh_y[source]
        )
        tolerance = 1e-3 * max(float(node_distance.mean()), 1.0)

        if not np.allclose(
            np.abs(edge_attr[:, 0]),
            np.abs(mesh_x[target] - mesh_x[source]),
            atol=tolerance,
        ) or (
            not np.allclose(
                np.abs(edge_attr[:, 1]),
                np.abs(mesh_y[target] - mesh_y[source]),
                atol=tolerance,
            )
        ):
            problems.append(
                "'edge_attr' columns 0 and 1 do not match the coordinate differences of the edge nodes"
            )

        if not np.allclose(edge_attr[:, 2], node_distance, atol=tolerance):
            problems.append(
                "'edge_attr' column 2 does not match the distance between the edge nodes"
            )

    # One-hot encodings
    encodings = dataset["encodings"].values

    if not np.all((encodings == 0) | (encodings == 1)):
        problems.append("'encodings' must contain only 0 and 1")
    elif encoding_names is not None:
        blocks = [_encoding_block_of(str(name)) for name in encoding_names]
        unknown = [
            name
            for name, block in zip(encoding_names, blocks, strict=True)
            if block is None
        ]

        if unknown:
            problems.append(
                f"unknown encoding channel names {unknown}; node types and parameterizations "
                f"must use the names listed in ENCODING_BLOCK_NAMES"
            )

        node_columns = [
            i for i, block in enumerate(blocks) if block == "num_node_types"
        ]
        parameterization_columns = [
            i for i, block in enumerate(blocks) if block == "num_parameterizations"
        ]

        if node_columns and not np.all(encodings[:, node_columns].sum(axis=1) == 1):
            problems.append("every node must have exactly one active node-type channel")

        if parameterization_columns:
            active = encodings[:, parameterization_columns]

            if not np.all(active.sum(axis=1) == 1) or not np.all(active == active[:1]):
                problems.append(
                    "all nodes must have the same single active parameterization channel"
                )

        # Comparison with the settings
        if args is not None and selected is not None:
            selected_node_types = [
                index - NUM_FIELDS
                for index in selected[NUM_FIELDS:]
                if blocks[index - NUM_FIELDS] == "num_node_types"
            ]
            expected_node_types = int(getattr(args, "num_node_types", 0) or 0)

            if len(selected_node_types) != expected_node_types:
                problems.append(
                    f"the file selects {len(selected_node_types)} node-type channels, "
                    f"but num_node_types is {expected_node_types}"
                )

    if args is not None:
        minimum_length = int(args.past_steps) + int(args.rollout_steps) + 2

        if T < minimum_length:
            problems.append(
                f"the trajectory has {T} snapshots; past_steps = {args.past_steps} and "
                f"rollout_steps = {args.rollout_steps} need at least {minimum_length}"
            )

    return problems


def _validate_trajectory_file(netcdf_path, args=None):
    """Validate a trajectory file.

    Check one trajectory file against the trajectory_sequence format and
    print the result.

    Intended for checking a new or self-made dataset
    before training, for example validate_trajectory_file("my_file.nc").

    Args:
        netcdf_path: Path of the file.
        args: Settings (objectview) for the additional checks of
            trajectory_format_problems, or None.

    Returns:
        List of problem descriptions; empty when the file can be used.

    Used by: users of the notebook (stand-alone file check).
    """
    netcdf_path = Path(netcdf_path)

    try:
        with xr.open_dataset(netcdf_path) as dataset:
            problems = _trajectory_format_problems(dataset, args)
    except (OSError, ValueError) as exc:
        problems = [f"the file cannot be opened as NetCDF ({exc})"]

    if problems:
        print(f"{netcdf_path.name}: {len(problems)} problem(s)")
        print("\n".join(f"  - {problem}" for problem in problems))
    else:
        print(f"{netcdf_path.name}: OK")

    return problems


def _dataset_time_step(datasets):
    """Return the time step.

    In years of the loaded trajectories (snapshot_interval_years).

    All trajectories must have the same time step, because the model is
    trained and applied with one time step.

    Args:
        datasets: TrajectoryWindowDataset objects; None entries are
            skipped.

    Returns:
        The common time step as a float.

    Used by: section 4.3.
    """
    time_steps = {
        sequence["name"]: sequence["dt"]
        for dataset in datasets
        if dataset is not None
        for sequence in dataset.sequences
    }

    if not time_steps:
        raise ValueError("No trajectories loaded; the time step cannot be determined")

    values = sorted(set(time_steps.values()))

    if len(values) > 1:
        examples = {
            value: next(name for name, dt in time_steps.items() if dt == value)
            for value in values
        }
        raise ValueError(
            f"The trajectories have different snapshot_interval_years {values}; for example: {examples}"
        )

    return float(values[0])


def _load_trajectory_sequence(netcdf_path, args=None):
    """Read one time-series trajectory file into memory.

    The input selection stored in the file
    (selected_feature_indices_json, indices into fields + encodings)
    decides which channels the model receives. All eight physical fields
    must be selected in order, because the rollouts use fixed channel
    positions. The file is checked with trajectory_format_problems (with
    `args`: also against the settings).

    Returns:
        Dictionary with the tensors and metadata of the trajectory
        (keys: name, trajectory_id, melt_bounds, melt_input,
        melt_input_code, melt_gamma_t, melt_ocean_profile, fields,
        basal_melt, time_index, dt, input_field_index, static_x,
        static_names, mesh_pos, edge_index, edge_attr, face, metadata).

    Used by: load_split, load_trajectory_for_model.
    """
    netcdf_path = Path(netcdf_path)

    with xr.open_dataset(netcdf_path) as open_dataset:
        dataset = open_dataset.load()

    attrs = dataset.attrs

    if attrs.get("format") != "trajectory_sequence":
        raise ValueError(
            f"{netcdf_path.name} is not a trajectory_sequence file (attribute 'format' is {attrs.get('format')!r}). "
            "See the section Data format of the introduction."
        )

    problems = _trajectory_format_problems(dataset, args)

    if problems:
        raise ValueError(
            f"{netcdf_path.name} does not match the trajectory_sequence format:\n"
            + "\n".join(f"  - {problem}" for problem in problems)
        )

    fields = torch.from_numpy(np.asarray(dataset["fields"].values, dtype=np.float32))
    encodings = torch.from_numpy(
        np.asarray(dataset["encodings"].values, dtype=np.float32)
    )
    n_fields = fields.shape[-1]

    selected = [
        int(index) for index in json.loads(attrs["selected_feature_indices_json"])
    ]
    field_names = json.loads(attrs["field_names_json"])
    encoding_names = json.loads(attrs["encoding_names_json"])

    # Split the selection into time-varying fields and static encodings
    input_field_index = [index for index in selected if index < n_fields]
    input_encoding_index = [index - n_fields for index in selected if index >= n_fields]

    if input_field_index != list(range(n_fields)):
        raise ValueError(
            f"{netcdf_path.name}: all {n_fields} physical fields must be selected in order, because "
            "the rollouts use fixed channel positions (u, v, h, b, s, SMB, melt, HAF)"
        )

    metadata = dict(attrs)
    metadata["selected_feature_names"] = [
        field_names[index] for index in input_field_index
    ] + [encoding_names[index] for index in input_encoding_index]

    # The scaled melt forcing maps linearly to the forcing itself (for
    # example T_deep) through these bounds
    raw_scaling = _melt_forcing_attribute(attrs, "scaling_json")
    melt_scaling = json.loads(str(raw_scaling)) if raw_scaling is not None else {}
    melt_bounds = melt_scaling.get("bounds")

    if melt_bounds is not None and melt_scaling.get("axis", "linear") != "linear":
        melt_bounds = None  # only a linear scaling can be inverted here

    return {
        "name": netcdf_path.name,
        "trajectory_id": str(attrs.get("trajectory_id", netcdf_path.stem)),
        "melt_bounds": None
        if melt_bounds is None
        else torch.tensor(melt_bounds, dtype=torch.float32),
        "melt_input": "forcing",
        "melt_input_code": MELT_LAW_CODES["forcing"],
        # Fixed gammaT and ocean profile of the quadratic T_deep law
        # (melt_input "field")
        "melt_gamma_t": float(attrs.get("gammaT", 0.0)),
        "melt_ocean_profile": _ocean_profile_from_attributes(attrs),
        "fields": fields,
        "basal_melt": torch.from_numpy(
            np.asarray(dataset["basal_melt"].values, dtype=np.float32)
        ),
        "time_index": np.asarray(dataset["time_index"].values, dtype=np.int64),
        "dt": float(attrs["snapshot_interval_years"]),
        "input_field_index": input_field_index,
        # Static one-hot channels the model receives, [N, C]
        "static_x": encodings[:, input_encoding_index],
        "static_names": [encoding_names[index] for index in input_encoding_index],
        "mesh_pos": torch.from_numpy(
            np.column_stack(
                [dataset["mesh_x"].values, dataset["mesh_y"].values]
            ).astype(np.float32)
        ),
        "edge_index": torch.from_numpy(
            np.asarray(dataset["directed_edge_index"].values, dtype=np.int64)
        ).T.contiguous(),
        "edge_attr": torch.from_numpy(
            np.asarray(dataset["edge_attr"].values, dtype=np.float32)
        ),
        "face": torch.from_numpy(
            np.asarray(dataset["face_nodes"].values, dtype=np.int64)
        ).T.contiguous(),
        "metadata": metadata,
    }


def _select_sequence_parameterizations(sequence, selected_names):
    """Keep only the one-hot channels.

    Keep only the one-hot channels of the selected parameterizations in
    a loaded trajectory, in the order stored in the file. The trajectory
    must belong to one of the selected parameterizations.

    Returns:
        A shallow copy of the sequence dictionary with reduced static_x
        and static_names.

    Used by: load_split, load_trajectory_for_model.
    """
    static_names = sequence["static_names"]
    is_parameterization = [
        _encoding_block_of(name) == "num_parameterizations" for name in static_names
    ]
    parameterization_columns = [i for i, flag in enumerate(is_parameterization) if flag]
    other_columns = [i for i, flag in enumerate(is_parameterization) if not flag]

    available = [static_names[i] for i in parameterization_columns]
    missing = [name for name in selected_names if name not in available]

    if missing:
        raise ValueError(
            f"{sequence['name']}: parameterizations {missing} have no channel ({available})"
        )

    kept = [i for i in parameterization_columns if static_names[i] in selected_names]

    if not torch.all(sequence["static_x"][:, kept].sum(dim=-1) == 1):
        raise ValueError(
            f"{sequence['name']} does not belong to the selected parameterizations {selected_names}"
        )

    columns = other_columns + kept

    selected_sequence = dict(sequence)
    selected_sequence["static_x"] = sequence["static_x"][:, columns]
    selected_sequence["static_names"] = [static_names[i] for i in columns]

    return selected_sequence


def _sequence_melt_law(sequence):
    """Return the implemented melt law.

    Return the implemented melt law of a trajectory (a key of
    MELT_LAW_CODES), or None when its melt field cannot be computed:
    - "quadratic_tdeep": parameterization "quadratic", melt forcing
      "T_deep" and gammaT > 0;
    - "mismip": parameterization "mismip" (melt forcing meltfac).

    Used by: set_sequence_melt_input, step_basal_melt.
    """
    metadata = sequence["metadata"]
    parameterization = metadata.get("parameterization")

    if parameterization == "mismip":
        return "mismip"

    if (
        parameterization == "quadratic"
        and _melt_forcing_attribute(metadata, "name") == "T_deep"
        and sequence.get("melt_gamma_t", 0.0) > 0
    ):
        return "quadratic_tdeep"

    return None


def _set_sequence_melt_input(sequence, melt_input):
    """Choose the basal-melt input of the model.

    For a trajectory (args.melt_input, see MELT_INPUT_CODES).

    "forcing" works for every trajectory; "field" needs an implemented
    melt law (sequence_melt_law) and a linear melt_forcing_scaling_json.

    Returns:
        A shallow copy of the sequence dictionary with melt_input and
        melt_input_code set.

    Used by: load_split, load_trajectory_for_model.
    """
    melt_input = _melt_input_mode(melt_input)
    melt_law = "forcing"

    if melt_input == "field":
        melt_law = _sequence_melt_law(sequence)

        if melt_law is None:
            raise ValueError(
                f"{sequence['name']}: melt_input 'field' needs an implemented melt law (parameterization "
                f"'quadratic' with melt forcing 'T_deep' and gammaT > 0, or 'mismip'); this trajectory uses "
                f"{sequence['metadata'].get('parameterization')!r}. Use melt_input 'forcing' instead."
            )

        if sequence.get("melt_bounds") is None:
            raise ValueError(
                f"{sequence['name']}: no linear melt_forcing_scaling_json, the melt forcing cannot be recovered"
            )

    selected_sequence = dict(sequence)
    selected_sequence["melt_input"] = melt_input
    selected_sequence["melt_input_code"] = MELT_LAW_CODES[melt_law]

    return selected_sequence


def _step_basal_melt(sequence, t):
    """Return the basal melt [m/yr].

    Return the basal melt [m/yr] that drives the step t -> t+1, for the
    physics loss.

    Kori-ULB stores at s the melt of the year that ended at s, computed
    with the geometry at s and the forcing of that year. The step t ->
    t+1 uses the forcing stored at t+1 and starts from the geometry at
    t:
    - implemented melt laws (sequence_melt_law): computed from the
      geometry at t and the forcing of t+1 (the formulas of the "field"
      melt input);
    - other parameterizations: the melt stored at t+1 (correct forcing,
      end-of-year geometry).

    Used by: build_window.
    """
    fields = sequence["fields"]
    melt_law = _sequence_melt_law(sequence)

    if melt_law is not None and sequence.get("melt_bounds") is not None:
        bounds = sequence["melt_bounds"]
        forcing = bounds[0] + fields[t + 1][:, MELT_IDX] * (bounds[1] - bounds[0])
        h, bed, haf = fields[t][:, H_IDX], fields[t][:, BED_IDX], fields[t][:, HAF_IDX]

        if melt_law == "mismip":
            return _mismip_melt(h, bed, haf, forcing)

        return _quadratic_tdeep_melt(
            h,
            bed,
            haf,
            forcing,
            sequence["melt_gamma_t"],
            sequence.get("melt_ocean_profile"),
        )

    return sequence["basal_melt"][t + 1]


def _build_window(sequence, t, past_steps, future_steps):
    """Build one sample of a trajectory with start time index t.

    See the sample table above for details.

    Every input frame s receives the forcing channels stored at s+1.
    Channel 6 becomes the melt input chosen with
    set_sequence_melt_input. future_forcings keeps the scaled melt
    forcing, so that rollouts can compute the melt input from the
    predicted geometry.

    Args:
        sequence: Trajectory dictionary from load_trajectory_sequence.
        t: Start time index (current time step).
        past_steps: Number of earlier frames in the input.
        future_steps: Number of future states and forcings.

    Returns:
        PyG Data object.

    Used by: TrajectoryWindowDataset.__getitem__.
    """
    fields = sequence["fields"]
    dt = sequence["dt"]
    num_nodes = fields.shape[1]

    melt_input_code = torch.full(
        (num_nodes,),
        sequence.get("melt_input_code", MELT_LAW_CODES["forcing"]),
        dtype=torch.long,
    )
    melt_gamma_t = torch.full(
        (num_nodes,), sequence.get("melt_gamma_t", 0.0), dtype=torch.float32
    )
    melt_ocean_profile = sequence.get(
        "melt_ocean_profile", torch.tensor(list(DEFAULT_OCEAN_PROFILE.values()))
    )
    melt_ocean_profile = melt_ocean_profile.expand(
        num_nodes, len(DEFAULT_OCEAN_PROFILE)
    ).contiguous()
    melt_bounds = sequence.get("melt_bounds")
    melt_bounds = (
        (torch.tensor([0.0, 1.0]) if melt_bounds is None else melt_bounds)
        .expand(num_nodes, 2)
        .contiguous()
    )

    # History: frames t-past_steps ... t, each with the forcing of its
    # step
    frames = []

    for s in range(t - past_steps, t + 1):
        frame = fields[s].clone()
        frame[:, FORCING_CHANNELS] = fields[s + 1][:, FORCING_CHANNELS]
        frame[:, MELT_IDX] = _melt_input_values(
            frame[:, H_IDX],
            frame[:, BED_IDX],
            frame[:, HAF_IDX],
            frame[:, MELT_IDX],
            melt_bounds,
            melt_input_code,
            melt_gamma_t,
            melt_ocean_profile,
        )
        frames.append(frame[:, sequence["input_field_index"]])

    dynamic = torch.stack(frames, dim=1)  # [N, H, F_fields]
    static = (
        sequence["static_x"].unsqueeze(1).expand(-1, past_steps + 1, -1)
    )  # [N, H, C]

    state_now = fields[t][:, STATE_CHANNELS]
    state_next = fields[t + 1][:, STATE_CHANNELS]

    future_states = fields[t + 1 : t + 1 + future_steps][:, :, STATE_CHANNELS].permute(
        1, 0, 2
    )
    future_forcings = fields[t + 2 : t + 2 + future_steps][
        :, :, FORCING_CHANNELS
    ].permute(1, 0, 2)

    y = (state_next - state_now) / dt

    if sequence.get("velocity_target", "tendency") == "state":
        # u and v at t+1 instead of du/dt and dv/dt
        y = torch.cat([state_next[:, :2], y[:, 2:3]], dim=-1)

    return Data(
        x=torch.cat([dynamic, static], dim=-1),
        y=y,
        future_states=future_states.contiguous(),
        future_forcings=future_forcings.contiguous(),
        edge_index=sequence["edge_index"],
        edge_attr=sequence["edge_attr"],
        mesh_pos=sequence["mesh_pos"],
        face=sequence["face"],
        time_index=int(sequence["time_index"][t]),
        trajectory_id=sequence["trajectory_id"],
        # Melt of the step t -> t+1 for the physics loss (not an input)
        basal_melt=_step_basal_melt(sequence, t),
        # Scaled melt forcing of the step t -> t+1, its bounds and the
        # chosen input, to rebuild the melt input after noise and in
        # rollouts
        melt_parameter=fields[t + 1][:, MELT_IDX].clone(),
        melt_bounds=melt_bounds,
        melt_input_code=melt_input_code,
        melt_gamma_t=melt_gamma_t,
        melt_ocean_profile=melt_ocean_profile,
    )


class TrajectoryWindowDataset(torch.utils.data.Dataset):
    """Samples of one or more trajectories.

    Built on the fly from time series.

    Every pair (trajectory, t) with t = past_steps ... T-2-future_steps
    is a possible sample. The DataLoader shuffles these pairs, so
    batches mix trajectories and times. With stride > 1,
    resample_start_times(epoch) selects every stride-th start time per
    trajectory from a random offset; call it at the start of every
    epoch.

    Args:
        sequences: Trajectory dictionaries from
            load_trajectory_sequence.
        past_steps: Number of earlier frames in the input.
        future_steps: Number of future states and forcings per sample
            (>= 1).
        stride: Use every stride-th start time per trajectory.
        seed: Seed of the start-time offsets (combined with the epoch).

    Used by: load_split, load_trajectory_for_model.
    """

    def __init__(self, sequences, past_steps, future_steps, stride=1, seed=0):
        if past_steps < 0 or future_steps < 1:
            raise ValueError("past_steps must be >= 0 and future_steps >= 1")

        if int(stride) < 1:
            raise ValueError(f"stride must be >= 1, received {stride}")

        self.sequences = list(sequences)
        self.past_steps = int(past_steps)
        self.future_steps = int(future_steps)
        self.stride = int(stride)
        self.seed = int(seed)

        # All possible start times per trajectory
        self.start_times = [
            list(
                range(
                    self.past_steps, sequence["fields"].shape[0] - 1 - self.future_steps
                )
            )
            for sequence in self.sequences
        ]

        if self.sequences and not any(self.start_times):
            raise ValueError(
                "No sample fits: the trajectories are too short for past_steps and future_steps"
            )

        self.resample_start_times(epoch=0)

    def resample_start_times(self, epoch):
        """Select the start times of an epoch.

        Every stride-th start time per trajectory, from a random offset
        that differs per trajectory and per epoch (reproducible through
        seed and epoch). Nothing changes for stride = 1.

        Used by: __init__, train.
        """
        generator = np.random.default_rng([self.seed, int(epoch)])

        self.index = []

        for sequence_index, starts in enumerate(self.start_times):
            offset = int(generator.integers(self.stride)) if self.stride > 1 else 0
            self.index += [(sequence_index, t) for t in starts[offset :: self.stride]]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, item):
        # Build sample `item` (an integer index or a slice) with
        # build_window.
        if isinstance(item, slice):
            return [self[i] for i in range(*item.indices(len(self)))]

        sequence_index, t = self.index[item]
        return _build_window(
            self.sequences[sequence_index], t, self.past_steps, self.future_steps
        )

    def __iter__(self):
        for item in range(len(self)):
            yield self[item]

    def first_sample_of_each_trajectory(self):
        """Return one sample per trajectory.

        For consistency checks of the static channels.

        Used by: section 4.3.
        """
        seen, samples = set(), []

        for item, (sequence_index, _) in enumerate(self.index):
            if sequence_index not in seen:
                seen.add(sequence_index)
                samples.append(self[item])

        return samples


# Names of the three splits
SPLIT_NAMES = ("train", "validation", "test")

# Modes of the data split (section 2)
SPLIT_MODES = ("per_group", "random")


def _matches_dataset_pattern(filename, pattern):
    """Check whether the filename matches the pattern.

    Return True when the base name of a file ends in .nc and matches the
    file-name filter DATASET_PATTERN ("*" is appended; empty: every .nc
    file).

    Used by: list_trajectory_files.
    """
    name = Path(filename).name
    return name.endswith(".nc") and fnmatch.fnmatch(name, (pattern or "") + "*")


def _list_trajectory_files(directory, pattern):
    """Return the names of the .nc files.

    Return the names of the .nc files directly in `directory` that match
    the file-name filter, sorted. Subfolders are not searched.

    Used by: resolve_data_split, test_mode_files.
    """
    directory = Path(directory)

    if not directory.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist:\n{directory}")

    return sorted(
        path.name
        for path in directory.iterdir()
        if path.is_file() and _matches_dataset_pattern(path.name, pattern)
    )


def _as_name_list(value):
    """Return a setting as a list of names.

    Return a setting that may be None, one name or a list of names as a
    list of names.

    Used by: split_data.
    """
    if value is None:
        return []

    if isinstance(value, str):
        return [value]

    return list(value)


def _attribute_value(value):
    """Convert a NetCDF attribute value to a plain Python value.

    Convert a NetCDF attribute value to a plain Python value (number,
    text, or tuple for multi-valued attributes), so that it can be
    compared and written to JSON.

    Used by: split_attributes.
    """
    if isinstance(value, np.ndarray):
        values = [_attribute_value(v) for v in value.reshape(-1)]
        return values[0] if len(values) == 1 else tuple(values)

    if isinstance(value, np.generic):
        return value.item()

    return value


def _split_attributes(dataset_dir, files, attribute_names):
    """Read global attributes from every file without loading the data.

    Missing attributes of all files are reported together.

    Args:
        dataset_dir: Directory of the files.
        files: File names relative to dataset_dir.
        attribute_names: Names of the attributes to read.

    Returns:
        Dictionary {file name: {attribute name: value}}.

    Used by: split_data.
    """
    attribute_names = list(dict.fromkeys(attribute_names))
    values, missing = {}, []

    for name in files:
        # netCDF4 reads the global attributes without opening the
        # variables
        with netCDF4.Dataset(Path(dataset_dir) / name) as dataset:
            attrs = {key: dataset.getncattr(key) for key in dataset.ncattrs()}

        values[name] = {
            key: _attribute_value(attrs[key]) for key in attribute_names if key in attrs
        }
        missing.extend(f"{name}: {key}" for key in attribute_names if key not in attrs)

    if missing:
        shown = "\n".join(missing[:10])
        more = f"\n... and {len(missing) - 10} more" if len(missing) > 10 else ""
        raise KeyError(
            f"The split uses the file attributes {attribute_names}, but {len(missing)} are missing:\n"
            f"{shown}{more}\nAdd the attributes to the files, change SPLIT['group_attribute'] or use "
            "SPLIT['mode'] = 'random'."
        )

    return values


def _group_files(files, attributes, group_attributes):
    """Form the groups of the per_group split.

    Files with the same values of the group attributes form one group.
    The group name is the value, or the values joined by "/" for several
    attributes.

    Returns:
        Dictionary {group name: file names in file-name order}, sorted
        by group name.

    Used by: split_data.
    """
    groups = defaultdict(list)

    for name in files:
        label = "/".join(str(attributes[name][key]) for key in group_attributes)
        groups[label].append(name)

    return {label: sorted(members) for label, members in sorted(groups.items())}


def _per_group_split(groups, test_per_group, validation_per_group):
    """Split every group in file-name order.

    Split every group in file-name order: the first `test_per_group`
    files go to the test split, the next `validation_per_group` files to
    the validation split and the remaining files to the training split.
    A group with fewer files gives all of them to test and validation
    (test first); the number of such groups is printed.

    Args:
        groups: Output of group_files.
        test_per_group: Number of test files per group.
        validation_per_group: Number of validation files per group.

    Returns:
        Dictionary {"train", "validation", "test": file names}.

    Used by: split_data.
    """
    for name, value in (
        ("test_per_group", test_per_group),
        ("validation_per_group", validation_per_group),
    ):
        if not isinstance(value, int) or value < 0:
            raise ValueError(
                f"SPLIT['{name}'] must be a non-negative integer, received {value!r}"
            )

    split = {name: [] for name in SPLIT_NAMES}
    groups_without_training = 0

    for files in groups.values():
        split["test"].extend(files[:test_per_group])
        split["validation"].extend(
            files[test_per_group : test_per_group + validation_per_group]
        )
        split["train"].extend(files[test_per_group + validation_per_group :])
        groups_without_training += len(files) <= test_per_group + validation_per_group

    if groups_without_training:
        print(
            f"Note: {groups_without_training} of {len(groups)} groups have no more than "
            f"{test_per_group + validation_per_group} files and give no file to the training split."
        )

    return split


def _random_split(files, fractions, seed):
    """Shuffle the files and divide them.

    Shuffle the files with `seed` and divide them according to fractions
    [train, validation, test] (three non-negative numbers with sum 1). A
    non-zero validation or test fraction gives at least one file.

    Returns:
        Dictionary {"train", "validation", "test": file names}.

    Used by: split_data.
    """
    fractions = [float(f) for f in fractions]

    if len(fractions) != 3 or min(fractions) < 0 or abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError(
            f"SPLIT['fractions'] must be three non-negative numbers with sum 1, received {fractions}"
        )

    order = list(files)
    random.Random(seed).shuffle(order)

    n_validation, n_test = (
        max(int(f * len(order) + 0.5), 1) if f > 0 else 0 for f in fractions[1:]
    )

    if n_validation + n_test >= len(order):
        raise ValueError(
            f"{len(order)} files are too few for the split fractions {fractions}"
        )

    return {
        "test": order[:n_test],
        "validation": order[n_test : n_test + n_validation],
        "train": order[n_test + n_validation :],
    }


def _split_data(dataset_dir, files, settings):
    """Split trajectory files.

    Split trajectory files according to SPLIT (section 2): "per_group"
    (group_files and per_group_split, groups from a file attribute) or
    "random" (random_split). The result depends only on the files and
    the settings.

    Args:
        dataset_dir: Directory of the files.
        files: File names relative to dataset_dir.
        settings: The SPLIT dictionary.

    Returns:
        Dictionary {"train", "validation", "test": sorted file names}.

    Used by: resolve_data_split.
    """
    mode = settings.get("mode", "per_group")

    if mode not in SPLIT_MODES:
        raise ValueError(
            f"SPLIT['mode'] must be one of {SPLIT_MODES}, received {mode!r}"
        )

    if mode == "random":
        split = _random_split(
            files, settings.get("fractions", [0.8, 0.1, 0.1]), settings.get("seed", 0)
        )
    else:
        group_attributes = _as_name_list(settings.get("group_attribute"))

        if not group_attributes:
            raise ValueError(
                "SPLIT['mode'] = 'per_group' needs SPLIT['group_attribute']; use 'random' otherwise"
            )

        attributes = _split_attributes(dataset_dir, files, group_attributes)
        groups = _group_files(files, attributes, group_attributes)
        split = _per_group_split(
            groups,
            settings.get("test_per_group", 1),
            settings.get("validation_per_group", 1),
        )
        print(f"Groups ({', '.join(group_attributes)}): {len(groups)}")

    return {name: sorted(split[name]) for name in SPLIT_NAMES}


def _json_safe(value):
    """Return a settings value that is safe to store in JSON.

    Return a settings value with Path objects replaced by strings (also
    in nested lists and dictionaries), so that it can be stored as JSON.

    Used by: resolve_data_split.
    """
    if isinstance(value, Path):
        return str(value)

    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    return value


def _resolve_data_split(dataset_dir, pattern, settings):
    """Split the training, validation and test files of training mode.

    Determine the training, validation and test files of training mode
    (section 2): the .nc files directly in DATASET_DIR that match the
    file-name filter are split according to SPLIT (split_data). All
    three splits must contain files.

    Args:
        dataset_dir: DATASET_DIR.
        pattern: DATASET_PATTERN.
        settings: The SPLIT dictionary.

    Returns:
        (split, description): split is {"train", "validation", "test":
        file names relative to dataset_dir}; description holds the
        file-name filter and the split settings.

    Used by: section 4.2.
    """
    dataset_dir = Path(dataset_dir)
    settings = dict(settings or {})
    files = _list_trajectory_files(dataset_dir, pattern)

    if not files:
        raise FileNotFoundError(
            f"No .nc files matching {pattern!r} were found in:\n{dataset_dir}"
        )

    split = _split_data(dataset_dir, files, settings)

    empty = [name for name in SPLIT_NAMES if not split[name]]

    if empty:
        raise ValueError(
            f"The split {empty} is empty (mode {settings.get('mode', 'per_group')!r}, {len(files)} files)"
        )

    print(f"Data split: mode {settings.get('mode', 'per_group')!r}, {len(files)} files")
    print(
        f"Files per split: train {len(split['train'])} | validation {len(split['validation'])} | "
        f"test {len(split['test'])}"
    )

    description = {
        "source": "SPLIT",
        "pattern": pattern,
        "settings": _json_safe(settings),
    }

    return split, description


def _test_mode_files(dataset_dir, pattern):
    """Return the files of test mode.

    Return the files of test mode: every .nc file directly in
    DATASET_DIR that matches the file-name filter. No split is made.

    Returns:
        (sorted file names relative to dataset_dir, description of the
        source).

    Used by: section 4.2.
    """
    files = _list_trajectory_files(dataset_dir, pattern)

    if not files:
        raise FileNotFoundError(
            f"No .nc files matching {pattern!r} were found in:\n{dataset_dir}"
        )

    print(f"Test mode: all {len(files)} selected files in {dataset_dir} are tested")

    return files, {
        "source": "test mode: all selected files",
        "pattern": pattern,
        "settings": None,
    }


def _file_parameterizations(netcdf_path):
    """Return the basal-melt parameterization information.

    Return the basal-melt parameterization information of a trajectory
    file without loading its fields: the names of the selected
    parameterization channels and the name of the active
    parameterization (the active channel, or the attribute
    `parameterization` when the file has no parameterization channels).

    Returns:
        (list of channel names, active parameterization or None).

    Used by: configure_parameterizations.
    """
    # netCDF4 reads the attributes and one row of `encodings` without
    # opening the other variables
    with netCDF4.Dataset(netcdf_path) as dataset:
        dataset.set_auto_mask(False)
        attrs = {key: dataset.getncattr(key) for key in dataset.ncattrs()}

        try:
            encoding_names = [
                str(name) for name in json.loads(attrs.get("encoding_names_json", "[]"))
            ]
            selected = [
                int(index)
                for index in json.loads(
                    attrs.get("selected_feature_indices_json", "[]")
                )
            ]
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError(
                f"{Path(netcdf_path).name}: the encoding attributes cannot be read; check the file with "
                f"validate_trajectory_file"
            ) from exc

        # Selected encoding channels that belong to the parameterization
        # block
        columns = [
            index - NUM_FIELDS
            for index in selected
            if index >= NUM_FIELDS
            and _encoding_block_of(encoding_names[index - NUM_FIELDS])
            == "num_parameterizations"
        ]

        if not columns:
            return [], attrs.get("parameterization")

        # All nodes share the parameterization (checked by
        # trajectory_format_problems)
        first_node = np.asarray(dataset.variables["encodings"][0, :])[columns]

    channels = [encoding_names[column] for column in columns]
    active = [
        name for name, value in zip(channels, first_node, strict=True) if value == 1
    ]

    return channels, (active[0] if active else None)


def _configure_parameterizations(args, filepaths):
    """Set the basal-melt parameterization settings.

    Set the basal-melt parameterization settings of `args` from the
    data; they are not configured by hand:
    - args.parameterizations: the parameterizations of the files, in
      channel order (None when the files have no parameterization
      channels);
    - args.num_parameterizations: their number of channels;
    - args.use_parameterization_encoding: True only when the files
      contain more than one parameterization. With a single
      parameterization the channel is 1 on every node and carries no
      information.

    With several parameterizations, every file needs a channel for each
    of them.

    Args:
        args: Settings (objectview); modified in place.
        filepaths: Files that define the parameterizations (training
            split; the test files in test mode).

    Returns:
        List of the parameterization names found in the files.

    Used by: section 4.2.
    """
    channels_per_file = {}
    found = []

    for path in filepaths:
        channels, active = _file_parameterizations(path)
        channels_per_file[Path(path).name] = channels

        if active is not None and active not in found:
            found.append(active)

    files_with_channels = [
        name for name, channels in channels_per_file.items() if channels
    ]

    if not files_with_channels:
        args.parameterizations = None
        args.num_parameterizations = 0
        args.use_parameterization_encoding = False
        return found

    if len(files_with_channels) != len(channels_per_file):
        without = [name for name, channels in channels_per_file.items() if not channels]
        raise ValueError(
            f"Some files have parameterization channels and others not, for example {without[:3]}"
        )

    # Parameterizations in the channel order of the files
    ordered = []

    for channels in channels_per_file.values():
        ordered += [name for name in channels if name in found and name not in ordered]

    incomplete = {
        name: [p for p in ordered if p not in channels]
        for name, channels in channels_per_file.items()
        if any(p not in channels for p in ordered)
    }

    if incomplete:
        example = next(iter(incomplete.items()))
        raise ValueError(
            f"The files contain the parameterizations {ordered}; every file then needs a one-hot channel for "
            f"each of them, but {example[0]} has no channel for {example[1]} ({len(incomplete)} files affected)"
        )

    args.parameterizations = ordered
    args.num_parameterizations = len(ordered)
    args.use_parameterization_encoding = len(ordered) > 1

    return found


def _load_split(file_list, dataset_dir, args, split_name, stride=1):
    """Load the trajectory files of one split.

    Load the trajectory files of one split as a TrajectoryWindowDataset
    with args.past_steps history frames and args.rollout_steps future
    steps. The parameterization selection, melt input and velocity
    target of `args` are applied to every trajectory.

    Args:
        file_list: File names of the split.
        dataset_dir: Directory with the files.
        args: Settings (objectview).
        split_name: Label of the progress bar.
        stride: Start-time stride (training: args.start_time_stride).

    Returns:
        TrajectoryWindowDataset.

    Used by: section 4.3.
    """
    selected = _selected_parameterizations(args)
    melt_input = getattr(args, "melt_input", "forcing")
    velocity_target = _velocity_target_mode(args)

    sequences = []

    for filename in tqdm(file_list, desc=f"Loading {split_name}", unit="file"):
        sequence = _load_trajectory_sequence(Path(dataset_dir) / filename, args)

        if selected is not None:
            sequence = _select_sequence_parameterizations(sequence, selected)

        sequence = _set_sequence_melt_input(sequence, melt_input)
        sequence["velocity_target"] = velocity_target

        sequences.append(sequence)

    return TrajectoryWindowDataset(
        sequences,
        past_steps=args.past_steps,
        future_steps=args.rollout_steps,
        stride=stride,
    )


def _load_trajectory_for_model(trajectory_path, past_steps, model_args=None):
    """Load the test samples of one trajectory.

    Load the test samples of one trajectory as a saved model expects
    them: every start time, the model's history length, one future step,
    and the model's parameterization selection, melt input and velocity
    target.

    Args:
        trajectory_path: Path of the trajectory file.
        past_steps: History length of the model.
        model_args: Settings of the model, or None for defaults.

    Returns:
        (list of samples, file metadata).

    Used by: prepare_model_for_inference, load_reference_trajectory,
    evaluate_single_step_trajectory, evaluate_rollout_trajectory.
    """
    sequence = _load_trajectory_sequence(trajectory_path)
    metadata = sequence["metadata"]

    selected = (
        _selected_parameterizations(model_args) if model_args is not None else None
    )

    if selected is not None:
        sequence = _select_sequence_parameterizations(sequence, selected)

    # Melt input of the model (older checkpoints without the setting:
    # the stored forcing)
    melt_input = (
        getattr(model_args, "melt_input", "forcing")
        if model_args is not None
        else "forcing"
    )
    sequence = _set_sequence_melt_input(sequence, melt_input)
    sequence["velocity_target"] = _velocity_target_mode(model_args)

    dataset = TrajectoryWindowDataset([sequence], past_steps=past_steps, future_steps=1)

    return [dataset[i] for i in range(len(dataset))], metadata
