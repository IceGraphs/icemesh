"""### 3.2 Node encodings and basal-melt parameterizations.

The node feature vector ends with categorical one-hot blocks, in this
order:

1. **Node type** (`num_node_types` channels): interior, free-slip
   boundary, ice divide, open front.
2. **Basal-melt parameterization** (`num_parameterizations` channels):
   one channel per parameterization in the data, in the order stored in
   the file.

A block is *present* when it has channels in the data and *used* when
the model receives it (`use_node_type`,
`use_parameterization_encoding`). Used blocks are passed to the model
without normalization; unused blocks are removed from the model input.
Normalization statistics therefore only cover the continuous channels,
so checkpoints trained with different encoding blocks share the same
statistics layout.

**Parameterizations from the data.** The parameterization settings are
not part of `CONFIG`. `configure_parameterizations` (section 3.7) reads
them from the files in section 4.2: `args.parameterizations` lists the
parameterizations found, `num_parameterizations` is their number of
channels, and `use_parameterization_encoding` is set only when the files
mix several parameterizations, because a channel that is 1 on every node
carries no information. `encoding_block_of` assigns a channel name to
its block (`ENCODING_BLOCK_NAMES`: a known name or the block prefix, for
example `parameterization_<name>` for a custom parameterization).

Only the channels of the found parameterizations are kept
(`select_sequence_parameterizations`), and testing applies the selection
stored with each checkpoint. The selection is part of the automatic
checkpoint name (`par<codes>`, for example `parq` for quadratic; names
without a one-letter code are written in full). When a checkpoint is
tested, `match_encodings_to_data` aligns its encoding settings with the
channels found in the test file.
"""

import torch

# Encoding channel names written by the preprocessing, per block in
# node_encoding_blocks order: (use flag, name prefix, known channel
# names)
ENCODING_BLOCK_NAMES = {
    "num_node_types": (
        "use_node_type",
        "node_type",
        {
            "interior",
            "free_slip",
            "ice_divide",
            "upstream_no_slip",
            "left_no_slip",
            "no_slip",
            "open_front",
            "mesh_boundary",
            "remeshed_boundary",
        },
    ),
    "num_parameterizations": (
        "use_parameterization_encoding",
        "parameterization",
        {
            "quadratic",
            "quadratic_local",
            "mismip",
            "linear",
            "uniform",
            "ismip6",
            "pico",
            "picop",
            "plume",
            "cornford",
        },
    ),
}

# One-letter codes of the parameterizations in checkpoint names
PARAMETERIZATION_CODES = {
    "quadratic": "q",
    "mismip": "m",
    "linear": "l",
    "uniform": "u",
    "pico": "p",
}


def _node_encoding_blocks(args):
    """List the categorical one-hot blocks.

    List the categorical one-hot blocks at the end of data.x, in data
    order: node types, then basal-melt parameterizations.

    Returns:
        List of (name, number of channels in the data, used by the
        model). A block with zero channels is absent from the data.

    Used by: num_encoding_channels, node_input_dim, MeshGraphNet, CNN.
    """
    return [
        (
            "node_type",
            int(getattr(args, "num_node_types", 0) or 0),
            bool(getattr(args, "use_node_type", False)),
        ),
        (
            "parameterization",
            int(getattr(args, "num_parameterizations", 0) or 0),
            bool(getattr(args, "use_parameterization_encoding", False)),
        ),
    ]


def _num_encoding_channels(args):
    """Return the total number of categorical encoding channels.

    Return the total number of categorical encoding channels at the end
    of data.x (used and unused blocks).

    Used by: section 4.3, prepare_model_for_inference.
    """
    return sum(num_channels for _, num_channels, _ in _node_encoding_blocks(args))


def _node_input_dim(num_node_features, args):
    """Return the number of node features per time step.

    Return the number of node features per time step that the model
    receives: all channels of data.x minus the channels of unused
    encoding blocks.

    Used by: MeshGraphNet, CNN.
    """
    unused_channels = sum(
        num_channels
        for _, num_channels, used in _node_encoding_blocks(args)
        if not used
    )

    return num_node_features - unused_channels


def _check_encoding_channels(dataset, num_channels, name="dataset"):
    """Verify that the last channels contain only zeros and ones.

    Verify that the last `num_channels` channels of data.x contain only
    zeros and ones. This detects encoding sizes (num_node_types,
    num_parameterizations) that do not match the selected features.

    Args:
        dataset: Iterable of PyG Data objects.
        num_channels: Number of encoding channels at the end of data.x.
        name: Label used in the error message.

    Used by: section 4.3, prepare_model_for_inference.
    """
    C = int(num_channels or 0)

    if C == 0 or not dataset:
        return

    for i, data in enumerate(dataset):
        encodings = data.x[..., -C:]

        if not torch.all((encodings == 0) | (encodings == 1)):
            raise ValueError(
                f"{name}[{i}]: the last {C} channels of data.x are not binary encodings; "
                f"check num_node_types and num_parameterizations against the selected features"
            )


def _encoding_block_of(name):
    """Return the encoding block of an encoding channel name.

    Return the encoding block of an encoding channel name
    ("num_node_types" or "num_parameterizations"): a known channel name
    of the block or a name that starts with the block prefix
    (ENCODING_BLOCK_NAMES). Returns None for an unknown name.

    Used by: trajectory_format_problems, file_parameterizations,
    select_sequence_parameterizations.
    """
    for num_key, (_, prefix, known) in ENCODING_BLOCK_NAMES.items():
        if name in known or name.startswith(prefix):
            return num_key

    return None


def _encoding_layout_from_names(feature_names):
    """Count the channels per encoding block from the feature names.

    Count the channels per encoding block from the feature names stored
    in a file (selected_feature_names). A channel belongs to a block
    when its name is a known channel name of that block or starts with
    the block prefix.

    Returns:
        {"num_node_types": n, "num_parameterizations": m}, or None when
        the file does not store feature names.

    Used by: encoding_layout_for_model.
    """
    if not feature_names:
        return None

    names = [str(name) for name in feature_names]

    return {
        num_key: sum(name in known or name.startswith(prefix) for name in names)
        for num_key, (_, prefix, known) in ENCODING_BLOCK_NAMES.items()
    }


def _match_encodings_to_data(model_args, data_layout):
    """Align encoding settings.

    Align the encoding settings of a checkpoint with the encoding blocks
    found in the test data (modifies and returns `model_args`).

    - A block that the checkpoint settings do not mention was never seen
      by the model: it is registered with the size found in the data and
      marked unused, so the model drops it.
    - A block the model uses must have the same size in the data.
    - Unused blocks always take the size found in the data.

    Used by: prepare_model_for_inference.
    """
    if data_layout is None:
        return model_args

    for num_key, (use_key, _, _) in ENCODING_BLOCK_NAMES.items():
        data_channels = int(data_layout[num_key])

        if not hasattr(model_args, num_key):
            setattr(model_args, num_key, data_channels)

            # A block absent from the settings was never seen by the
            # model, unless the settings say that it is used
            if not hasattr(model_args, use_key):
                setattr(model_args, use_key, False)
            continue

        model_channels = int(getattr(model_args, num_key) or 0)
        used = bool(getattr(model_args, use_key, False))

        if used and model_channels != data_channels:
            raise ValueError(
                f"The model uses {model_channels} {num_key} channels, but the data has {data_channels}"
            )

        setattr(model_args, num_key, data_channels)

    return model_args


def _encode_parameterizations(names):
    """Convert a list of parameterization names.

    Convert a list of parameterization names to the code string used in
    checkpoint names, for example ["quadratic", "mismip"] -> "qm". Names
    without a one-letter code in PARAMETERIZATION_CODES are written in
    full.

    Used by: make_model_name.
    """
    return "".join(PARAMETERIZATION_CODES.get(name, name) for name in names)


def _selected_parameterizations(model_args):
    """Return the parameterizations selected for a model.

    Return the parameterizations selected for a model as a list of
    names, or None when no selection is set (older checkpoints: all
    channels of the data are used). Accepts a list of names (settings)
    or a code string (parsed from an older checkpoint name).

    Used by: load_split, load_trajectory_for_model,
    encoding_layout_for_model.
    """
    value = getattr(model_args, "parameterizations", None)

    if value is None or value == "":
        return None

    if isinstance(value, str):
        names_by_code = {code: name for name, code in PARAMETERIZATION_CODES.items()}
        unknown = [code for code in value if code not in names_by_code]

        if unknown:
            raise ValueError(f"Unknown parameterization codes {unknown} in {value!r}")

        return [names_by_code[code] for code in value]

    return [str(name) for name in value]


def _encoding_layout_for_model(model_args, metadata):
    """Return the encoding layout of a test file.

    Return the encoding layout of a test file as the model sees it: the
    channel counts of encoding_layout_from_names, with the number of
    parameterization channels reduced to the model's selection.

    Used by: prepare_model_for_inference.
    """
    layout = _encoding_layout_from_names(metadata.get("selected_feature_names"))
    selected = _selected_parameterizations(model_args)

    if layout is not None and selected is not None:
        layout["num_parameterizations"] = len(selected)

    return layout
