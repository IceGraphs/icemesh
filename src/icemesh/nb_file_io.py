"""NetCDF file I/O utilities."""

import json
import re
from pathlib import Path
import numpy as np
import torch
import xarray as xr


def _sanitize_netcdf_name(name):
    """Convert a dictionary key to a valid NetCDF variable name.

    Unsupported characters become "_", and names starting with a digit get the prefix
    "var_".

    Used by: _flatten_dictionary.
    """
    name = re.sub(r"[^A-Za-z0-9_]", "_", str(name))

    if not name:
        name = "unnamed"

    if name[0].isdigit():
        name = f"var_{name}"

    return name


def _flatten_dictionary(dictionary, parent_key=""):
    """Flatten a nested dictionary, joining the keys with "__".

    For example, results["mesh"]["mesh_pos"] becomes "mesh__mesh_pos".

    Used by: save_results_to_netcdf.
    """
    flattened = {}

    for key, value in dictionary.items():
        clean_key = _sanitize_netcdf_name(key)
        complete_key = f"{parent_key}__{clean_key}" if parent_key else clean_key

        if isinstance(value, dict):
            flattened.update(_flatten_dictionary(value, parent_key=complete_key))
        else:
            flattened[complete_key] = value

    return flattened


# Windows (NTFS) allows at most 255 characters per file name
MAX_FILENAME_LENGTH = 255

# Checkpoint-name tokens left out of result file names: dr, wd, ot and sh have
# the same value in every trained model, dev records the training hardware and
# sch the scheduler type, so they do not distinguish the compared runs
UNIMPORTANT_NAME_KEYS = ("sch", "dr", "wd", "ot", "sh", "dev")
UNIMPORTANT_NAME_PATTERN = re.compile(
    r"_(?:" + "|".join(UNIMPORTANT_NAME_KEYS) + r")[^_]*"
)


def shorten_model_identifier(model_identifier):
    """Remove the unimportant <key><value> tokens from a checkpoint name.

    The removed keys are listed in UNIMPORTANT_NAME_KEYS.

    Used by: make_result_filename.
    """
    return UNIMPORTANT_NAME_PATTERN.sub("", model_identifier)


def make_result_filename(model_identifier, trajectory_identifier, suffix):
    """Build the result file name <model>__<trajectory>_<suffix>.nc.

    The unimportant tokens are removed from the model identifier, and an error
    is raised when the name exceeds the length limit.

    Used by: evaluate_models.
    """
    filename = f"{shorten_model_identifier(model_identifier)}__{trajectory_identifier}_{suffix}.nc"

    if len(filename) > MAX_FILENAME_LENGTH:
        raise ValueError(
            f"Result filename has {len(filename)} characters, more than the "
            f"{MAX_FILENAME_LENGTH} allowed by Windows:\n{filename}"
        )

    return filename


def save_results_to_netcdf(results, output_path, result_type, compression_level=4):
    """Save a nested result dictionary as one compressed NetCDF file.

    The file layout is described in `nb_testing` (*Result files*).

    Args:
        results: Nested result dictionary of an evaluation function.
        output_path: Destination .nc path.
        result_type: "single_step" or "rollout" (global attribute).
        compression_level: zlib compression level from 0 to 9.

    Used by: evaluate_models.
    """
    output_path = Path(output_path)

    if output_path.suffix.lower() != ".nc":
        raise ValueError(f"NetCDF output path must end in '.nc': {output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    data_variables = {}
    global_attributes = {
        "file_format": "IceGraph model-testing results",
        "result_type": str(result_type),
        "nested_key_separator": "__",
    }

    for variable_name, value in _flatten_dictionary(results).items():
        if torch.is_tensor(value) or isinstance(value, np.ndarray):
            # Tensors and arrays become variables with one dimension name per axis
            array = (
                value.detach().cpu().numpy()
                if torch.is_tensor(value)
                else np.asarray(value)
            )
            dimensions = tuple(
                f"{variable_name}_dim_{axis}" for axis in range(array.ndim)
            )
            data_variables[variable_name] = (dimensions, array)

        elif isinstance(value, str):
            global_attributes[f"attribute__{variable_name}"] = value

        elif isinstance(value, (int, float, bool, np.integer, np.floating, np.bool_)):
            scalar_value = value.item() if hasattr(value, "item") else value

            # Booleans as integers for broader NetCDF compatibility
            if isinstance(scalar_value, bool):
                scalar_value = int(scalar_value)

            global_attributes[f"attribute__{variable_name}"] = scalar_value

        else:
            # Lists, tuples and other JSON-compatible values
            try:
                global_attributes[f"json__{variable_name}"] = json.dumps(value)
            except TypeError as exc:
                raise TypeError(
                    f"Cannot save results field '{variable_name}' with type {type(value).__name__}"
                ) from exc

    netcdf_dataset = xr.Dataset(data_vars=data_variables, attrs=global_attributes)

    # Compress all array variables; scalar variables stay uncompressed
    encoding = {
        name: {"zlib": True, "complevel": compression_level, "shuffle": True}
        for name, variable in netcdf_dataset.data_vars.items()
        if variable.ndim > 0
    }

    netcdf_dataset.to_netcdf(output_path, engine="netcdf4", encoding=encoding)
    netcdf_dataset.close()
