"""### 3.1.b General utilities.

**Utilities.** `objectview` gives attribute access to the settings
dictionary, `read_json_attribute` decodes JSON-valued NetCDF attributes,
`set_seed` and `resolve_device` prepare the run, and `prepare_args`
converts and checks `CONFIG`.
"""

import random
import numpy as np
import torch
from icemesh.nb_basal_melt import _melt_input_mode
from icemesh.nb_targets import _velocity_target_mode


class objectview:
    """Expose the entries of a dictionary as object attributes.

    The settings are handled as an objectview, so that they can be read
    as `args.lr` and written back with `vars(args)`. The dictionary is
    shared, not copied.

    Used by: prepare_args, load_model_metadata.
    """

    def __init__(self, dictionary):
        self.__dict__ = dictionary


def _set_seed(seed):
    """Set random number generator seeds.

    Seed the random number generators of Python, NumPy and PyTorch (CPU
    and all CUDA devices), so that model initialization and shuffling
    are reproducible.

    Used by: section 4.1.
    """
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(requested):
    """Resolve the torch device to use.

    Return the requested torch device, or the CPU when a CUDA device is
    requested but not available.

    Used by: section 4.3, prepare_model_for_inference.
    """
    requested = str(requested)

    if requested.startswith("cuda") and not torch.cuda.is_available():
        requested = "cpu"

    return torch.device(requested)


def _prepare_args(config):
    """Convert the settings dictionary to an objectview and check it.

    The dictionary is copied, so `config` itself is not modified.
    Settings that describe the data (dt, parameterizations) are added in
    sections 4.2 and 4.3.

    Args:
        config: Settings dictionary (CONFIG in section 2).

    Returns:
        objectview with all settings; melt_input in its canonical form.

    Used by: section 4.1.
    """
    args = objectview(dict(config))

    if args.model_type not in ("MGN", "CNN"):
        raise ValueError(
            f"model_type must be 'MGN' or 'CNN', received {args.model_type!r}"
        )

    if args.past_steps < 0:
        raise ValueError("past_steps must be non-negative")

    # Samples always contain at least one future step (validation
    # rollout)
    if args.rollout_steps < 1:
        raise ValueError("rollout_steps must be at least 1")

    if args.lambda_phys < 0 or args.lambda_rollout < 0:
        raise ValueError("Loss weights must be non-negative")

    _velocity_target_mode(args)  # raises for an unknown velocity_target

    # Canonical melt input ("forcing" or "field"); raises for an unknown
    # value
    args.melt_input = _melt_input_mode(getattr(args, "melt_input", None))

    return args
