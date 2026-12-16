"""Checkpoint names.

**Name.** The checkpoint file name is `args.model_name` (characters other than letters, digits, `-`, `_` and `.` are replaced by `_`). When `model_name` is empty, `make_model_name` builds a short automatic name from the architecture and the settings that distinguish experiments, for example `mMGN_nl5_hd64_enc3_dec3_proc3_pt0_rs5_sn0.1_lp0_lamrol0_untT_upaF_parq_melfield`. Runs that differ only in other settings (for example `lr`, `batch_size` or `epochs`) receive the same automatic name, and the later run overwrites the earlier one; such runs need their own `model_name`.
"""

import re
from icemesh.nb_node_encoding import encode_parameterizations


def make_model_name(args):
    """Build the automatic checkpoint name.

    The name consists of <code><value> tokens of the architecture settings and
    the settings that distinguish experiments, joined by "_" (booleans as T/F,
    parameterizations as one-letter codes).
    Settings that `args` does not contain are skipped.

    Used by: checkpoint_name.
    """

    def fmt(value):
        """Format one setting value as a short text token of the model name."""
        if isinstance(value, bool):
            return "T" if value else "F"

        if isinstance(value, (list, tuple)):
            return encode_parameterizations(value)

        if isinstance(value, float):
            return f"{value:g}"

        return str(value)

    experiment = [
        ("past_steps", "pt"),
        ("rollout_steps", "rs"),
        ("sigma_noise", "sn"),
        ("lambda_phys", "lp"),
        ("lambda_rollout", "lamrol"),
        ("use_node_type", "unt"),
        ("use_parameterization_encoding", "upa"),
        ("parameterizations", "par"),
        ("melt_input", "mel"),
    ]

    architectures = {
        "MGN": [
            ("model_type", "m"),
            ("num_layers", "nl"),
            ("hidden_dim", "hd"),
            ("encoder_depth", "enc"),
            ("decoder_depth", "dec"),
            ("processor_depth", "proc"),
        ],
        "CNN": [
            ("model_type", "m"),
            ("num_layers", "nl"),
            ("hidden_dim", "hd"),
            ("kernel", "ker"),
        ],
    }

    if args.model_type not in architectures:
        raise ValueError("Unknown model_type (expected: MGN, CNN)")

    parts = [
        f"{short}{fmt(getattr(args, key))}"
        for key, short in architectures[args.model_type] + experiment
        if hasattr(args, key)
    ]

    return "_".join(parts)


def checkpoint_name(args):
    """Return the file name (without extension) of a model.

    The name is args.model_name when it is set, otherwise the automatic name
    of make_model_name. Characters
    other than letters, digits, '-', '_' and '.' are replaced by '_'.

    Used by: train, load_data, run_training.
    """
    name = str(getattr(args, "model_name", "") or "").strip()

    if not name:
        return make_model_name(args)

    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)
