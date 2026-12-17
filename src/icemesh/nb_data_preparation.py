"""## 4. Data preparation."""

from pathlib import Path
from icemesh.nb_checkpoints import _checkpoint_name
from icemesh.nb_configuration import CONFIG
from icemesh.nb_configuration import DATASET_DIR
from icemesh.nb_configuration import DATASET_PATTERN
from icemesh.nb_configuration import MODEL_DIR
from icemesh.nb_configuration import RUN_MODE
from icemesh.nb_configuration import SEED
from icemesh.nb_configuration import SPLIT
from icemesh.nb_configuration import TESTING_RESULTS_DIR
from icemesh.nb_configuration import TRAINING_RESULTS_DIR
from icemesh.nb_model_architecture import _choose_model
from icemesh.nb_node_encoding import _check_encoding_channels
from icemesh.nb_node_encoding import _num_encoding_channels
from icemesh.nb_training import _compute_training_stats
from icemesh.nb_trajectory_files import _configure_parameterizations
from icemesh.nb_trajectory_files import _dataset_time_step
from icemesh.nb_trajectory_files import _load_split
from icemesh.nb_trajectory_files import _resolve_data_split
from icemesh.nb_trajectory_files import _test_mode_files
from icemesh.nb_utilities import _prepare_args
from icemesh.nb_utilities import _resolve_device
from icemesh.nb_utilities import _set_seed


def _check_settings():
    """### 4.1 Settings check and seed.

    `CONFIG` is converted to the settings object `args` and checked
    (`prepare_args`); the random number generators are seeded, the
    dataset directory is checked and the output directories are created.
    """
    if RUN_MODE not in {"train", "test"}:
        raise ValueError(f"RUN_MODE must be 'train' or 'test', received '{RUN_MODE}'")

    args = _prepare_args(CONFIG)
    _set_seed(SEED)

    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset directory does not exist:\n{DATASET_DIR}")

    for directory in (
        MODEL_DIR,
        Path(args.checkpoint_dir),
        TRAINING_RESULTS_DIR,
        TESTING_RESULTS_DIR,
    ):
        Path(directory).mkdir(parents=True, exist_ok=True)

    print(f"Run mode: {RUN_MODE}")
    print(f"Model type: {args.model_type}")

    return args


def _prepare_split_data(args):
    """### 4.2 Data split.

    The training, validation and test files are determined as described
    in section 2: in training mode according to `SPLIT`
    (`resolve_data_split`); in test mode every selected file in
    `DATASET_DIR` is a test file (`test_mode_files`). The number of
    files per split is printed. The split is stored in `args.data_split`
    (file-name filter, split settings and the file lists), so that it is
    saved in the metadata file of the checkpoint (section 3.10).

    The basal-melt parameterizations are read from the training files
    (test mode: the test files) with `configure_parameterizations`
    (section 3.2); the one-hot parameterization channel is given to the
    model only when the files mix several parameterizations.
    `test_filepaths` holds the test trajectories that section 6
    evaluates.
    """
    if RUN_MODE == "train":
        split, data_split = _resolve_data_split(DATASET_DIR, DATASET_PATTERN, SPLIT)
        train_files, val_files, test_files = (
            split["train"],
            split["validation"],
            split["test"],
        )
    else:
        # Test mode: DATASET_DIR holds only test data; every selected
        # file is tested
        test_files, data_split = _test_mode_files(DATASET_DIR, DATASET_PATTERN)
        train_files, val_files = [], []

    # The split is saved in the metadata file of the checkpoint
    # (args_json)
    args.data_split = dict(
        data_split, train=train_files, validation=val_files, test=test_files
    )

    # File names are relative to DATASET_DIR
    test_filepaths = [DATASET_DIR / filename for filename in test_files]

    # Basal-melt parameterizations from the data (training files; test
    # mode: test files)
    parameterization_files = train_files if RUN_MODE == "train" else test_files
    found_parameterizations = _configure_parameterizations(
        args, [DATASET_DIR / name for name in parameterization_files]
    )

    print(
        f"Parameterizations in the data: {found_parameterizations or 'not specified'} "
        f"(one-hot channel given to the model: {args.use_parameterization_encoding})"
    )

    return (train_files, val_files, test_files, test_filepaths)


def _load_data(args, train_files, val_files, test_files):
    """### 4.3 Data loading and checks.

    Every split is loaded as a `TrajectoryWindowDataset` (section 3.7)
    with `past_steps` history frames and `rollout_steps` future steps.
    Only the training split uses `start_time_stride`. Every file is
    checked against the trajectory_sequence format while it is loaded
    (section 3.7). The time step `args.dt` is taken from the files
    (`snapshot_interval_years`), and the checkpoint name is printed once
    it is known. In test mode only the test files are loaded; they are
    used for the checks below and the model summary, while section 6
    reloads every test trajectory with the settings of each checkpoint.

    The encoding channels at the end of `data.x` must be binary; one
    sample per trajectory is checked, because the encodings are static.
    The structure of one sample, the number of samples per split and the
    compute device are printed.
    """
    if RUN_MODE == "train":
        train_dataset = _load_split(
            train_files,
            DATASET_DIR,
            args,
            "training data",
            stride=getattr(args, "start_time_stride", 1),
        )
        val_dataset = _load_split(val_files, DATASET_DIR, args, "validation data")
    else:
        # Training and validation data are not needed in test mode
        train_dataset = None
        val_dataset = None

    test_dataset = _load_split(test_files, DATASET_DIR, args, "testing data")

    # Time step of the model: snapshot_interval_years of the data
    # (identical for all trajectories)
    args.dt = _dataset_time_step([train_dataset, val_dataset, test_dataset])

    # The encoding channels must be binary (they are static, so one
    # sample per trajectory suffices)
    for split_name, split_dataset in (
        ("train_dataset", train_dataset),
        ("val_dataset", val_dataset),
        ("test_dataset", test_dataset),
    ):
        if split_dataset is not None:
            _check_encoding_channels(
                split_dataset.first_sample_of_each_trajectory(),
                _num_encoding_channels(args),
                name=split_name,
            )

    # Structure of one representative sample
    first_sample = train_dataset[0] if RUN_MODE == "train" else test_dataset[0]

    print(f"\n{'Training' if RUN_MODE == 'train' else 'Test'} sample structure")

    for attribute in (
        "x",
        "y",
        "future_states",
        "future_forcings",
        "edge_index",
        "edge_attr",
        "mesh_pos",
        "face",
    ):
        print(f"{attribute} shape: {tuple(getattr(first_sample, attribute).shape)}")

    print("\nSamples per split")

    for split_name, split_dataset in (
        ("Training", train_dataset),
        ("Validation", val_dataset),
        ("Test", test_dataset),
    ):
        if split_dataset is not None:
            print(
                f"{split_name}: {len(split_dataset)} samples from {len(split_dataset.sequences)} trajectories"
            )

    device = _resolve_device(args.device)
    print(f"\nTime step (snapshot_interval_years): {args.dt:g} years")
    print(f"Device: {device}")
    print(f"Checkpoint name: {_checkpoint_name(args)}")

    return (train_dataset, val_dataset, test_dataset, device)


def _normalize_data(args, train_dataset):
    """### 4.4 Normalization statistics.

    In training mode the normalization statistics are computed from the
    training split (`compute_training_stats`, section 3.11). In test
    mode no statistics are computed, because every checkpoint brings its
    own statistics in its metadata file.
    """
    if RUN_MODE == "train":
        stats_list = _compute_training_stats(train_dataset, args)

        print("Training normalization counts")
        print(stats_list[6])
    else:
        stats_list = None

    return stats_list


def _compute_model_summary(args, device, train_dataset, test_dataset):
    """### 4.5 Model summary.

    The configured architecture is built once to report its number of
    parameters. This model is not used further. Building it consumes
    random numbers, so the initialization of the model trained in
    section 5 depends on this cell being run first; with the same seed
    it matches the initialization of the original notebook.
    """
    summary_sample = train_dataset[0] if RUN_MODE == "train" else test_dataset[0]

    summary_model = _choose_model(
        summary_sample.x.shape[-1],
        summary_sample.edge_attr.shape[1],
        summary_sample.y.shape[1],
        args,
        device,
    )

    total_parameters = sum(
        parameter.numel() for parameter in summary_model.parameters()
    )
    trainable_parameters = sum(
        parameter.numel()
        for parameter in summary_model.parameters()
        if parameter.requires_grad
    )

    print(f"Total parameters:     {total_parameters:,}")
    print(f"Trainable parameters: {trainable_parameters:,}")


def prepare_data():
    """Load and prepare data for training or testing.

    This includes checking configuration settings, splitting the data,
    loading the data, normalizing the data (if necessary), and building
    the architecture once.
    """
    args = _check_settings()
    train_files, val_files, test_files, test_filepaths = _prepare_split_data(args=args)
    train_dataset, val_dataset, test_dataset, device = _load_data(
        args, train_files, val_files, test_files
    )
    stats_list = _normalize_data(args, train_dataset)
    _compute_model_summary(args, device, train_dataset, test_dataset)

    return (
        args,
        device,
        train_dataset,
        val_dataset,
        test_dataset,
        test_filepaths,
        stats_list,
    )
