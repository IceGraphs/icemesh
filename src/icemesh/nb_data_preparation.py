"""Data preparation."""

from pathlib import Path
from icemesh.nb_checkpoints import checkpoint_name
from icemesh.nb_configuration import CONFIG
from icemesh.nb_configuration import DATASET_DIR
from icemesh.nb_configuration import DATASET_PATTERN
from icemesh.nb_configuration import MODEL_DIR
from icemesh.nb_configuration import RUN_MODE
from icemesh.nb_configuration import SEED
from icemesh.nb_configuration import SPLIT
from icemesh.nb_configuration import TESTING_RESULTS_DIR
from icemesh.nb_configuration import TRAINING_RESULTS_DIR
from icemesh.nb_model_architecture import choose_model
from icemesh.nb_node_encoding import check_encoding_channels
from icemesh.nb_node_encoding import num_encoding_channels
from icemesh.nb_training import compute_training_stats
from icemesh.nb_trajectory_files import configure_parameterizations
from icemesh.nb_trajectory_files import dataset_time_step
from icemesh.nb_trajectory_files import load_split
from icemesh.nb_trajectory_files import resolve_data_split
from icemesh.nb_trajectory_files import test_mode_files
from icemesh.nb_utilities import prepare_args
from icemesh.nb_utilities import resolve_device
from icemesh.nb_utilities import set_seed


def check_settings():
    """Check the settings, seed the random generators and create the output folders.

    `CONFIG` is converted to the settings object `args` and checked with `prepare_args`, and the random number generators are seeded with `SEED`. An error is raised when `DATASET_DIR` does not exist.

    Used by: prepare_data.
    """
    if RUN_MODE not in {"train", "test"}:
        raise ValueError(f"RUN_MODE must be 'train' or 'test', received '{RUN_MODE}'")

    args = prepare_args(CONFIG)
    set_seed(SEED)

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


def prepare_split_data(args):
    """Determine the files of every split and the basal-melt parameterizations.

    The training, validation and test files are determined as described in `nb_configuration`: in training mode according to `SPLIT` (`resolve_data_split`); in test mode every selected file in `DATASET_DIR` is a test file (`test_mode_files`). The number of files per split is printed. The split is stored in `args.data_split` (file-name filter, split settings and the file lists), so that it is saved in the metadata file of the checkpoint (`nb_metadata`).

    The basal-melt parameterizations are read from the training files (test mode: the test files) with `configure_parameterizations` (`nb_node_encoding`); the one-hot parameterization channel is given to the model only when the files mix several parameterizations. `test_filepaths` holds the test trajectories that the Testing section of the notebook evaluates.

    Used by: prepare_data.
    """
    if RUN_MODE == "train":            
        split, data_split = resolve_data_split(DATASET_DIR, DATASET_PATTERN, SPLIT)
        train_files, val_files, test_files = (
            split["train"],
            split["validation"],
            split["test"],
        )
    else:
        # Test mode: DATASET_DIR holds only test data; every selected file is tested
        test_files, data_split = test_mode_files(DATASET_DIR, DATASET_PATTERN)
        train_files, val_files = [], []

    # The split is saved in the metadata file of the checkpoint (args_json)
    args.data_split = dict(
        data_split, train=train_files, validation=val_files, test=test_files
    )

    # File names are relative to DATASET_DIR
    test_filepaths = [DATASET_DIR / filename for filename in test_files]

    # Basal-melt parameterizations from the data (training files; test mode: test files)
    parameterization_files = train_files if RUN_MODE == "train" else test_files
    found_parameterizations = configure_parameterizations(
        args, [DATASET_DIR / name for name in parameterization_files]
    )

    print(
        f"Parameterizations in the data: {found_parameterizations or 'not specified'} "
        f"(one-hot channel given to the model: {args.use_parameterization_encoding})"
    )

    return (train_files, val_files, test_files, test_filepaths)


def load_data(args, train_files, val_files, test_files):
    """Load and check the trajectory files of every split.

    Every split is loaded as a `TrajectoryWindowDataset` (`nb_trajectory_files`) with `past_steps` history frames and `rollout_steps` future steps. Only the training split uses `start_time_stride`. Every file is checked against the trajectory_sequence format while it is loaded (`nb_trajectory_files`). The time step `args.dt` is taken from the files (`snapshot_interval_years`), and the checkpoint name is printed once it is known. In test mode only the test files are loaded; they are used for the checks below and the model summary, while `evaluate_models` reloads every test trajectory with the settings of each checkpoint.

    The encoding channels at the end of `data.x` must be binary; one sample per trajectory is checked, because the encodings are static. The structure of one sample, the number of samples per split and the compute device are printed.

    Used by: prepare_data.
    """
    if RUN_MODE == "train":
        train_dataset = load_split(
            train_files,
            DATASET_DIR,
            args,
            "training data",
            stride=getattr(args, "start_time_stride", 1),
        )
        val_dataset = load_split(val_files, DATASET_DIR, args, "validation data")
    else:
        # Training and validation data are not needed in test mode
        train_dataset = None
        val_dataset = None

    test_dataset = load_split(test_files, DATASET_DIR, args, "testing data")

    # Time step of the model: snapshot_interval_years of the data (identical for all trajectories)
    args.dt = dataset_time_step([train_dataset, val_dataset, test_dataset])

    # The encoding channels must be binary (they are static, so one sample per trajectory suffices)
    for split_name, split_dataset in (
        ("train_dataset", train_dataset),
        ("val_dataset", val_dataset),
        ("test_dataset", test_dataset),
    ):
        if split_dataset is not None:
            check_encoding_channels(
                split_dataset.first_sample_of_each_trajectory(),
                num_encoding_channels(args),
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

    device = resolve_device(args.device)
    print(f"\nTime step (snapshot_interval_years): {args.dt:g} years")
    print(f"Device: {device}")
    print(f"Checkpoint name: {checkpoint_name(args)}")

    return (train_dataset, val_dataset, test_dataset, device)


def normalize_data(args, train_dataset):
    """Compute the normalization statistics of the training split (training mode only).

    The statistics are computed with `compute_training_stats` (`nb_training`). In test mode no statistics are computed, because every checkpoint brings its own statistics in its metadata file.

    Used by: prepare_data.
    """
    if RUN_MODE == "train":
        stats_list = compute_training_stats(train_dataset, args)

        print("Training normalization counts")
        print(stats_list[6])
    else:
        stats_list = None

    return stats_list


def compute_model_summary(args, device, train_dataset, test_dataset):
    """Build the configured architecture once and print its number of parameters.

    The model is not used further. Building it consumes random numbers, so the initialization of the model trained by `run_training` depends on this function being called first.

    Used by: prepare_data.
    """
    summary_sample = train_dataset[0] if RUN_MODE == "train" else test_dataset[0]

    summary_model = choose_model(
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

    This includes checking configuration settings, splitting the data, loading the data, normalizing the data (if necessary), and building the architecture once.

    Used by: training and testing notebook (data preparation cell).
    """
    args = check_settings()
    train_files, val_files, test_files, test_filepaths = prepare_split_data(args=args)
    train_dataset, val_dataset, test_dataset, device = load_data(
        args, train_files, val_files, test_files
    )
    stats_list = normalize_data(args, train_dataset)
    compute_model_summary(args, device, train_dataset, test_dataset)

    return (
        args,
        device,
        train_dataset,
        val_dataset,
        test_dataset,
        test_filepaths,
        stats_list,
    )
