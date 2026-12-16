"""Configuration.

All settings are defined in this module. No other file needs to be changed.

**Paths.** `DATASET_DIR` contains the trajectory files: in training mode all trajectories (split according to `SPLIT`), in test mode only the trajectories to test. Checkpoints and their metadata files are written to and read from `MODEL_DIR`. Training curves and test results are written below `TRAINING_RESULTS_DIR` and `TESTING_RESULTS_DIR`.

**Run mode.** `"train"` loads the training, validation and test splits, computes the normalization statistics from the training split and trains a model. `"test"` tests every selected file in `DATASET_DIR` without a split; the normalization statistics of each tested checkpoint are read from its metadata file.

**File selection.** `DATASET_PATTERN` is a file-name filter (fnmatch, `*` is appended; empty: all `.nc` files). Only the selected files are used. All selected files must be in the `trajectory_sequence` format. Two properties are not set here but read from the files: the time step `dt` (`snapshot_interval_years`, `dataset_time_step`) and the basal-melt parameterizations (`configure_parameterizations`).

**Data split** (training mode only). The split is made per trajectory file, in one of two modes. `split_data` (`nb_trajectory_files`) describes both in detail.

| Setting | Meaning |
|---|---|
| `SPLIT["mode"]` | `"per_group"`: a fixed number of test and validation files per group; `"random"`: files shuffled and divided by fractions |
| `SPLIT["group_attribute"]` | `per_group`: file attribute (or list of attributes) that defines the groups, for example `seed_name` |
| `SPLIT["test_per_group"]` | `per_group`: number of test files per group (the first ones in file-name order) |
| `SPLIT["validation_per_group"]` | `per_group`: number of validation files per group (the next ones); the remaining files of the group are used for training |
| `SPLIT["fractions"]` | `random`: `[train, validation, test]`, sum 1 |
| `SPLIT["seed"]` | `random`: seed of the shuffle (independent of `SEED`) |

The split of a training run is stored in its metadata file (`data_split` in `args_json`). In test mode the files must contain the parameterization channels that the tested checkpoints expect.

**Hyperparameters.** `CONFIG` holds all model and training settings. The complete dictionary is stored in the metadata file of every checkpoint (`args_json`). Testing rebuilds each model from these stored settings, not from `CONFIG`. Settings whose meaning is not evident from the name:

| Setting | Meaning |
|---|---|
| `past_steps` | number of earlier time steps in the model input in addition to the current state |
| `rollout_steps` | future steps per sample, used by the rollout loss and by the validation rollout (at least 1) |
| `start_time_stride` | training uses every n-th start time per trajectory, with a new random offset every epoch |
| `sigma_noise` | standard deviation of the training noise on `u`, `v`, `h`, as a fraction of a typical one-step change |
| `output_weights` | relative weights of `u`, `v` and `h` in the data and rollout loss, scaled to a mean of 1 |
| `velocity_target` | `"tendency"`: the model predicts `du/dt`, `dv/dt`, `dh/dt`; `"state"`: it predicts `u`, `v` at `t+1` and `dh/dt` |
| `melt_input` | basal-melt input in channel 6: `"forcing"` (the melt forcing as stored, for example `T_deep`; the model learns the melt law implicitly) or `"field"` (melt field computed by an implemented law, `nb_basal_melt`). The older name `"parameter"` means `"forcing"`. |
| `use_node_type`, `num_node_types` | whether the node-type one-hot channels are given to the model, and how many there are in the data |
| `model_name` | file name of the checkpoint; empty: automatic name from the main settings (see `make_model_name` in `nb_checkpoints`) |

**Checkpoints to test.** `SINGLE_STEP_MODELS` and `ROLLOUT_MODELS` map a label to a checkpoint file in `MODEL_DIR`. The label names the model inside the result file.

**Evaluation.** `EVALUATION["reference_dir"]` is the folder of the regular reference files of irregular test files (`None`: the folder of the test file; see `nb_testing`, *Evaluation at the original regular nodes*). `EVALUATION["grounding_line_band"]` is the half-width in metres of the grounding-line zone used for the errors per region.
"""

from pathlib import Path

# TODO(tvl) move all these global variables into config.py

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
# ROOT_DIR = Path("C:/storage/IceGraph")
ROOT_DIR = Path("/storage/IceGraphs/data/icegraph-kori-tdeep")
# DATASET_DIR = ROOT_DIR / "preprocessed_datasets" / "kori_tdeep_v5"   # train: all trajectories (split by SPLIT); test: only test trajectories
DATASET_DIR = (
    ROOT_DIR / "kori_tdeep_v5"
)  # train: all trajectories (split by SPLIT); test: only test trajectories
MODEL_DIR = ROOT_DIR / "best_models"  # checkpoints (.pt) and metadata (_metadata.nc)
TRAINING_RESULTS_DIR = ROOT_DIR / "results" / "training"
TESTING_RESULTS_DIR = ROOT_DIR / "results" / "testing"

# -----------------------------------------------------------------------------
# Run mode: "train" (train a model, then test) or "test" (only test checkpoints)
# -----------------------------------------------------------------------------
RUN_MODE = "train"

# -----------------------------------------------------------------------------
# File selection and data split (training mode only)
# -----------------------------------------------------------------------------
DATASET_PATTERN = (
    "koriulb_2km_dt1_"  # file-name filter (fnmatch, "*" is appended); "": all .nc files
)

SPLIT = {
    "mode": "per_group",  # "per_group" or "random"
    "group_attribute": "seed_name",  # per_group: file attribute that defines a group (here: trajectories of one seed)
    "test_per_group": 1,  # per_group: test files per group (the first ones in file-name order)
    "validation_per_group": 1,  # per_group: validation files per group (the next ones); the rest is training
    "fractions": [0.8, 0.1, 0.1],  # random: train, validation, test
    "seed": 0,  # random: seed of the shuffle
}

SEED = 5  # seed of Python, NumPy and PyTorch

# -----------------------------------------------------------------------------
# Model and training settings (stored with every checkpoint)
# -----------------------------------------------------------------------------
CONFIG = {
    # Architecture
    "model_type": "MGN",  # "MGN" or "CNN"
    "num_layers": 5,  # message-passing layers (MGN) or convolution layers (CNN)
    "hidden_dim": 64,  # width of the latent features
    "encoder_depth": 3,  # MGN: layers of the node and edge encoder MLPs
    "decoder_depth": 3,  # MGN: layers of the decoder MLP
    "processor_depth": 3,  # MGN: layers of the edge and node MLPs in every processor layer
    "kernel": 3,  # CNN: convolution kernel size (odd)
    "dropout": 0.0,  # CNN: dropout probability
    # Optimization
    "batch_size": 8,
    "epochs": 3,
    "opt": "adamw",  # "adamw", "adam", "radam", "sgd", "rmsprop" or "adagrad"
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "opt_scheduler": "plateau",  # "none", "step", "cos" or "plateau"
    "opt_decay_rate": 0.5,  # step and plateau: factor applied to the learning rate
    "opt_decay_step": 3,  # step: epochs between reductions; plateau: patience (3 -> reduction after 4 epochs without improvement)
    "opt_threshold": 1e-4,  # plateau: minimum absolute improvement of the validation total loss
    "min_lr": 1e-7,  # cos and plateau: lower bound of the learning rate
    # "opt_restart": 50,              # cos: period of the cosine schedule in epochs (default: epochs)
    "grad_clip_norm": 1.0,  # maximum norm of all gradients per update; 0 disables clipping
    "max_train_time": 15000,  # wall-clock limit of the training loop in seconds; None disables the limit
    "mixed_precision": True,  # bf16 autocast for the forward passes on CUDA devices
    "shuffle": True,  # shuffle the training samples every epoch
    # Losses
    "output_weights": [
        5.0,
        5.0,
        1.0,
    ],  # weights of u, v and h in the data and rollout loss (scaled to a mean of 1)
    "lambda_phys": 0.0,  # weight of the continuity-equation loss; 0 disables it
    "lambda_rollout": 0.0,  # weight of the rollout loss; 0 disables it
    "rollout_steps": 5,  # future steps per sample (rollout loss and validation rollout); at least 1
    "sigma_noise": 0.1,  # training noise as a fraction of a typical one-step change; 0 disables it
    # Time stepping and prediction target
    "past_steps": 0,  # earlier time steps in the input in addition to the current state
    "velocity_target": "tendency",  # "tendency": du/dt, dv/dt, dh/dt; "state": u(t+1), v(t+1), dh/dt
    # "start_time_stride": 4,           # training uses every n-th start time per trajectory (random offset per epoch)s
    "start_time_stride": 25,  # training uses every n-th start time per trajectory (random offset per epoch)s
    # Input features
    "use_node_type": True,  # give the node-type one-hot channels to the model
    "num_node_types": 4,  # number of node-type channels in the data
    "melt_input": "field",  # "forcing": channel 6 as stored (melt law learned implicitly); "field": melt field of an implemented law (`nb_basal_melt`)
    # Run and checkpoint
    "device": "cuda",  # falls back to the CPU when CUDA is not available
    "model_name": "tendency_shortt_3ep",  # checkpoint file name; empty: automatic name (make_model_name)
    "checkpoint_dir": MODEL_DIR,
}

# -----------------------------------------------------------------------------
# Checkpoints to test: {label: checkpoint file in MODEL_DIR}
# -----------------------------------------------------------------------------
MODEL_NAME = CONFIG["model_name"]
SINGLE_STEP_MODELS = {
    # "MGN": "mMGN_nl3_bs8_hd64_ep100_optadamw_schplateau_ds5_dr0.5_wd0.0001_lr0.0001_ot0.0001_min_lr1e-07_pt0_dt1_rs1_sn0.001_untT_nnt4_upaT_npa6_shT_lp0_lamrol0_devcuda_enc3_dec3_proc3_mtt3600_tdkori_2.pt",
    "MGN": f"{MODEL_NAME}.pt"
    # "CNN": "<checkpoint>.pt",
}

ROLLOUT_MODELS = {
    # "MGN": "state_long2.pt",
    "MGN": f"{MODEL_NAME}.pt"
}

# -----------------------------------------------------------------------------
# Evaluation settings (Testing section of the notebook)
# -----------------------------------------------------------------------------
EVALUATION = {
    "reference_dir": None,  # folder of the regular reference files of irregular test files; None: folder of the test file
    "grounding_line_band": 10.0e3,  # half-width of the grounding-line zone of the per-region errors [m]
}
