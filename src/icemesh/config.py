"""Configuration parameters for icemesh."""

from pathlib import Path
import yaml
from pydantic import BaseModel


class DataConfig(BaseModel):
    root_dir: Path = "."  # All other data paths are relative to this root directory.

    # Regular grid.
    wavi_trajectories_subdir: Path = "WAVI_simulations/trajectories"
    wavi_checkpoints_subdir: Path = "WAVI_simulations/checkpoints"

    # Irregular mesh.
    mesh_subdir: Path = "preprocessed_datasets"
    mesh_gt_subdir: Path = "preprocessed_datasets"

    # Training / testing.
    model_subdir: Path = "results/best_models"
    checkpoint_subdir: Path = "results/checkpoints"
    train_subdir: Path = "results/training"
    test_subdir: Path = "results/testing"

    pretrained_filename: str = ""  # In checkpoint_subdir


class NetcdfConfig(BaseModel):
    # Stable complete-feature convention before model-specific selection
    feature_names: dict = [
        "u",
        "v",
        "us",
        "vs",
        "ub",
        "vb",
        "h",
        "b",
        "s",
        "dhdt",
        "accumulation",
        "basal_melt",
        "grounded_frac",
        "av_speed",
        "bed_speed",
        "weertman_c",
        "haf",
        "dsdh",
        "shelf_strain",
        "beta",
        "beta_eff",
        "tau_bed",
        "eta_av",
        "quad_f1",
        "quad_f2",
        "mask",
        "param_smb",
        "param_gt",
        "param_dt",
        "node_type_interior",
        "node_type_free_slip",
        "node_type_left_no_slip",
        "mesh_boundary",
    ]

    # Fixed prediction targets and prescribed rollout forcing fields
    target_feature_indices = [0, 1, 6]
    target_feature_names = ["u", "v", "h"]
    forcing_feature_indices = [10, 11]
    forcing_feature_names = ["accumulation", "basal_melt"]
    thickness_feature_index = 6
    mesh_boundary_feature_index = 32

    # Default model input when no explicit selection is provided
    default_selected_features = [0, 1, 6, 7, 8, 10, 11, 16, 29, 30, 31, 32]


class ModelConfig(BaseModel):
    delta_time: float = 1.0  # Time delta between files used for finite-difference targets.   #TODO(tvl) rem Note: 'dt' in orig notebooks.
    history_size: int = (
        0  # Additional timesteps besides current to include in input.   #TODO(tvl) rem Note: 'k' in original notebooks.
    )
    future_size: int = 0
    use_node_types: bool = False
    num_node_types: int = 3
    node_type_interior: int = 0
    node_type_free_slip: int = 1
    node_type_left_no_slip: int = 2
    selected_features_x: list = []
    minimum_thickness: float = 50.0
    delaunay_edge_factor: float = 1.5
    file_prefix: str = ""
    coordinate_units: str = "m"
    time_units: str = "years"
    overwrite: bool = False

    seed: int = 5  # Used to set Torch, Python, and NumPy seeds.
    model_type: str = "MGN"  # Allowed values: MGN, CNN, GCN.    # TODO(tvl) rename to network_type
    num_layers: int = 4  # Must be positive.
    batch_size: int = 8  # Must be positive.
    hidden_dim: int = 56  # Must be non-negative.
    epochs: int = 5  # Must be positive.
    opt: str = "adam"  # Allowed values: adagrad, adam, sgd, rmsprop.
    opt_scheduler: str = "none"  # Plateau; allowed values: cos, none, plateau, step.
    opt_decay_step: int = 7  # patience (?)
    opt_decay_rate: float = 0.5
    opt_threshold: float = 1e-4
    min_lr: float = 1e-8
    weight_decay: float = 1e-4
    lr: float = 1e-4
    train_ratio: float = 0.8
    validation_ratio: float = 0.1
    k: int = 0  # TODO(tvl) replace by history_size
    sigma_noise: float = 1e-3
    encoder_depth: int = 2
    decoder_depth: int = 2
    processor_depth: int = 2
    kernel: int = 2  # Must be odd (!?)
    dropout: float = 0.1
    device: str = "cuda"  # Allowed values: cpu, cuda
    use_layernorm: bool = True
    use_weighted_loss: bool = True
    max_train_time: int = 1800  # in seconds  #TODO(tvl) rename max_training_seconds
    train_dataset: str = ""  # describe the model characteristics
    shuffle: bool = True
    resume_from_weights: bool = False


class Config(BaseModel):
    """Class for icemesh configuration parameters."""

    data: DataConfig = DataConfig()
    netcdf: NetcdfConfig = NetcdfConfig()
    model: ModelConfig = ModelConfig()

    @classmethod
    def from_dict(cls, config_dict):
        """Read configs from a dict."""
        if not isinstance(config_dict, dict):
            raise TypeError("Input must be a dictionary.")
        return cls(**config_dict)

    @classmethod
    def from_yaml(cls, config_file: str):
        """Read config from a config.yaml file.

        If key is not found in config.yaml, the default value is used.
        """
        if not Path(config_file).exists():
            raise FileNotFoundError(f"Config file {config_file} not found.")

        with open(config_file) as f:
            try:
                config_dict = yaml.safe_load(f)
            except yaml.YAMLError as exception:
                raise SyntaxError(f"Error parsing config file {config_file}.") from exception
        return cls(**config_dict)
