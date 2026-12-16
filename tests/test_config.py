"""A test file for config.py."""

from pathlib import Path
import pytest
import yaml
from icemesh.config import Config


@pytest.fixture
def config_parameters():
    """Return sample data and model settings."""
    return {
        "data": {
            "root_dir": ".",
        },
        "model": {
            "history_size": 4,
        },
    }


@pytest.fixture
def config_file(tmp_path, config_parameters):
    """Return a config file."""
    # change a value
    config_parameters["model"]["history_size"] = 3
    filename = tmp_path / "icemesh_config.yaml"
    with open(filename, "w") as file:
        yaml.dump(config_parameters, file, sort_keys=False)
    return filename


def test_from_yaml(config_file):
    """Test Config.from_yaml."""
    config = Config.from_yaml(config_file)
    assert config.data.root_dir == Path()
    assert config.model.history_size == 3
