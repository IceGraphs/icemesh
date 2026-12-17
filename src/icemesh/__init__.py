"""Documentation about icemesh."""

import logging
from icemesh.config import Config
from icemesh.nb_data_preparation import prepare_data
from icemesh.nb_inference import run_evaluation
from icemesh.nb_training import run_training
from icemesh.wavi_to_mesh import read_pt_file
from icemesh.wavi_to_mesh import wavi_to_mesh

__all__ = [
    "Config",
    "wavi_to_mesh",
    "read_pt_file",
    "prepare_data",
    "run_evaluation",
    "run_training",
]

logging.getLogger(__name__).addHandler(logging.NullHandler())

__author__ = "Team Atlas"
__email__ = "t.vanlankveld@esciencecenter.nl"
__version__ = "0.0.1"
