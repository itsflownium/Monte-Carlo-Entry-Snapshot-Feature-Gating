"""MCFG: training-free per-token adaptive depth for looped transformers."""
from .api import verify_equivalence, wrap
from .config import GateConfig, Thresholds
from .errors import MCFGError
from .spec import LoopSpec
from .wrapper import Calibration, MCFGGenerator

__all__ = ["wrap", "verify_equivalence", "GateConfig", "Thresholds", "LoopSpec", "MCFGError",
           "MCFGGenerator", "Calibration"]
__version__ = "0.1.0"
