"""ASH: training-free per-token adaptive depth for looped transformers."""
from .api import verify_equivalence, wrap
from .config import GateConfig, Thresholds
from .errors import ASHError
from .spec import LoopSpec
from .wrapper import Calibration, ASHGenerator

__all__ = ["wrap", "verify_equivalence", "GateConfig", "Thresholds", "LoopSpec", "ASHError",
           "ASHGenerator", "Calibration"]
__version__ = "0.1.0"
