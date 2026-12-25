"""SENET-P: a small network that grows neurons for new inputs and prunes the idle ones."""
from .config import PRESETS, RigidConfig, SenetConfig
from .network import SenetP
from .rigid import RigidNetwork
from .selector import InputSelector
from .stream import ChangingInputs

__version__ = "1.0.0"
__all__ = ["PRESETS", "RigidConfig", "SenetConfig", "SenetP", "RigidNetwork", "InputSelector", "ChangingInputs"]
