"""Explicit material point methods on the GPU with NVIDIA Warp."""
from .materials import COPPER, Conductor, DruckerPrager, Elastic, JohnsonCook
from .mechanical import MechanicalMPM
from .thermal import ThermalMPM
from .thermomechanical import ThermoMechanicalMPM

__all__ = ["COPPER", "Conductor", "DruckerPrager", "Elastic", "JohnsonCook", "MechanicalMPM", "ThermalMPM", "ThermoMechanicalMPM"]
__version__ = "0.3.0"
