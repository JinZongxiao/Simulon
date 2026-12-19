"""Simulon: PyTorch-based molecular dynamics engine."""

from core.box import Box
from core.barostat import BerendsenBarostat
from core.element_info import (
    element_info,
    get_element_iron_num,
    get_element_mass,
    get_element_number,
    get_element_radius,
)
from core.energy_minimizer import minimize_energy
from core.force.born_mayer_huggins_force import BornMayerHugginsForce
from core.force.eam_force import EAMForce
from core.force.lennard_jones_force import LennardJonesForce
from core.integrator.integrator import VerletIntegrator
from core.md_model import BackboneInterface, BaseModel, SumBackboneInterface
from core.md_simulation import MDSimulator
from io_utils.eam_parser import EAMParser
from io_utils.reader import AtomFileReader as System
from io_utils.reader import AtomFileReader
from io_utils.restart import load_checkpoint, save_checkpoint
from machine_learning_potentials.machine_learning_force import MachineLearningForce

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "System",
    "AtomFileReader",
    "Box",
    "EAMParser",
    "LennardJonesForce",
    "EAMForce",
    "BornMayerHugginsForce",
    "MachineLearningForce",
    "AlchemiMACEForce",
    "SimulonAlchemiEngine",
    "BackboneInterface",
    "SumBackboneInterface",
    "BaseModel",
    "VerletIntegrator",
    "BerendsenBarostat",
    "MDSimulator",
    "minimize_energy",
    "save_checkpoint",
    "load_checkpoint",
    "element_info",
    "get_element_iron_num",
    "get_element_mass",
    "get_element_number",
    "get_element_radius",
]


def __getattr__(name: str):
    if name in ("AlchemiMACEForce", "SimulonAlchemiEngine"):
        try:
            from core import alchemi_backend
            return getattr(alchemi_backend, name)
        except ImportError as exc:
            raise ImportError(
                f"{name} requires optional ALCHEMI/MACE dependencies. "
                'Install with: pip install -e ".[alchemi]"'
            ) from exc
    raise AttributeError(f"module 'simulon' has no attribute {name!r}")
