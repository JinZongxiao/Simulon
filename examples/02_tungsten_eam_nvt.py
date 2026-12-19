"""Minimal EAM NVT example for BCC tungsten."""
from pathlib import Path
import torch

from simulon import (
    BaseModel,
    EAMForce,
    EAMParser,
    MDSimulator,
    SumBackboneInterface,
    System,
    VerletIntegrator,
)

ROOT = Path(__file__).resolve().parents[1]
device = "cuda" if torch.cuda.is_available() else "cpu"

parser = EAMParser(filepath=str(ROOT / "run_data" / "W" / "WRe_YC2.eam.fs"), device=device)
system = System(
    filename=str(ROOT / "run_data" / "W" / "W_bcc_stable.xyz"),
    box_length=9.6,
    cutoff=5.5,
    skin_thickness=0.8,
    is_fs=True,
    device=device,
)
force = EAMForce(eam_parser=parser, molecular=system)
integrator = VerletIntegrator(
    molecular=system,
    dt=0.002,
    force_field=force,
    ensemble="NVT",
    temperature=(600.0, 600.0),
    gamma=5.0,
)
model = BaseModel(SumBackboneInterface([force], system), integrator, system)
sim = MDSimulator(model, num_steps=200, print_interval=50)
sim.run(enable_minimize_energy=False)
