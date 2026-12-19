"""Minimal Lennard-Jones NVT example for liquid argon."""
from pathlib import Path
import torch

from simulon import (
    BaseModel,
    LennardJonesForce,
    MDSimulator,
    SumBackboneInterface,
    System,
    VerletIntegrator,
)

ROOT = Path(__file__).resolve().parents[1]
device = "cuda" if torch.cuda.is_available() else "cpu"

lj_params = {"[0 0]": {"epsilon": 0.0104, "sigma": 3.4}}
system = System(
    filename=str(ROOT / "run_data" / "Ar" / "Ar.xyz"),
    box_length=16.901,
    cutoff=8.5,
    skin_thickness=2.0,
    parameter=lj_params,
    device=device,
)
force = LennardJonesForce(system)
integrator = VerletIntegrator(
    molecular=system,
    dt=0.001,
    force_field=force,
    ensemble="NVT",
    temperature=(90.0, 90.0),
    gamma=1.0,
)
model = BaseModel(SumBackboneInterface([force], system), integrator, system)
sim = MDSimulator(model, num_steps=200, print_interval=50)
sim.run(enable_minimize_energy=False)
