"""GPU-resident MACE + NVIDIA ALCHEMI Warp O(N) cell-list NVT example.

Requires optional extras:
    pip install -e ".[alchemi]"
"""
import argparse
from pathlib import Path
import torch

from simulon import (
    BaseModel,
    MDSimulator,
    MachineLearningForce,
    SumBackboneInterface,
    System,
    VerletIntegrator,
)

parser = argparse.ArgumentParser()
parser.add_argument("--xyz", type=str, default=str(Path(__file__).resolve().parents[1] / "run_data" / "W" / "W_bcc_stable.xyz"))
parser.add_argument("--box", type=float, default=9.6)
parser.add_argument("--model", type=str, required=True, help="Path to a MACE .model checkpoint")
parser.add_argument("--steps", type=int, default=100)
parser.add_argument("--temp", type=float, default=1000.0)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
system = System(
    filename=args.xyz,
    box_length=args.box,
    cutoff=6.0,
    skin_thickness=0.5,
    is_mlp=True,
    device=device,
)
force = MachineLearningForce(
    molecular=system,
    mlp_model_name="alchemi_mace",
    mlps_model_path=args.model,
    enable_cueq=True,
)
integrator = VerletIntegrator(
    molecular=system,
    dt=0.002,
    force_field=force,
    ensemble="NVT",
    temperature=(args.temp, args.temp),
    gamma=5.0,
)
model = BaseModel(SumBackboneInterface([force], system), integrator, system)
sim = MDSimulator(model, num_steps=args.steps, print_interval=max(1, args.steps // 5))
sim.run(enable_minimize_energy=False)
