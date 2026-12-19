"""Core unit and smoke tests for the Simulon package."""
from pathlib import Path
import numpy as np
import torch

import simulon
from simulon import (
    BaseModel,
    Box,
    EAMForce,
    EAMParser,
    LennardJonesForce,
    MDSimulator,
    MachineLearningForce,
    SumBackboneInterface,
    System,
    VerletIntegrator,
    get_element_iron_num,
    get_element_mass,
    get_element_number,
    load_checkpoint,
    save_checkpoint,
)

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _write_bcc_w(path: Path, n: int = 3, a0: float = 3.165, dopants=None):
    coords, elems = [], []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                coords.append([i * a0, j * a0, k * a0]); elems.append("W")
                coords.append([(i + 0.5) * a0, (j + 0.5) * a0, (k + 0.5) * a0]); elems.append("W")
    if dopants:
        for idx, sym in dopants.items():
            elems[idx] = sym
    lines = [str(len(elems)), "bcc W test"]
    for sym, (x, y, z) in zip(elems, coords):
        lines.append(f"{sym} {x:.6f} {y:.6f} {z:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return n * a0


def test_periodic_table_coverage():
    expected = {"H": 1, "O": 8, "Ar": 18, "Ti": 22, "Y": 39, "Zr": 40, "Er": 68, "W": 74, "Re": 75}
    for sym, z_ref in expected.items():
        assert int(get_element_number(sym).item()) == z_ref
        assert float(get_element_mass(sym).item()) > 0.0
        _ = int(get_element_iron_num(sym).item())


def test_single_atom_dopants_and_velocity_units(tmp_path):
    xyz = tmp_path / "w52_ti_er.xyz"
    box_l = _write_bcc_w(xyz, n=3, dopants={0: "Ti", 1: "Er"})
    sys_mol = System(filename=str(xyz), box_length=box_l, cutoff=4.5, skin_thickness=0.8, is_mlp=True, device=DEVICE)

    assert set(sys_mol.atom_set) == {"Ti", "Er", "W"}
    assert int(sys_mol.atomic_numbers[0].item()) == 22
    assert int(sys_mol.atomic_numbers[1].item()) == 68

    sys_mol.create_velocity_gaussian(temperature=1423.0, seed=42)
    ke_ev = 0.5 * torch.sum(sys_mol.atom_mass.unsqueeze(1) * (sys_mol.atom_velocities ** 2)).item() * 1.036427e-4
    t_init = 2.0 * ke_ev / ((3 * sys_mol.atom_count - 3) * 8.617333262e-5)
    assert 700.0 < t_init < 2300.0


def test_box_minimum_image():
    box = Box(10.0, device="cpu")
    dr = torch.tensor([[9.2, -9.5, 0.4]], dtype=torch.float32)
    mic = box.minimum_image(dr)
    assert torch.allclose(mic, torch.tensor([[-0.8, 0.5, 0.4]], dtype=torch.float32), atol=1e-5)


def test_eam_nvt_float64_and_checkpoint(tmp_path):
    w_xyz = ROOT / "run_data" / "W" / "W_bcc_stable.xyz"
    w_eam = ROOT / "run_data" / "W" / "WRe_YC2.eam.fs"
    parser = EAMParser(filepath=str(w_eam), device=DEVICE)
    sys_mol = System(filename=str(w_xyz), box_length=9.6, cutoff=5.5, skin_thickness=0.8, is_fs=True, device=DEVICE)
    ff = EAMForce(eam_parser=parser, molecular=sys_mol)
    vi = VerletIntegrator(molecular=sys_mol, dt=0.002, force_field=ff, ensemble="NVT", temperature=(600.0, 600.0), gamma=5.0)
    model = BaseModel(SumBackboneInterface([ff], sys_mol), vi, sys_mol)
    sim = MDSimulator(model, num_steps=20, print_interval=20)

    assert sim.gpu_energies.dtype == torch.float64
    assert sim.gpu_trajectory.dtype == torch.float32
    out = sim.run(enable_minimize_energy=False)
    energies = np.asarray(out["energies"], dtype=np.float64)
    assert np.all(np.isfinite(energies))
    assert -10.0 < (energies[-1] / sys_mol.atom_count) < -7.0

    ckpt = tmp_path / "state.pt"
    save_checkpoint(model, step=20, path=str(ckpt))
    step = load_checkpoint(model, path=str(ckpt))
    assert step == 21


def test_lj_nvt_runs():
    ar_xyz = ROOT / "run_data" / "Ar" / "Ar.xyz"
    lj_params = {"[0 0]": {"epsilon": 0.0104, "sigma": 3.4}}
    sys_mol = System(filename=str(ar_xyz), box_length=16.901, cutoff=8.5, skin_thickness=2.0, parameter=lj_params, device=DEVICE)
    ff = LennardJonesForce(sys_mol)
    vi = VerletIntegrator(molecular=sys_mol, dt=0.001, force_field=ff, ensemble="NVT", temperature=(90.0, 90.0), gamma=1.0)
    model = BaseModel(SumBackboneInterface([ff], sys_mol), vi, sys_mol)
    sim = MDSimulator(model, num_steps=20, print_interval=20)
    out = sim.run(enable_minimize_energy=False)
    assert np.all(np.isfinite(out["energies"]))


def test_public_api_exports():
    assert hasattr(simulon, "__version__")
    assert MachineLearningForce is not None
    import simulation_agent  # noqa: F401


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        for fn in (
            test_periodic_table_coverage,
            lambda: test_single_atom_dopants_and_velocity_units(tp),
            test_box_minimum_image,
            lambda: test_eam_nvt_float64_and_checkpoint(tp),
            test_lj_nvt_runs,
            test_public_api_exports,
        ):
            fn()
    print("ALL_CORE_TESTS_PASSED")
