#!/usr/bin/env python3
"""Short ODS-W tensile smoke run with an ASE/MACE teacher potential.

This runner is intentionally conservative: it is for checking whether the
current W-Zr-Y-O teacher can survive a small tensile deformation on an ODS-W
geometry seed. It is not a production ODS-W mechanics validation by itself.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


EV_A3_TO_BAR = 1_602_176.6208
KB_EV_PER_K = 8.617333262e-5


def _load_cell_from_summary(path: Path) -> list[list[float]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "box_vectors_A" in data:
        return [[float(x) for x in row] for row in data["box_vectors_A"]]
    if "box_lengths_A" in data:
        lengths = [float(x) for x in data["box_lengths_A"]]
        return [[lengths[0], 0.0, 0.0], [0.0, lengths[1], 0.0], [0.0, 0.0, lengths[2]]]
    raise ValueError(f"summary does not contain box_vectors_A or box_lengths_A: {path}")


def _temperature_from_kinetic(kinetic_eV: float, n_atoms: int) -> float:
    dof = max(1, 3 * int(n_atoms) - 3)
    return 2.0 * float(kinetic_eV) / (dof * KB_EV_PER_K)


def _max_force(forces) -> float:
    return float((forces**2).sum(axis=1).max() ** 0.5)


def _run_pre_relax(atoms, args: argparse.Namespace, output_dir: Path) -> dict[str, Any]:
    if int(args.pre_relax_steps) <= 0:
        return {
            "pre_relax_enabled": False,
            "pre_relax_steps_completed": 0,
            "pre_relax_initial_max_force_eV_A": None,
            "pre_relax_final_max_force_eV_A": None,
            "pre_relax_final_energy_eV": None,
        }
    from ase.optimize import FIRE

    forces0 = atoms.get_forces()
    initial_max_force = _max_force(forces0)
    log_path = output_dir / "pre_relax_fire.log"
    dyn = FIRE(atoms, logfile=str(log_path))
    dyn.run(fmax=float(args.pre_relax_fmax_eV_A), steps=int(args.pre_relax_steps))
    forces1 = atoms.get_forces()
    return {
        "pre_relax_enabled": True,
        "pre_relax_steps_completed": int(dyn.nsteps),
        "pre_relax_fmax_target_eV_A": float(args.pre_relax_fmax_eV_A),
        "pre_relax_initial_max_force_eV_A": initial_max_force,
        "pre_relax_final_max_force_eV_A": _max_force(forces1),
        "pre_relax_final_energy_eV": float(atoms.get_potential_energy()),
        "pre_relax_log": str(log_path),
    }


def _safe_stress(atoms) -> tuple[bool, list[float] | None, str]:
    try:
        stress = atoms.get_stress(voigt=True)
    except Exception as exc:  # pragma: no cover - depends on MACE runtime.
        return False, None, str(exc)
    if stress is None or len(stress) < 3:
        return False, None, "ASE calculator returned no usable stress"
    values = [float(stress[0]), float(stress[1]), float(stress[2])]
    if not all(math.isfinite(x) for x in values):
        return False, None, "ASE calculator returned non-finite stress"
    return True, values, ""


def _plot(csv_path: Path, output_dir: Path, stress_available: bool) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    strain = [float(row["strain"]) for row in rows]
    temp = [float(row["temperature_K"]) for row in rows]
    max_force = [float(row["max_force_eV_A"]) for row in rows]
    drift = [float(row["energy_drift_per_atom_eV"]) for row in rows]

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.0))
    ax = axes[0][0]
    if stress_available:
        stress = [float(row["tension_xx_bar"]) for row in rows]
        ax.plot(strain, stress, lw=2.0)
        ax.set_ylabel("Axial tension stress (bar)")
    else:
        pot = [float(row["potential_energy_eV"]) / max(1, int(float(rows[0]["n_atoms"]))) for row in rows]
        ax.plot(strain, pot, lw=2.0)
        ax.set_ylabel("Potential energy / atom (eV)")
    ax.set_xlabel("Engineering strain")
    ax.grid(True, alpha=0.28)

    axes[0][1].plot(strain, temp, lw=2.0, color="#c44e52")
    axes[0][1].set_xlabel("Engineering strain")
    axes[0][1].set_ylabel("Temperature (K)")
    axes[0][1].grid(True, alpha=0.28)

    axes[1][0].plot(strain, max_force, lw=2.0, color="#4c72b0")
    axes[1][0].set_xlabel("Engineering strain")
    axes[1][0].set_ylabel("Max |F| (eV/A)")
    axes[1][0].grid(True, alpha=0.28)

    axes[1][1].plot(strain, drift, lw=2.0, color="#55a868")
    axes[1][1].set_xlabel("Engineering strain")
    axes[1][1].set_ylabel("Energy drift / atom (eV)")
    axes[1][1].grid(True, alpha=0.28)

    fig.suptitle("ODS-W MACE tensile smoke")
    fig.tight_layout()
    png = output_dir / "odsw_tensile_smoke.png"
    fig.savefig(png, dpi=180)
    plt.close(fig)
    return str(png)


def run_odsw_tensile_mace(args: argparse.Namespace) -> dict[str, Any]:
    from ase import units
    from ase.io import read, write
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
    from mace.calculators import MACECalculator

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    atoms = read(args.structure)
    atoms.pbc = (True, True, True)
    if args.summary:
        atoms.set_cell(_load_cell_from_summary(Path(args.summary)), scale_atoms=False)
    elif args.box_length_A > 0.0:
        L = float(args.box_length_A)
        atoms.set_cell([[L, 0.0, 0.0], [0.0, L, 0.0], [0.0, 0.0, L]], scale_atoms=False)
    if atoms.cell.volume <= 0.0:
        raise ValueError("No valid cell found. Pass --summary or --box-length-A.")

    calc = MACECalculator(model_paths=args.model, device=args.device, default_dtype=args.default_dtype)
    atoms.calc = calc
    pre_relax_summary = _run_pre_relax(atoms, args, output_dir)
    pre_relaxed_path = output_dir / "pre_relaxed_structure.xyz"
    write(pre_relaxed_path, atoms)
    MaxwellBoltzmannDistribution(atoms, temperature_K=float(args.temperature_K), rng=None)
    Stationary(atoms)
    ZeroRotation(atoms)
    dyn = Langevin(
        atoms,
        timestep=float(args.dt_fs) * units.fs,
        temperature_K=float(args.temperature_K),
        friction=float(args.friction_per_fs) / units.fs,
    )

    baseline_total = None
    stress_available, baseline_stress, stress_error = _safe_stress(atoms)
    stress_sign_note = (
        "ASE stress is reported in eV/A^3; tension_xx_bar uses baseline-subtracted axial stress. "
        "Treat as a diagnostic unless the MACE stress target has been validated."
    )
    rows: list[dict[str, Any]] = []
    traj_path = output_dir / "trajectory.xyz"
    no_nan = True
    abort_reason = ""
    max_temp = 0.0
    max_force_seen = 0.0
    max_abs_drift = 0.0

    axis = {"x": 0, "y": 1, "z": 2}[args.axis]
    initial_length = float(atoms.cell.lengths()[axis])
    dt_ps = float(args.dt_fs) * 1.0e-3

    for step in range(int(args.steps) + 1):
        potential = float(atoms.get_potential_energy())
        kinetic = float(atoms.get_kinetic_energy())
        total = potential + kinetic
        if baseline_total is None:
            baseline_total = total
        temp = _temperature_from_kinetic(kinetic, len(atoms))
        forces = atoms.get_forces()
        max_force = _max_force(forces)
        current_length = float(atoms.cell.lengths()[axis])
        strain = current_length / initial_length - 1.0
        drift = (total - baseline_total) / len(atoms)
        max_temp = max(max_temp, temp)
        max_force_seen = max(max_force_seen, max_force)
        max_abs_drift = max(max_abs_drift, abs(drift))

        stress_ok, stress_values, current_stress_error = _safe_stress(atoms)
        if not stress_ok:
            stress_available = False
            if current_stress_error and not stress_error:
                stress_error = current_stress_error
        tension_values = [float("nan"), float("nan"), float("nan")]
        if stress_available and stress_values is not None and baseline_stress is not None:
            tension_values = [
                (stress_values[i] - baseline_stress[i]) * EV_A3_TO_BAR
                for i in range(3)
            ]

        finite = all(
            math.isfinite(x)
            for x in (
                potential,
                kinetic,
                total,
                temp,
                max_force,
                drift,
                strain,
            )
        )
        no_nan = no_nan and finite

        should_log = step % int(args.log_interval) == 0 or step == int(args.steps)
        if should_log:
            rows.append(
                {
                    "step": step,
                    "time_ps": step * dt_ps,
                    "strain": strain,
                    "n_atoms": len(atoms),
                    "tension_xx_bar": tension_values[0],
                    "tension_yy_bar": tension_values[1],
                    "tension_zz_bar": tension_values[2],
                    "ase_stress_xx_eV_A3": stress_values[0] if stress_values else "",
                    "ase_stress_yy_eV_A3": stress_values[1] if stress_values else "",
                    "ase_stress_zz_eV_A3": stress_values[2] if stress_values else "",
                    "potential_energy_eV": potential,
                    "kinetic_energy_eV": kinetic,
                    "total_energy_eV": total,
                    "temperature_K": temp,
                    "max_force_eV_A": max_force,
                    "energy_drift_per_atom_eV": drift,
                    "box_length_x_A": float(atoms.cell.lengths()[0]),
                    "box_length_y_A": float(atoms.cell.lengths()[1]),
                    "box_length_z_A": float(atoms.cell.lengths()[2]),
                }
            )
            write(traj_path, atoms, append=traj_path.exists())
            print(
                f"Step {step}/{int(args.steps)}: strain={strain:.6f}, "
                f"T={temp:.2f} K, maxF={max_force:.3f} eV/A, drift={drift:.4f} eV/atom",
                flush=True,
            )

        if not finite:
            abort_reason = "non-finite energy/temperature/force detected"
            if not should_log:
                rows.append(
                    {
                        "step": step,
                        "time_ps": step * dt_ps,
                        "strain": strain,
                        "n_atoms": len(atoms),
                        "tension_xx_bar": tension_values[0],
                        "tension_yy_bar": tension_values[1],
                        "tension_zz_bar": tension_values[2],
                        "ase_stress_xx_eV_A3": stress_values[0] if stress_values else "",
                        "ase_stress_yy_eV_A3": stress_values[1] if stress_values else "",
                        "ase_stress_zz_eV_A3": stress_values[2] if stress_values else "",
                        "potential_energy_eV": potential,
                        "kinetic_energy_eV": kinetic,
                        "total_energy_eV": total,
                        "temperature_K": temp,
                        "max_force_eV_A": max_force,
                        "energy_drift_per_atom_eV": drift,
                        "box_length_x_A": float(atoms.cell.lengths()[0]),
                        "box_length_y_A": float(atoms.cell.lengths()[1]),
                        "box_length_z_A": float(atoms.cell.lengths()[2]),
                    }
                )
                write(traj_path, atoms, append=traj_path.exists())
            break
        if args.abort_temperature_K > 0.0 and temp > float(args.abort_temperature_K):
            abort_reason = f"temperature exceeded abort_temperature_K={args.abort_temperature_K}"
            if not should_log:
                rows.append(
                    {
                        "step": step,
                        "time_ps": step * dt_ps,
                        "strain": strain,
                        "n_atoms": len(atoms),
                        "tension_xx_bar": tension_values[0],
                        "tension_yy_bar": tension_values[1],
                        "tension_zz_bar": tension_values[2],
                        "ase_stress_xx_eV_A3": stress_values[0] if stress_values else "",
                        "ase_stress_yy_eV_A3": stress_values[1] if stress_values else "",
                        "ase_stress_zz_eV_A3": stress_values[2] if stress_values else "",
                        "potential_energy_eV": potential,
                        "kinetic_energy_eV": kinetic,
                        "total_energy_eV": total,
                        "temperature_K": temp,
                        "max_force_eV_A": max_force,
                        "energy_drift_per_atom_eV": drift,
                        "box_length_x_A": float(atoms.cell.lengths()[0]),
                        "box_length_y_A": float(atoms.cell.lengths()[1]),
                        "box_length_z_A": float(atoms.cell.lengths()[2]),
                    }
                )
                write(traj_path, atoms, append=traj_path.exists())
            break
        if args.abort_max_force_eV_A > 0.0 and max_force > float(args.abort_max_force_eV_A):
            abort_reason = f"max force exceeded abort_max_force_eV_A={args.abort_max_force_eV_A}"
            if not should_log:
                rows.append(
                    {
                        "step": step,
                        "time_ps": step * dt_ps,
                        "strain": strain,
                        "n_atoms": len(atoms),
                        "tension_xx_bar": tension_values[0],
                        "tension_yy_bar": tension_values[1],
                        "tension_zz_bar": tension_values[2],
                        "ase_stress_xx_eV_A3": stress_values[0] if stress_values else "",
                        "ase_stress_yy_eV_A3": stress_values[1] if stress_values else "",
                        "ase_stress_zz_eV_A3": stress_values[2] if stress_values else "",
                        "potential_energy_eV": potential,
                        "kinetic_energy_eV": kinetic,
                        "total_energy_eV": total,
                        "temperature_K": temp,
                        "max_force_eV_A": max_force,
                        "energy_drift_per_atom_eV": drift,
                        "box_length_x_A": float(atoms.cell.lengths()[0]),
                        "box_length_y_A": float(atoms.cell.lengths()[1]),
                        "box_length_z_A": float(atoms.cell.lengths()[2]),
                    }
                )
                write(traj_path, atoms, append=traj_path.exists())
            break
        if step >= int(args.steps):
            break

        target_next_strain = strain + float(args.strain_rate_per_ps) * dt_ps
        scale = (1.0 + target_next_strain) / max(1.0e-12, 1.0 + strain)
        cell = atoms.cell.array.copy()
        cell[axis, :] *= scale
        atoms.set_cell(cell, scale_atoms=True)
        dyn.run(1)

    csv_path = output_dir / "odsw_tensile_log.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    plot_path = _plot(csv_path, output_dir, stress_available=stress_available)

    summary = {
        "workflow": "odsw_tensile_mace_smoke",
        "structure": str(args.structure),
        "structure_summary": str(args.summary) if args.summary else "",
        "model": str(args.model),
        "output_dir": str(output_dir),
        "n_atoms": len(atoms),
        "axis": args.axis,
        "steps_requested": int(args.steps),
        "steps_completed": int(rows[-1]["step"]) if rows else 0,
        "dt_fs": float(args.dt_fs),
        "strain_rate_per_ps": float(args.strain_rate_per_ps),
        "final_strain": float(rows[-1]["strain"]) if rows else None,
        "temperature_K": float(args.temperature_K),
        "max_temperature_K": max_temp,
        "max_force_eV_A": max_force_seen,
        "max_abs_energy_drift_per_atom_eV": max_abs_drift,
        "no_nan": no_nan,
        "aborted": bool(abort_reason),
        "abort_reason": abort_reason,
        **pre_relax_summary,
        "pre_relaxed_structure": str(pre_relaxed_path),
        "stress_available": bool(stress_available),
        "stress_error": stress_error,
        "stress_sign_note": stress_sign_note,
        "csv": str(csv_path),
        "trajectory": str(traj_path),
        "plot": plot_path,
        "notes": [
            "This is a short ODS-W tensile smoke run using the MACE teacher, not a production stress-strain validation.",
            "The geometry should be treated as W matrix plus dispersed pseudo-oxide particles.",
            "Use stress only as a diagnostic until MACE stress prediction is explicitly validated for this dataset.",
        ],
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"ODS-W MACE tensile smoke completed. Summary: {summary_path}")
    return summary


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run a short ODS-W tensile smoke with an ASE/MACE teacher.")
    p.add_argument("--model", required=True)
    p.add_argument("--structure", required=True)
    p.add_argument("--summary", default="", help="Structure summary.json containing box_vectors_A.")
    p.add_argument("--box-length-A", type=float, default=0.0)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--default-dtype", default="float32")
    p.add_argument("--axis", choices=("x", "y", "z"), default="x")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--dt-fs", type=float, default=0.25)
    p.add_argument("--temperature-K", type=float, default=300.0)
    p.add_argument("--friction-per-fs", type=float, default=0.01)
    p.add_argument("--strain-rate-per-ps", type=float, default=0.001)
    p.add_argument("--log-interval", type=int, default=100)
    p.add_argument("--abort-temperature-K", type=float, default=3000.0)
    p.add_argument("--abort-max-force-eV-A", type=float, default=300.0)
    p.add_argument("--pre-relax-steps", type=int, default=0)
    p.add_argument("--pre-relax-fmax-eV-A", type=float, default=5.0)
    return p


def main() -> None:
    run_odsw_tensile_mace(_build_parser().parse_args())


if __name__ == "__main__":
    main()
