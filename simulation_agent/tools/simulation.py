"""Simulation tools — run MD workflows via subprocess in the sim Python env."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

from .permissions import RiskLevel
from .registry import ToolContext, ToolSpec, ToolRegistry


# ------------------------------------------------------------------
# Material profiles — per-material defaults for structure/potential/
# lattice parameters.  The LLM can override any field via tool args.
# Add new materials here; no other code changes required.
# ------------------------------------------------------------------
_MATERIAL_PROFILES: dict[str, dict] = {
    "W": {
        "structure_rel":  "run_data/W/W250.xyz",
        "eam_rel":        "run_data/W/WRe_YC2.eam.fs",
        "output_prefix":  "w",
        "lattice_param":  3.1652,
        "poisson_ratio":  0.28,
        # run_scripts module / function names
        "tensile_module": "w_tensile",
        "tensile_func":   "run_w_tensile",
        "crack_module":   "w_crack",
        "crack_func":     "run_w_crack",
        "indent_module":  "w_indent",
        "indent_func":    "run_w_indent",
    },
    "ODS-W": {
        # ODS-W uses MACE MLP; structure contains W + O + Y atoms
        "structure_rel":  "run_data/ODS-W/odsw_init.xyz",
        "eam_rel":        "run_data/ODS-W/mace_odsw.model",
        "output_prefix":  "odsw",
        "lattice_param":  3.185,
        "poisson_ratio":  0.28,
        "tensile_module": "odsw_tensile_mace",
        "tensile_func":   "run_odsw_tensile",
        # crack/indent for ODS-W fall back to W scripts for now
        "crack_module":   "w_crack",
        "crack_func":     "run_w_crack",
        "indent_module":  "w_indent",
        "indent_func":    "run_w_indent",
    },
    "W-Re": {
        # W-Re alloy — reuse WRe potential, override lattice_param
        "structure_rel":  "run_data/W/W250.xyz",
        "eam_rel":        "run_data/W/WRe_YC2.eam.fs",
        "output_prefix":  "wre",
        "lattice_param":  3.165,
        "poisson_ratio":  0.28,
        "tensile_module": "w_tensile",
        "tensile_func":   "run_w_tensile",
        "crack_module":   "w_crack",
        "crack_func":     "run_w_crack",
        "indent_module":  "w_indent",
        "indent_func":    "run_w_indent",
    },
}

_DEFAULT_MATERIAL = "W"


def _profile(args: dict, root: Path) -> dict:
    """Resolve the material profile and merge with any per-call overrides."""
    mat = args.get("material", _DEFAULT_MATERIAL)
    if mat not in _MATERIAL_PROFILES:
        mat = _DEFAULT_MATERIAL
    p = dict(_MATERIAL_PROFILES[mat])
    # Resolve relative paths
    p["structure"] = args.get("structure", str(root / p["structure_rel"]))
    p["eam"]       = args.get("eam",       str(root / p["eam_rel"]))
    p["lattice_param"] = float(args.get("lattice_param", p["lattice_param"]))
    p["poisson_ratio"] = float(args.get("poisson_ratio", p["poisson_ratio"]))
    prefix = p["output_prefix"]
    return p


def _make_env(sim_python: str) -> dict:
    """
    Build an environment dict for the simulation subprocess.
    Automatically prepends the conda env's lib/ directory to LD_PRELOAD so that
    the sim Python env's libstdc++.so.6 is used instead of the (possibly older)
    system one.  This fixes CXXABI_1.3.x not found errors transparently.
    """
    env = os.environ.copy()
    py_path = Path(sim_python).resolve()
    # Heuristic: if python lives inside …/envs/<name>/bin/python, its libs are in
    # …/envs/<name>/lib/.  Same logic for a base conda env at …/bin/python.
    candidate_lib = py_path.parent.parent / "lib"
    libstdcxx = candidate_lib / "libstdc++.so.6"
    if libstdcxx.exists():
        existing = env.get("LD_PRELOAD", "")
        parts = [p for p in existing.split(":") if p] if existing else []
        if str(libstdcxx) not in parts:
            parts.insert(0, str(libstdcxx))
        env["LD_PRELOAD"] = ":".join(parts)
        # Also add the lib dir to LD_LIBRARY_PATH for any other .so files
        existing_lp = env.get("LD_LIBRARY_PATH", "")
        lp_parts = [p for p in existing_lp.split(":") if p] if existing_lp else []
        if str(candidate_lib) not in lp_parts:
            lp_parts.insert(0, str(candidate_lib))
        env["LD_LIBRARY_PATH"] = ":".join(lp_parts)
    return env


def _run_sim_script(func_name: str, module: str, defaults: dict, ctx: ToolContext) -> dict:
    """
    Run a simulation function inside the sim_python subprocess.
    Builds a small driver script, executes it, returns the result dict.
    """
    sim_python = ctx.extra.get("sim_python", sys.executable)
    simulon_root = ctx.simulon_root

    driver = textwrap.dedent(f"""
        import sys, json
        sys.path.insert(0, {repr(simulon_root)})
        sys.path.insert(0, {repr(str(Path(simulon_root) / "run_scripts"))})
        import argparse
        from {module} import {func_name}

        args = argparse.Namespace()
        defaults = {repr(defaults)}
        for k, v in defaults.items():
            setattr(args, k, v)

        result = {func_name}(args)
        # Ensure serializable
        out = {{}}
        for k, v in result.items():
            try:
                json.dumps(v)
                out[k] = v
            except Exception:
                out[k] = str(v)
        print("__SIMULON_RESULT__" + json.dumps(out))
    """)

    try:
        proc = subprocess.run(
            [sim_python, "-c", driver],
            capture_output=True,
            text=True,
            timeout=3600,
            cwd=simulon_root,
            env=_make_env(sim_python),
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("Simulation timed out after 1 hour")

    if proc.returncode != 0:
        raise RuntimeError(f"Simulation failed (exit {proc.returncode}):\n{proc.stderr[-2000:]}")

    # Parse result from stdout
    for line in proc.stdout.splitlines():
        if line.startswith("__SIMULON_RESULT__"):
            return json.loads(line[len("__SIMULON_RESULT__"):])

    raise RuntimeError(f"No result marker in output.\nstdout: {proc.stdout[-1000:]}\nstderr: {proc.stderr[-500:]}")


# ------------------------------------------------------------------
# run_tensile
# ------------------------------------------------------------------
def _run_tensile(args: dict, ctx: ToolContext) -> dict:
    root = Path(ctx.simulon_root)
    p = _profile(args, root)
    defaults = dict(
        structure=p["structure"],
        eam=p["eam"],
        output_dir=args.get("output_dir", str(root / f"run_output/{p['output_prefix']}_tensile")),
        orientation=args.get("orientation", "100"),
        temperature=float(args.get("temperature", 300.0)),
        steps=int(args.get("steps", 200)),
        equil_steps=int(args.get("equil_steps", 1000)),
        strain_rate=float(args.get("strain_rate", 0.002)),
        axis=args.get("axis", "x"),
        lateral_mode=args.get("lateral_mode", "stress-free"),
        dt=float(args.get("dt", 0.001)),
        gamma=float(args.get("gamma", 1.0)),
        seed=int(args.get("seed", 2026)),
        smoke=bool(args.get("smoke", False)),
        print_interval=int(args.get("print_interval", 20)),
        traj_interval=int(args.get("traj_interval", 0)),
        replicas=args.get("replicas", None),
        lattice_param=p["lattice_param"],
        box_length=float(args.get("box_length", 16.0)),
        poisson_ratio=p["poisson_ratio"],
        target_lateral_stress_bar=float(args.get("target_lateral_stress_bar", 0.0)),
        equil_target_pressure_bar=float(args.get("equil_target_pressure_bar", 0.0)),
        barostat_tau=float(args.get("barostat_tau", 0.2)),
        barostat_gamma=float(args.get("barostat_gamma", 2.0)),
        barostat_compressibility_bar_inv=float(args.get("barostat_compressibility_bar_inv", 3.2e-7)),
        barostat_pressure_tolerance_bar=float(args.get("barostat_pressure_tolerance_bar", 25.0)),
        max_lateral_box_ratio=float(args.get("max_lateral_box_ratio", 2.0)),
        max_initial_stress_bar=float(args.get("max_initial_stress_bar", 50000.0)),
        abort_temperature_k=float(args.get("abort_temperature_k", 5000.0)),
        abort_axial_stress_bar=float(args.get("abort_axial_stress_bar", 1.0e7)),
    )
    return _run_sim_script(p["tensile_func"], p["tensile_module"], defaults, ctx)


# ------------------------------------------------------------------
# run_crack
# ------------------------------------------------------------------
def _run_crack(args: dict, ctx: ToolContext) -> dict:
    root = Path(ctx.simulon_root)
    p = _profile(args, root)
    defaults = dict(
        structure=p["structure"],
        eam=p["eam"],
        output_dir=args.get("output_dir", str(root / f"run_output/{p['output_prefix']}_crack")),
        orientation=args.get("orientation", "100"),
        temperature=float(args.get("temperature", 300.0)),
        steps=int(args.get("steps", 1000)),
        equil_steps=int(args.get("equil_steps", 200)),
        target_strain=float(args.get("target_strain", 0.02)),
        dt=float(args.get("dt", 0.001)),
        gamma=float(args.get("gamma", 2.0)),
        crack_half_length_A=float(args.get("crack_half_length_A", 8.0)),
        crack_gap_A=float(args.get("crack_gap_A", 1.2)),
        grip_thickness_A=float(args.get("grip_thickness_A", 3.0)),
        vacuum_A=float(args.get("vacuum_A", 24.0)),
        crack_open_threshold_A=float(args.get("crack_open_threshold_A", 1.0)),
        crack_length_bins=int(args.get("crack_length_bins", 160)),
        print_interval=int(args.get("print_interval", 50)),
        traj_interval=int(args.get("traj_interval", 0)),
        replicas=args.get("replicas", None),
        lattice_param=p["lattice_param"],
        box_length=float(args.get("box_length", 16.0)),
        box_lengths=args.get("box_lengths", None),
        opening_rate_A_ps=args.get("opening_rate_A_ps", None),
        seed=int(args.get("seed", 2026)),
        smoke=bool(args.get("smoke", False)),
    )
    return _run_sim_script(p["crack_func"], p["crack_module"], defaults, ctx)


# ------------------------------------------------------------------
# run_indent
# ------------------------------------------------------------------
def _run_indent(args: dict, ctx: ToolContext) -> dict:
    root = Path(ctx.simulon_root)
    p = _profile(args, root)
    defaults = dict(
        structure=p["structure"],
        eam=p["eam"],
        output_dir=args.get("output_dir", str(root / f"run_output/{p['output_prefix']}_indent")),
        orientation=args.get("orientation", "100"),
        temperature=float(args.get("temperature", 300.0)),
        steps=int(args.get("steps", 1000)),
        equil_steps=int(args.get("equil_steps", 500)),
        unload_steps=int(args.get("unload_steps", 1000)),
        hold_steps=int(args.get("hold_steps", 0)),
        hold_depth_A=args.get("hold_depth_A", None),
        target_depth_A=float(args.get("target_depth_A", 2.0)),
        initial_depth_A=float(args.get("initial_depth_A", 0.0)),
        final_unload_depth_A=float(args.get("final_unload_depth_A", 0.0)),
        indenter_radius_A=float(args.get("indenter_radius_A", 8.0)),
        indenter_stiffness=float(args.get("indenter_stiffness", 5.0)),
        dt=float(args.get("dt", 0.001)),
        gamma=float(args.get("gamma", 2.0)),
        vacuum_A=float(args.get("vacuum_A", 24.0)),
        bottom_thickness_A=float(args.get("bottom_thickness_A", 3.0)),
        indent_rate_A_ps=args.get("indent_rate_A_ps", None),
        unload_rate_A_ps=args.get("unload_rate_A_ps", None),
        print_interval=int(args.get("print_interval", 50)),
        traj_interval=int(args.get("traj_interval", 0)),
        replicas=args.get("replicas", None),
        lattice_param=p["lattice_param"],
        box_length=float(args.get("box_length", 16.0)),
        seed=int(args.get("seed", 2026)),
        smoke=bool(args.get("smoke", False)),
    )
    return _run_sim_script(p["indent_func"], p["indent_module"], defaults, ctx)


# ------------------------------------------------------------------ #
# verify_simulation                                                    #
# ------------------------------------------------------------------ #
def _verify_simulation(args: dict, ctx: ToolContext) -> dict:
    sim_python = ctx.extra.get("sim_python", sys.executable)
    simulon_root = ctx.simulon_root
    workflow = args.get("workflow", "")
    run_dir = args.get("run_dir", "")
    extra_kwargs = {k: v for k, v in args.items() if k not in ("workflow", "run_dir")}

    driver = textwrap.dedent(f"""
        import sys, json
        sys.path.insert(0, {repr(simulon_root)})
        from simulation_agent.verifiers import verify_run
        result = verify_run({repr(workflow)}, {repr(run_dir)}, **{repr(extra_kwargs)})
        print("__SIMULON_RESULT__" + json.dumps(result.to_dict(), default=str))
    """)

    proc = subprocess.run(
        [sim_python, "-c", driver],
        capture_output=True, text=True, timeout=120, cwd=simulon_root,
        env=_make_env(sim_python),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Verifier failed:\n{proc.stderr[-1000:]}")
    for line in proc.stdout.splitlines():
        if line.startswith("__SIMULON_RESULT__"):
            return json.loads(line[len("__SIMULON_RESULT__"):])
    raise RuntimeError(f"No verifier result.\nstdout: {proc.stdout[-500:]}")


# ------------------------------------------------------------------ #
# Registry builder                                                     #
# ------------------------------------------------------------------ #
def build_simulation_tools(registry: ToolRegistry) -> None:
    _materials = list(_MATERIAL_PROFILES.keys())

    registry.register(ToolSpec(
        name="run_tensile",
        description=(
            "Run a uniaxial tensile MD simulation. "
            "Supports W (EAM), ODS-W (MACE MLP), and W-Re alloy. "
            "Returns stress-strain CSV, summary JSON, and plot. "
            "Use smoke=true for a fast sanity-check run."
        ),
        parameters={
            "type": "object",
            "properties": {
                "material": {"type": "string", "enum": _materials, "default": "W",
                             "description": "Target material system"},
                "orientation": {"type": "string", "enum": ["100", "110", "111", "custom"], "default": "100"},
                "temperature": {"type": "number", "description": "Temperature in K", "default": 300},
                "steps": {"type": "integer", "default": 200},
                "equil_steps": {"type": "integer", "default": 1000},
                "strain_rate": {"type": "number", "default": 0.002},
                "axis": {"type": "string", "enum": ["x", "y", "z"], "default": "x"},
                "lateral_mode": {"type": "string", "enum": ["stress-free", "fixed", "poisson"], "default": "stress-free"},
                "smoke": {"type": "boolean", "description": "Fast smoke-test mode", "default": False},
                "output_dir": {"type": "string"},
                "structure": {"type": "string", "description": "Override structure file path (.xyz)"},
                "eam": {"type": "string", "description": "Override potential file path (.eam.fs or .model)"},
                "lattice_param": {"type": "number", "description": "Override lattice parameter in Angstroms"},
                "poisson_ratio": {"type": "number", "description": "Override Poisson ratio"},
            },
            "required": [],
        },
        handler=_run_tensile,
        risk_level=RiskLevel.MEDIUM,
    ))

    registry.register(ToolSpec(
        name="run_crack",
        description=(
            "Run a crack propagation MD simulation. "
            "Supports W, ODS-W, and W-Re alloy. "
            "Returns crack_response CSV, summary JSON, classification label, and snapshots."
        ),
        parameters={
            "type": "object",
            "properties": {
                "material": {"type": "string", "enum": _materials, "default": "W"},
                "orientation": {"type": "string", "enum": ["100", "110", "111", "custom"], "default": "100"},
                "temperature": {"type": "number", "default": 300},
                "steps": {"type": "integer", "default": 1000},
                "equil_steps": {"type": "integer", "default": 200},
                "target_strain": {"type": "number", "default": 0.02},
                "crack_half_length_A": {"type": "number", "default": 8.0},
                "smoke": {"type": "boolean", "default": False},
                "output_dir": {"type": "string"},
                "structure": {"type": "string", "description": "Override structure file path (.xyz)"},
                "eam": {"type": "string", "description": "Override potential file path"},
                "lattice_param": {"type": "number"},
            },
            "required": [],
        },
        handler=_run_crack,
        risk_level=RiskLevel.MEDIUM,
    ))

    registry.register(ToolSpec(
        name="run_indent",
        description=(
            "Run a nanoindentation MD simulation. "
            "Supports W, ODS-W, and W-Re alloy. "
            "Returns load-depth CSV, summary JSON with hardness and pop-in data."
        ),
        parameters={
            "type": "object",
            "properties": {
                "material": {"type": "string", "enum": _materials, "default": "W"},
                "orientation": {"type": "string", "enum": ["100", "110", "111", "custom"], "default": "100"},
                "temperature": {"type": "number", "default": 300},
                "steps": {"type": "integer", "default": 1000},
                "equil_steps": {"type": "integer", "default": 500},
                "unload_steps": {"type": "integer", "default": 1000},
                "target_depth_A": {"type": "number", "default": 2.0},
                "indenter_radius_A": {"type": "number", "default": 8.0},
                "smoke": {"type": "boolean", "default": False},
                "output_dir": {"type": "string"},
                "structure": {"type": "string", "description": "Override structure file path (.xyz)"},
                "eam": {"type": "string", "description": "Override potential file path"},
                "lattice_param": {"type": "number"},
            },
            "required": [],
        },
        handler=_run_indent,
        risk_level=RiskLevel.MEDIUM,
    ))

    registry.register(ToolSpec(
        name="verify_simulation",
        description=(
            "Verify the results of a completed simulation. "
            "Checks data integrity, physics validity, and artifact existence. "
            "workflow: 'tensile' | 'crack' | 'indent' | 'dbtt'."
        ),
        parameters={
            "type": "object",
            "properties": {
                "workflow": {"type": "string", "enum": ["tensile", "crack", "indent", "dbtt"]},
                "run_dir": {"type": "string", "description": "Path to the simulation output directory"},
                "target_strain": {"type": "number"},
                "max_temperature_k": {"type": "number", "default": 5000},
            },
            "required": ["workflow", "run_dir"],
        },
        handler=_verify_simulation,
        risk_level=RiskLevel.LOW,
    ))
