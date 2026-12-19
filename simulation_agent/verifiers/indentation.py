from __future__ import annotations

from pathlib import Path
from typing import Any

from simulation_agent.verifiers.common import finite, floats, ints, monotonic_non_decreasing, monotonic_non_increasing, read_csv_rows, read_json
from simulation_agent.verifiers.schemas import VerifierResult, artifact, check, passed_from_checks, severity_from_checks


REQUIRED_LOG_FIELDS = {"step", "time_ps", "phase", "depth_A", "load_nN", "indenter_z", "temp", "pot", "kin", "total"}
REQUIRED_SUMMARY_FIELDS = {
    "max_depth_A",
    "max_load_nN",
    "residual_depth_A",
    "unloading_stiffness_nN_per_A",
    "work_loading",
    "work_unloading",
    "plastic_work_fraction",
    "contact_area_A2",
    "hardness_GPa",
    "hardness_method",
    "pop_in_detected",
    "pop_in_depth_A",
    "pop_in_load_nN",
    "max_temperature_K",
    "no_nan",
    "output_dir",
    "report",
}


def verify_indentation(run_dir: str | Path, max_temperature_k: float = 5000.0) -> VerifierResult:
    run_dir = Path(run_dir)
    csv_path = run_dir / "nanoindent_log.csv"
    legacy_csv_path = run_dir / "load_depth.csv"
    summary_path = run_dir / "summary.json"
    report_path = run_dir / "report.md"
    plot_path = run_dir / "load_depth.png"
    popin_plot_path = run_dir / "load_depth_with_popin.png"
    trajectory_path = run_dir / "trajectory.xyz"
    initial_snapshot = run_dir / "snapshots" / "initial.xyz"
    final_snapshot = run_dir / "snapshots" / "final.xyz"
    initial_snapshot_png = run_dir / "snapshots_png" / "initial.png"
    final_snapshot_png = run_dir / "snapshots_png" / "final.png"

    rows = read_csv_rows(csv_path)
    summary = read_json(summary_path)
    headers = set(rows[0].keys()) if rows else set()
    phases = {row.get("phase", "") for row in rows}
    loading_rows = [row for row in rows if row.get("phase") == "loading"]
    unloading_rows = [row for row in rows if row.get("phase") == "unloading"]
    loads = floats(rows, "load_nN")
    temps = floats(rows, "temp")
    contacts = ints(rows, "contact_atoms") if rows and "contact_atoms" in rows[0] else []
    loading_depths = floats(loading_rows, "depth_A")
    unloading_depths = floats(unloading_rows, "depth_A")
    unloading_loads = floats(unloading_rows, "load_nN")
    max_temp = max(temps) if temps else None

    checks = [
        check("csv_exists", csv_path.exists(), "nanoindent_log.csv exists", str(csv_path)),
        check("summary_exists", summary_path.exists(), "summary.json exists", str(summary_path)),
        check("has_rows", bool(rows), "nanoindent_log.csv contains data rows", len(rows)),
        check("required_log_fields", REQUIRED_LOG_FIELDS.issubset(headers), "nanoindent log contains required columns", sorted(REQUIRED_LOG_FIELDS - headers)),
        check("required_summary_fields", REQUIRED_SUMMARY_FIELDS.issubset(summary.keys()), "summary contains required fields", sorted(REQUIRED_SUMMARY_FIELDS - set(summary.keys()))),
        check("loading_phase", "loading" in phases, "loading phase exists", sorted(phases)),
        check("unloading_phase", "unloading" in phases, "unloading phase exists", sorted(phases)),
        check("loading_depth_increases", monotonic_non_decreasing(loading_depths), "loading depth increases", loading_depths[-1] if loading_depths else None),
        check("unloading_depth_decreases", monotonic_non_increasing(unloading_depths), "unloading depth decreases", unloading_depths[-1] if unloading_depths else None),
        check("unloading_load_decreases", bool(unloading_loads) and unloading_loads[-1] <= unloading_loads[0], "unloading load decreases", {"first": unloading_loads[0], "last": unloading_loads[-1]} if unloading_loads else None),
        check("load_finite", finite(loads), "load values are finite"),
        check("temperature_finite", finite(temps), "temperature values are finite"),
        check("temperature_reasonable", max_temp is not None and max_temp <= max_temperature_k, "temperature stays below configured threshold", max_temp, max_temperature_k),
        check("positive_load", bool(loads) and max(loads) > 0.0, "load becomes positive", max(loads) if loads else None),
        check("indenter_contacts_sample", bool(contacts) and max(contacts) > 0, "indenter contacts the sample", max(contacts) if contacts else None),
        check("summary_no_nan", summary.get("no_nan") is True, "summary reports no_nan true", summary.get("no_nan")),
        check("loading_trend", summary.get("loading_trend_pass") is True, "summary loading trend passes", summary.get("loading_trend_pass")),
        check("unloading_trend", summary.get("unloading_trend_pass") is True, "summary unloading trend passes", summary.get("unloading_trend_pass")),
        check("point_count_match", bool(summary) and summary.get("n_points") == len(rows), "summary n_points matches CSV rows", summary.get("n_points"), len(rows)),
        check("hardness_method", summary.get("hardness_method") == "geometric_spherical_contact_area", "hardness uses geometric spherical contact area", summary.get("hardness_method")),
        check("positive_contact_area", float(summary.get("contact_area_A2") or 0.0) > 0.0, "contact area is positive", summary.get("contact_area_A2")),
        check("positive_hardness", float(summary.get("hardness_GPa") or 0.0) > 0.0, "hardness is positive", summary.get("hardness_GPa")),
        check("legacy_csv_exists", legacy_csv_path.exists(), "legacy load_depth.csv exists", str(legacy_csv_path)),
        check("plot_exists", plot_path.exists(), "load-depth plot exists", str(plot_path)),
        check("popin_plot_exists", popin_plot_path.exists(), "pop-in plot exists", str(popin_plot_path)),
        check("report_exists", report_path.exists(), "indentation report exists", str(report_path)),
        check("trajectory_exists", trajectory_path.exists(), "trajectory exists", str(trajectory_path)),
        check("initial_snapshot_exists", initial_snapshot.exists(), "initial snapshot exists", str(initial_snapshot)),
        check("final_snapshot_exists", final_snapshot.exists(), "final snapshot exists", str(final_snapshot)),
        check("initial_snapshot_png_exists", initial_snapshot_png.exists(), "initial snapshot PNG exists", str(initial_snapshot_png)),
        check("final_snapshot_png_exists", final_snapshot_png.exists(), "final snapshot PNG exists", str(final_snapshot_png)),
    ]
    if summary.get("plasticity_indicator_available") is False:
        checks.append(check("plasticity_indicator_available", False, "plasticity indicator is unavailable, so plasticity conclusions are limited", False, severity="warning"))
    if max(contacts or [0]) < 30:
        checks.append(check("contact_atom_count", False, "contact atom count is low; hardness may be noisy", max(contacts or [0]), 30, severity="warning"))

    severity = severity_from_checks(checks)
    passed = passed_from_checks(checks)
    recommendations: list[str] = []
    if max(contacts or [0]) <= 0:
        recommendations.append("Increase target depth or check indenter placement because the indenter did not contact the sample.")
    if summary.get("plasticity_indicator_available") is False:
        recommendations.append("Do not claim plastic deformation mechanisms without a plasticity proxy or structural analysis.")
    metrics: dict[str, Any] = {
        "n_points": len(rows),
        "max_depth_A": summary.get("max_depth_A"),
        "max_load_nN": summary.get("max_load_nN"),
        "max_contact_atoms": max(contacts or [0]),
        "hardness_GPa": summary.get("hardness_GPa"),
        "has_unloading": summary.get("has_unloading"),
        "loading_trend_pass": summary.get("loading_trend_pass"),
        "unloading_trend_pass": summary.get("unloading_trend_pass"),
        "max_temperature_K": max_temp,
    }
    return VerifierResult(
        workflow="nanoindentation",
        passed=passed,
        severity=severity,
        summary="Nanoindentation verification passed." if passed and severity == "pass" else "Nanoindentation verification found issues or warnings.",
        checks=checks,
        metrics=metrics,
        artifacts=[
            artifact("nanoindent_log_csv", csv_path, "csv"),
            artifact("load_depth_csv", legacy_csv_path, "csv"),
            artifact("summary", summary_path, "json"),
            artifact("report", report_path, "report"),
            artifact("load_depth_plot", plot_path, "plot"),
            artifact("popin_plot", popin_plot_path, "plot"),
            artifact("trajectory", trajectory_path, "trajectory"),
            artifact("initial_snapshot", initial_snapshot, "snapshot"),
            artifact("final_snapshot", final_snapshot, "snapshot"),
        ],
        recommendations=recommendations,
    )
