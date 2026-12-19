from __future__ import annotations

from pathlib import Path
from typing import Any

from simulation_agent.verifiers.common import finite, floats, monotonic_non_decreasing, read_csv_rows, read_json
from simulation_agent.verifiers.schemas import VerifierResult, artifact, check, passed_from_checks, severity_from_checks


def verify_tensile(run_dir: str | Path, target_strain: float | None = None, max_temperature_k: float = 5000.0) -> VerifierResult:
    run_dir = Path(run_dir)
    csv_path = run_dir / "stress_strain.csv"
    summary_path = run_dir / "summary.json"
    report_path = run_dir / "report.md"
    plot_path = run_dir / "stress_strain.png"
    lateral_plot_path = run_dir / "lateral_stress.png"
    rows = read_csv_rows(csv_path)
    summary = read_json(summary_path)

    strains = floats(rows, "strain")
    stresses = floats(rows, "stress_xx_bar")
    tensions = floats(rows, "tension_xx_bar")
    temps = floats(rows, "temperature_k")
    actual_max_strain = max(strains) if strains else None
    actual_max_temp = max(temps) if temps else None
    min_target = target_strain if target_strain is not None else None

    checks = [
        check("csv_exists", csv_path.exists(), "stress_strain.csv exists", str(csv_path)),
        check("summary_exists", summary_path.exists(), "summary.json exists", str(summary_path)),
        check("has_rows", bool(rows), "stress_strain.csv contains data rows", len(rows)),
        check("strain_monotonic", monotonic_non_decreasing(strains), "strain is monotonic non-decreasing", actual_max_strain),
        check("stress_finite", finite(stresses), "stress_xx_bar values are finite"),
        check("tension_finite", finite(tensions), "tension_xx_bar values are finite"),
        check("temperature_finite", finite(temps), "temperature values are finite"),
        check("temperature_reasonable", actual_max_temp is not None and actual_max_temp <= max_temperature_k, "temperature stays below the configured safety threshold", actual_max_temp, max_temperature_k),
        check("tension_positive_convention", bool(tensions and stresses) and all(abs(t + s) < 1.0e-4 for t, s in zip(tensions, stresses)), "tension_xx_bar is tensile-positive relative to native stress_xx_bar"),
        check("nonzero_stress", bool(stresses) and max(abs(s) for s in stresses) > 0.0, "stress is not identically zero"),
        check("point_count_match", bool(summary) and summary.get("n_points") == len(rows), "summary n_points matches CSV rows", summary.get("n_points"), len(rows)),
        check("recommended_plot_column", summary.get("recommended_plot_column") == "tension_xx_bar", "summary recommends tension-positive plotting column", summary.get("recommended_plot_column")),
        check("plot_exists", plot_path.exists(), "stress-strain plot exists", str(plot_path)),
        check("lateral_plot_exists", lateral_plot_path.exists(), "lateral stress diagnostic plot exists", str(lateral_plot_path)),
        check("report_exists", report_path.exists(), "tensile report exists", str(report_path)),
    ]
    if min_target is not None:
        checks.append(check("target_strain_reached", actual_max_strain is not None and actual_max_strain >= min_target, "final strain reaches requested target", actual_max_strain, min_target))
    if tensions:
        checks.append(check("positive_axial_response", tensions[-1] >= tensions[0], "axial tensile response does not decrease over the run", {"initial": tensions[0], "final": tensions[-1]}, severity="warning"))

    severity = severity_from_checks(checks)
    passed = passed_from_checks(checks)
    recommendations: list[str] = []
    if severity != "pass":
        recommendations.append("Inspect stress_strain.csv, temperature history, and use tension_xx_bar for tensile-positive analysis.")
    if any(check_item.name == "temperature_reasonable" and not check_item.passed for check_item in checks):
        recommendations.append("Reduce timestep/strain rate or improve equilibration if temperature is unstable.")
    metrics: dict[str, Any] = {
        "n_points": len(rows),
        "strain_max": actual_max_strain,
        "stress_max_bar": summary.get("stress_max_bar"),
        "final_stress_bar": summary.get("final_stress_bar"),
        "max_temperature_k": actual_max_temp,
        "recommended_plot_column": summary.get("recommended_plot_column"),
    }
    return VerifierResult(
        workflow="tensile",
        passed=passed,
        severity=severity,
        summary="Tensile verification passed." if passed and severity == "pass" else "Tensile verification found issues or warnings.",
        checks=checks,
        metrics=metrics,
        artifacts=[
            artifact("stress_strain_csv", csv_path, "csv"),
            artifact("summary", summary_path, "json"),
            artifact("report", report_path, "report"),
            artifact("stress_strain_plot", plot_path, "plot"),
            artifact("lateral_stress_plot", lateral_plot_path, "plot"),
        ],
        recommendations=recommendations,
    )
