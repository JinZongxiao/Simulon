from __future__ import annotations

from pathlib import Path
from typing import Any

from simulation_agent.verifiers.common import finite, floats, monotonic_non_decreasing, read_csv_rows, read_json
from simulation_agent.verifiers.schemas import VerifierResult, artifact, check, passed_from_checks, severity_from_checks


_VALID_CLASSIFICATIONS = {"brittle", "ductile", "opening_only", "no_crack_growth", "transition", "unresolved", "invalid"}


def verify_crack(run_dir: str | Path, max_temperature_k: float = 5000.0) -> VerifierResult:
    run_dir = Path(run_dir)
    csv_path = run_dir / "crack_response.csv"
    summary_path = run_dir / "summary.json"
    plot_path = run_dir / "crack_response.png"
    initial_snapshot = run_dir / "snapshots" / "initial.xyz"
    final_snapshot = run_dir / "snapshots" / "final.xyz"
    rows = read_csv_rows(csv_path)
    summary = read_json(summary_path)

    strains = floats(rows, "applied_strain")
    cmods = floats(rows, "cmod_A")
    stresses = floats(rows, "stress_bar")
    crack_lengths = floats(rows, "crack_length_A")
    temps = floats(rows, "temperature_k")
    max_temp = max(temps) if temps else None
    classification = summary.get("classification")

    checks = [
        check("csv_exists", csv_path.exists(), "crack_response.csv exists", str(csv_path)),
        check("summary_exists", summary_path.exists(), "summary.json exists", str(summary_path)),
        check("has_rows", bool(rows), "crack_response.csv contains data rows", len(rows)),
        check("strain_monotonic", monotonic_non_decreasing(strains), "applied strain is monotonic non-decreasing", max(strains) if strains else None),
        check("cmod_finite", finite(cmods), "CMOD values are finite"),
        check("stress_finite", finite(stresses), "stress values are finite"),
        check("temperature_finite", finite(temps), "temperature values are finite"),
        check("temperature_reasonable", max_temp is not None and max_temp <= max_temperature_k, "temperature stays below configured threshold", max_temp, max_temperature_k),
        check("positive_opening", bool(cmods) and max(cmods) > 0.0, "crack mouth opening displacement becomes positive", max(cmods) if cmods else None),
        check("positive_opening_stress", bool(stresses) and max(stresses) > 0.0, "opening stress is positive in tension-positive convention", max(stresses) if stresses else None),
        check("positive_crack_length", bool(crack_lengths) and max(crack_lengths) > 0.0, "estimated crack length is positive", max(crack_lengths) if crack_lengths else None),
        check("point_count_match", bool(summary) and summary.get("n_points") == len(rows), "summary n_points matches CSV rows", summary.get("n_points"), len(rows)),
        check("stress_sign_convention", summary.get("stress_sign_convention") == "stress_bar is tension-positive", "stress sign convention is tension-positive", summary.get("stress_sign_convention")),
        check("classification_present", classification in _VALID_CLASSIFICATIONS, "crack response classification is present and recognized", classification),
        check("response_acceptance_present", "crack_response_acceptance_pass" in summary, "summary reports crack response acceptance", summary.get("crack_response_acceptance_pass")),
        check("physics_acceptance_present", "physics_acceptance_pass" in summary, "summary reports physics acceptance", summary.get("physics_acceptance_pass")),
        check("plot_exists", plot_path.exists(), "crack response plot exists", str(plot_path)),
        check("initial_snapshot_exists", initial_snapshot.exists(), "initial crack snapshot exists", str(initial_snapshot)),
        check("final_snapshot_exists", final_snapshot.exists(), "final crack snapshot exists", str(final_snapshot)),
    ]
    if summary.get("crack_response_acceptance_pass") is False:
        checks.append(check("crack_response_acceptance", False, "crack response did not pass acceptance", summary.get("classification"), severity="warning"))
    if summary.get("classification") == "opening_only":
        checks.append(check("propagation_detected", False, "run appears to show crack opening only, not propagation", summary.get("classification"), severity="warning"))
    if summary.get("plasticity_indicator_available") is False:
        checks.append(check("plasticity_indicator_available", False, "plasticity/blunting proxy is unavailable, so blunting conclusions are limited", False, severity="warning"))

    severity = severity_from_checks(checks)
    passed = passed_from_checks(checks)
    recommendations: list[str] = []
    if classification in {"opening_only", "no_crack_growth", "unresolved", "invalid"}:
        recommendations.append("Do not claim crack propagation unless classification and crack extension metrics support it.")
    if summary.get("plasticity_indicator_available") is False:
        recommendations.append("Enable trajectory/snapshot analysis or add a plasticity proxy before making blunting conclusions.")
    metrics: dict[str, Any] = {
        "n_points": len(rows),
        "classification": classification,
        "mechanism_classification": summary.get("mechanism_classification"),
        "max_cmod_A": summary.get("max_cmod_A"),
        "max_crack_extension_A": summary.get("max_crack_extension_A"),
        "stress_drop_ratio": summary.get("stress_drop_ratio"),
        "physics_acceptance_pass": summary.get("physics_acceptance_pass"),
        "crack_response_acceptance_pass": summary.get("crack_response_acceptance_pass"),
        "max_temperature_k": max_temp,
    }
    return VerifierResult(
        workflow="crack",
        passed=passed,
        severity=severity,
        summary="Crack verification passed." if passed and severity == "pass" else "Crack verification found issues or warnings.",
        checks=checks,
        metrics=metrics,
        artifacts=[
            artifact("crack_response_csv", csv_path, "csv"),
            artifact("summary", summary_path, "json"),
            artifact("crack_response_plot", plot_path, "plot"),
            artifact("initial_snapshot", initial_snapshot, "snapshot"),
            artifact("final_snapshot", final_snapshot, "snapshot"),
        ],
        recommendations=recommendations,
    )
