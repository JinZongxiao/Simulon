from __future__ import annotations

from pathlib import Path
from typing import Any

from simulation_agent.verifiers.common import finite, floats, read_csv_rows, read_json
from simulation_agent.verifiers.schemas import VerifierResult, artifact, check, passed_from_checks, severity_from_checks


def _classification_counts(rows: list[dict[str, str]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        cls = row.get("classification") or row.get("mechanism_classification") or "unknown"
        counts[cls] = counts.get(cls, 0) + 1
    return counts


def _has_probability_crossing(prob_rows: list[dict[str, str]]) -> bool:
    probs = floats(prob_rows, "p_brittle")
    probs = [p for p in probs if p == p]
    if len(probs) < 2:
        return False
    return min(probs) <= 0.5 <= max(probs)


def verify_dbtt(run_dir: str | Path, require_probability: bool = True) -> VerifierResult:
    run_dir = Path(run_dir)
    summary_csv = run_dir / "dbtt_summary.csv"
    summary_json = run_dir / "dbtt_summary.json"
    probability_csv = run_dir / "dbtt_probability.csv"
    probability_png = run_dir / "dbtt_probability.png"
    mechanism_png = run_dir / "dbtt_mechanism_summary.png"

    rows = read_csv_rows(summary_csv)
    prob_rows = read_csv_rows(probability_csv)
    summary = read_json(summary_json)

    temps = floats(rows, "temperature_k")
    cmods = floats(rows, "max_CMOD_A")
    extensions = floats(rows, "crack_extension_A")
    drops = floats(rows, "stress_drop_ratio")
    counts = _classification_counts(rows)
    valid_mechanism_count = sum(counts.get(k, 0) for k in ("brittle", "transition", "ductile"))
    has_brittle = counts.get("brittle", 0) > 0
    has_ductile_or_transition = counts.get("ductile", 0) > 0 or counts.get("transition", 0) > 0
    crossing = _has_probability_crossing(prob_rows)
    candidate = summary.get("dbtt_candidate_temperature_k") or summary.get("probability_dbtt_candidate_temperature_k")
    physics_status = summary.get("dbtt_status") or summary.get("probability_dbtt_status")

    checks = [
        check("summary_csv_exists", summary_csv.exists(), "dbtt_summary.csv exists", str(summary_csv)),
        check("summary_json_exists", summary_json.exists(), "dbtt_summary.json exists", str(summary_json)),
        check("has_temperature_rows", bool(rows), "DBTT summary contains temperature rows", len(rows)),
        check("temperature_finite", finite(temps), "temperature values are finite"),
        check("response_metrics_finite", finite(cmods) and finite(extensions) and finite(drops), "CMOD, crack extension, and stress-drop metrics are finite"),
        check("mechanism_classifications_present", valid_mechanism_count > 0, "at least one valid brittle/transition/ductile mechanism classification exists", valid_mechanism_count, severity="warning"),
        check("mechanism_contrast", has_brittle and has_ductile_or_transition, "low/high temperature mechanism contrast exists", counts, severity="warning"),
        check("mechanism_plot_exists", mechanism_png.exists(), "DBTT mechanism plot exists", str(mechanism_png)),
    ]
    if require_probability:
        checks.extend([
            check("probability_csv_exists", probability_csv.exists(), "dbtt_probability.csv exists", str(probability_csv)),
            check("probability_plot_exists", probability_png.exists(), "dbtt_probability.png exists", str(probability_png)),
            check("p_brittle_crossing", crossing, "P_brittle crosses about 0.5", [row.get("p_brittle") for row in prob_rows], 0.5, severity="warning"),
        ])
    if candidate is None:
        checks.append(check("dbtt_candidate_identified", False, "DBTT candidate is not identified; do not report a transition temperature", physics_status, severity="warning"))

    severity = severity_from_checks(checks)
    passed = passed_from_checks(checks)
    recommendations: list[str] = []
    if not crossing:
        recommendations.append("Do not claim a DBTT temperature unless P_brittle crosses about 0.5 or another explicit mechanism transition is shown.")
    if not has_ductile_or_transition:
        recommendations.append("Add higher-temperature or longer crack-tip plasticity cases; current rows do not show a ductile/transition branch.")
    if valid_mechanism_count < len(rows):
        recommendations.append("Treat opening_only/no_crack_growth/unresolved rows as protocol diagnostics, not DBTT probability samples.")

    metrics: dict[str, Any] = {
        "n_temperature_rows": len(rows),
        "classification_counts": counts,
        "valid_mechanism_count": valid_mechanism_count,
        "p_brittle_crossing": crossing,
        "dbtt_candidate_temperature_k": candidate,
        "dbtt_status": physics_status,
        "max_cmod_A": max(cmods) if cmods else None,
        "max_crack_extension_A": max(extensions) if extensions else None,
        "max_stress_drop_ratio": max(drops) if drops else None,
    }
    return VerifierResult(
        workflow="dbtt",
        passed=passed,
        severity=severity,
        summary="DBTT verification passed." if passed and severity == "pass" else "DBTT verification found missing physics evidence or warnings.",
        checks=checks,
        metrics=metrics,
        artifacts=[
            artifact("dbtt_summary_csv", summary_csv, "csv"),
            artifact("dbtt_summary_json", summary_json, "json"),
            artifact("dbtt_probability_csv", probability_csv, "csv"),
            artifact("dbtt_probability_plot", probability_png, "plot"),
            artifact("dbtt_mechanism_plot", mechanism_png, "plot"),
        ],
        recommendations=recommendations,
    )
