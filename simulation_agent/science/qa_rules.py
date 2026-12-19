"""Domain-level scientific QA rules.

These rules deliberately live outside the agent core.  Simulon Agent remains a
generic research agent; this module is a loaded scientific knowledge pack for
MD/DFT/MLP simulation work.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScienceRuleSet:
    domain: str
    purpose: str
    must_check: tuple[str, ...]
    invalid_claims: tuple[str, ...]
    recommended_artifacts: tuple[str, ...]

    def render(self) -> str:
        lines = [f"Domain: {self.domain}", f"Purpose: {self.purpose}", "Must check:"]
        lines.extend(f"- {item}" for item in self.must_check)
        lines.append("Invalid claims:")
        lines.extend(f"- {item}" for item in self.invalid_claims)
        lines.append("Recommended artifacts:")
        lines.extend(f"- {item}" for item in self.recommended_artifacts)
        return "\n".join(lines)


SCIENCE_RULES: dict[str, ScienceRuleSet] = {
    "md_general": ScienceRuleSet(
        domain="md_general",
        purpose="Decide whether an atomistic MD run is physically usable, not merely completed.",
        must_check=(
            "Finite energy, force, stress, temperature, and box histories.",
            "Time step and thermostat/barostat parameters are consistent with the ensemble.",
            "Boundary conditions match the intended physical problem.",
            "Potential model is valid for the chemical species and local environments.",
            "Trajectory or snapshots exist when mechanism claims are made.",
        ),
        invalid_claims=(
            "Do not claim a mechanism from a CSV alone if trajectory evidence is absent.",
            "Do not treat a completed run as physically valid when temperature, stress, or box length explodes.",
            "Do not mix tensile-positive and native virial stress conventions.",
        ),
        recommended_artifacts=("summary.json", "primary CSV", "trajectory.xyz", "snapshots", "report.md"),
    ),
    "w_tensile": ScienceRuleSet(
        domain="w_tensile",
        purpose="Validate pure-W or W-alloy tensile stress-strain response.",
        must_check=(
            "Use tension_xx_bar as the displayed axial stress.",
            "Use sigma_yy and sigma_zz as lateral relaxation diagnostics, not as the main curve.",
            "Check temperature stability, monotonic strain, and lateral box evolution.",
            "For production claims, compare against a matched LAMMPS baseline or prior validated Simulon baseline.",
        ),
        invalid_claims=(
            "Do not call sigma_xx native sign convention a tensile curve unless converted to tension-positive stress.",
            "Do not infer fracture/yield from a tiny elastic-strain smoke test.",
        ),
        recommended_artifacts=("stress_strain.csv", "stress_strain.png", "lateral_stress.png", "summary.json", "report.md"),
    ),
    "w_dbtt": ScienceRuleSet(
        domain="w_dbtt",
        purpose="Decide whether a crack scan supports a real DBTT-like transition.",
        must_check=(
            "Use multi-temperature and multi-seed statistics.",
            "Separate crack opening, significant propagation, workflow completion, and DBTT physics.",
            "Use crack_extension, CMOD, stress_drop_ratio, peak location, snapshots, and plasticity proxy together.",
            "Compute P_brittle(T) only from valid brittle/transition/ductile classifications.",
            "A DBTT candidate requires P_brittle crossing about 0.5 or another explicit mechanism transition.",
        ),
        invalid_claims=(
            "Do not call the first temperature that passes opening acceptance a DBTT.",
            "Do not classify opening_only as brittle.",
            "Do not claim ductile transition without a plasticity/blunting proxy or visual mechanism evidence.",
            "Do not use no_crack_growth/unresolved/invalid rows in the P_brittle denominator.",
        ),
        recommended_artifacts=(
            "dbtt_summary.csv",
            "dbtt_summary.json",
            "dbtt_probability.csv",
            "dbtt_probability.png",
            "dbtt_mechanism_summary.png",
            "per-run snapshots",
        ),
    ),
    "nanoindentation": ScienceRuleSet(
        domain="nanoindentation",
        purpose="Validate nanoindentation loading-hold-unloading response.",
        must_check=(
            "Load should generally increase during loading and decrease during unloading.",
            "Residual depth, unloading stiffness, plastic work fraction, and contact atom count must be reported.",
            "Hardness from spherical geometry is an estimate and must not be overinterpreted.",
            "A physical production baseline needs sufficient depth and contact atoms, not only smoke-test contact.",
        ),
        invalid_claims=(
            "Do not use a 60-step smoke test hardness as a material hardness.",
            "Do not claim pop-in unless load drop or stiffness-drop criteria are recorded.",
        ),
        recommended_artifacts=("nanoindent_log.csv", "load_depth.png", "load_depth_with_popin.png", "summary.json", "report.md"),
    ),
    "qe_dataset": ScienceRuleSet(
        domain="qe_dataset",
        purpose="Judge whether QE labels are usable for MLP training.",
        must_check=(
            "JOB DONE alone is insufficient; require parsed energy, forces, stress where stress is expected, cell, species, and positions.",
            "Record pseudopotential versions, cutoff, k-points, smearing, convergence thresholds, and QE version.",
            "For non-periodic or vacuum cutouts, stress should be optional or down-weighted.",
            "Dataset coverage must include clean core, defects, interface mechanics, thermal/rattled structures, and challenge guards.",
        ),
        invalid_claims=(
            "Do not call a task label-ready when dft_label.json is missing or label_ready=false.",
            "Do not train stress on artificial free-boundary local cutouts as if they were periodic bulk cells.",
        ),
        recommended_artifacts=("metadata.csv", "qe_batch_summary.csv", "dft_label_audit.csv", "closed_loop_report.md", "dft_label.json"),
    ),
    "mace_training": ScienceRuleSet(
        domain="mace_training",
        purpose="Judge whether an ODS-W teacher/student MLP is scientifically useful.",
        must_check=(
            "Report RMSE by data layer: clean_core, physical_defect, interface_mechanics, repulsion_guard, challenge.",
            "Separate clean-core overfit sanity, physical/interface teacher training, and challenge evaluation.",
            "Use MD stability tests before production MD claims.",
            "Treat huge test RMSE as a split/provenance/bad-structure issue until checked, not automatically as model failure.",
        ),
        invalid_claims=(
            "Do not delete hard defect/interface/high-force data just to improve total RMSE.",
            "Do not use one all-fit total RMSE to hide layer-specific failure.",
            "Do not claim production readiness without short MD stability evidence.",
        ),
        recommended_artifacts=("mace_train_stdout.log", "training_metrics.png", "layered_eval.csv", "md_stability_summary.json", "failure_plots"),
    ),
    "odsw_builder": ScienceRuleSet(
        domain="odsw_builder",
        purpose="Validate ODS-W geometry construction before MD or DFT labeling.",
        must_check=(
            "ODS-W mechanics parent should be W matrix plus dispersed oxide particles or clusters.",
            "Planar interface cells are local interface seeds, not the full ODS-W mechanics model.",
            "Check composition, particle count, radii, volume fraction, minimum particle distance, boundary clearance, and overlap.",
            "For DFT local environment cells, reconstruct physically meaningful periodic/quasi-periodic cells rather than raw crop boxes.",
        ),
        invalid_claims=(
            "Do not present a single planar oxide slab as the main ODS-W composite model.",
            "Do not directly run QE on tens-of-thousands-atom multi-particle boxes.",
        ),
        recommended_artifacts=("structure.xyz", "summary.json", "preview.png", "metadata.csv", "report.md"),
    ),
}


_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("w_dbtt", ("dbtt", "brittle", "ductile", "裂纹转变", "韧脆", "脆韧", "p_brittle")),
    ("mace_training", ("mace", "teacher", "student", "mlp", "rmse", "训练", "势函数")),
    ("qe_dataset", ("qe", "quantum espresso", "dft", "scf", "label", "数据集", "赝势")),
    ("odsw_builder", ("ods-w", "odsw", "oxide", "particle", "builder", "氧化物", "颗粒")),
    ("nanoindentation", ("indent", "nanoindent", "hardness", "压痕", "硬度")),
    ("w_tensile", ("tensile", "stress-strain", "拉伸", "应力应变")),
    ("md_general", ("md", "molecular dynamics", "分子动力学", "模拟")),
)


def detect_scientific_domain(text: str) -> str:
    lowered = text.lower()
    for domain, keywords in _KEYWORDS:
        if any(keyword in lowered for keyword in keywords):
            return domain
    return "md_general"


def get_science_rules(domain: str) -> ScienceRuleSet:
    return SCIENCE_RULES.get(domain, SCIENCE_RULES["md_general"])


def summarize_science_contract() -> str:
    return (
        "Scientific contract: Simulon Agent is a generic research agent with loaded MD/DFT/MLP skills. "
        "It must use files, logs, summaries, trajectories, and verifiers as evidence. "
        "It must distinguish workflow completion from physical acceptance and must not invent mechanism claims."
    )
