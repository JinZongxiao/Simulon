"""Intent parsing — LLM-based extraction of simulation intent from natural language."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from ..llm import LLMClient, LLMMessage
from .prompts import INTENT_EXTRACTION_PROMPT


@dataclass
class SimulationIntent:
    workflow: str = "unknown"        # tensile / crack / indent / dbtt / qe_dataset / mace_training / odsw_builder / analysis / unknown
    material: str = "W"              # W / ODS-W / W-Re / generic
    orientation: Optional[str] = None
    temperature: Optional[float] = None
    steps: Optional[int] = None
    smoke: bool = False
    other_params: dict = field(default_factory=dict)
    goal: str = ""
    needs_clarification: bool = False
    clarification_question: str = ""
    raw_text: str = ""

    @property
    def is_simulation_request(self) -> bool:
        return self.workflow in ("tensile", "crack", "indent", "dbtt")


def parse_intent(user_message: str, llm: LLMClient) -> SimulationIntent:
    """Use LLM to extract structured intent from natural language."""
    prompt = INTENT_EXTRACTION_PROMPT.format(user_message=user_message)
    response = llm.chat([
        LLMMessage(role="user", content=prompt)
    ])
    raw = response.content.strip()

    # Extract JSON block if wrapped in markdown
    json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if json_match:
        raw = json_match.group(1)
    else:
        # find first { ... } block
        brace_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if brace_match:
            raw = brace_match.group(0)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # fallback: heuristic parse
        return _heuristic_parse(user_message)

    return SimulationIntent(
        workflow=data.get("workflow", "unknown"),
        material=data.get("material", "W"),
        orientation=data.get("orientation"),
        temperature=data.get("temperature"),
        steps=data.get("steps"),
        smoke=bool(data.get("smoke", False)),
        other_params=data.get("other_params", {}),
        goal=data.get("goal", ""),
        needs_clarification=bool(data.get("needs_clarification", False)),
        clarification_question=data.get("clarification_question", ""),
        raw_text=user_message,
    )


def _heuristic_parse(text: str) -> SimulationIntent:
    """Best-effort heuristic fallback."""
    t = text.lower()
    workflow = "unknown"
    if any(w in t for w in ("dbtt", "韧脆", "脆韧", "brittle-to-ductile")):
        workflow = "dbtt"
    elif any(w in t for w in ("tensile", "拉伸", "stretch", "uniaxial")):
        workflow = "tensile"
    elif any(w in t for w in ("crack", "fracture", "裂纹", "断裂")):
        workflow = "crack"
    elif any(w in t for w in ("indent", "nanoindent", "hardness", "压痕", "硬度")):
        workflow = "indent"
    elif any(w in t for w in ("qe", "quantum espresso", "dft", "scf", "label", "标签")):
        workflow = "qe_dataset"
    elif any(w in t for w in ("mace", "mlp", "teacher", "student", "势函数", "训练")):
        workflow = "mace_training"
    elif any(w in t for w in ("builder", "structure", "建模", "结构生成", "颗粒", "oxide")):
        workflow = "odsw_builder"

    # Material detection
    material = "W"
    if any(w in t for w in ("ods-w", "ods_w", "odsw", "ods钨", "弥散钨")):
        material = "ODS-W"
    elif any(w in t for w in ("w-re", "wre", "钨铼")):
        material = "W-Re"

    orientation = None
    for o in ("100", "110", "111"):
        if o in text or f"[{o}]" in text:
            orientation = o
            break

    temperature = None
    m = re.search(r"(\d+(?:\.\d+)?)\s*[kK]", text)
    if m:
        temperature = float(m.group(1))

    smoke = "smoke" in t or "test" in t or "quick" in t or "fast" in t

    return SimulationIntent(
        workflow=workflow,
        material=material,
        orientation=orientation,
        temperature=temperature,
        smoke=smoke,
        raw_text=text,
    )
