"""The investigation workflow, as a LangGraph graph. Runs in the background after a worker is alerted.

    triage ──(minor)───────────────────────────┐
       └──(major/critical)─> retrieve_manual ─> diagnose ─> plan_action ─> END

triage:          rule-based severity (the same rules as the instant alert)
retrieve_manual: RAG over the repair manuals
diagnose:        LLM reads the defect + manual excerpts, returns probable cause and fix as JSON
plan_action:     deterministic rules decide what happens to the vehicle and who is told

The LLM never decides whether a vehicle is held: that stays in plain code you can audit."""

import json
import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ..rag.embeddings import make_embeddings
from ..rag.store import ManualIndex
from ..schemas import Severity
from ..severity import assess
from .llm import make_llm

SYSTEM_PROMPT = (
    "You are a quality engineer at a vehicle assembly plant. A camera has found a defect. Using only the "
    "numbered manual excerpts provided, state the most likely cause and the fix a line worker should apply. "
    "If the excerpts do not cover this defect, say so instead of guessing. Respond with JSON only, shaped as "
    '{"probable_cause": str, "recommended_fix": str, "citations": [excerpt numbers]}.'
)


class InvestigationState(TypedDict, total=False):
    defect: dict
    severity: str
    query: str
    excerpts: list[dict]
    diagnosis: dict
    action: dict


def parse_json_object(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                data.setdefault("citations", [])
                return data
        except json.JSONDecodeError:
            pass
    return {"probable_cause": text.strip()[:600], "recommended_fix": None, "citations": []}


def _human(name: str) -> str:
    return name.replace("_", " ")


class Investigator:
    def __init__(self, llm, index: ManualIndex):
        self.llm = llm
        self.index = index
        self.graph = self._build()

    def _build(self):
        graph = StateGraph(InvestigationState)
        graph.add_node("triage", self.triage)
        graph.add_node("retrieve_manual", self.retrieve_manual)
        graph.add_node("diagnose", self.diagnose)
        graph.add_node("plan_action", self.plan_action)
        graph.add_edge(START, "triage")
        graph.add_conditional_edges("triage", self.route, {"investigate": "retrieve_manual", "skip": "plan_action"})
        graph.add_edge("retrieve_manual", "diagnose")
        graph.add_edge("diagnose", "plan_action")
        graph.add_edge("plan_action", END)
        return graph.compile()

    # --- nodes: each takes the state and returns only the keys it changes ---

    def triage(self, state: InvestigationState) -> dict:
        defect = state["defect"]
        return {"severity": assess(defect["defect_type"], defect["part"]).value}

    def route(self, state: InvestigationState) -> str:
        return "skip" if state["severity"] == Severity.MINOR.value else "investigate"

    def retrieve_manual(self, state: InvestigationState) -> dict:
        defect = state["defect"]
        query = f"{_human(defect['defect_type'])} {_human(defect['part'])} cause repair"
        hits = self.index.search(query, k=3)
        excerpts = [{"source": c.source, "heading": c.heading, "text": c.text, "score": round(s, 3)} for c, s in hits]
        return {"query": query, "excerpts": excerpts}

    def diagnose(self, state: InvestigationState) -> dict:
        d = state["defect"]
        lines = [
            f"Defect: {_human(d['defect_type'])} on {_human(d['part'])}, vehicle {d['vehicle_id']}, "
            f"station {d['station_id']}, camera confidence {d['confidence']:.2f}, severity {state['severity']}.",
            "",
            "Manual excerpts:",
        ]
        for n, e in enumerate(state.get("excerpts", []), start=1):
            lines += [f"[{n}] {e['source']} > {e['heading']}", e["text"], ""]
        if not state.get("excerpts"):
            lines += ["(none found)", ""]
        lines.append("Respond with the JSON object only.")
        return {"diagnosis": parse_json_object(self.llm.invoke(SYSTEM_PROMPT, "\n".join(lines)))}

    def plan_action(self, state: InvestigationState) -> dict:
        d = state["defect"]
        what = f"{_human(d['defect_type'])} on {_human(d['part'])}"
        if state["severity"] == Severity.CRITICAL.value:
            action = {"action": "hold_vehicle", "notify": ["line_lead", "quality_engineer"],
                      "message": f"Hold vehicle {d['vehicle_id']} before the next station: {what}."}
        elif state["severity"] == Severity.MAJOR.value:
            action = {"action": "route_to_rework", "notify": ["rework_bay"],
                      "message": f"Send vehicle {d['vehicle_id']} to the rework bay: {what}."}
        else:
            action = {"action": "log_for_touch_up", "notify": [],
                      "message": f"Log the {what} for final touch-up. The vehicle can move on."}
        return {"action": action}

    def run(self, defect: dict) -> dict:
        state = self.graph.invoke({"defect": defect})
        return {
            "severity": state["severity"],
            "query": state.get("query"),
            "excerpts": [{k: e[k] for k in ("source", "heading", "score")} for e in state.get("excerpts", [])],
            "diagnosis": state.get("diagnosis"),
            "action": state["action"],
        }


def build_investigator(settings) -> Investigator:
    index = ManualIndex.from_directory(settings.manuals_dir, make_embeddings(settings))
    return Investigator(make_llm(settings), index)
