from conftest import ROOT
from defect_vision.agents.graph import Investigator, parse_json_object
from defect_vision.agents.llm import MockLLM
from defect_vision.rag.embeddings import HashEmbeddings
from defect_vision.rag.store import ManualIndex, split_markdown


def investigator() -> Investigator:
    return Investigator(MockLLM(), ManualIndex.from_directory(str(ROOT / "data" / "manuals"), HashEmbeddings()))


def defect(defect_type: str, part: str) -> dict:
    return {"defect_type": defect_type, "part": part, "vehicle_id": "VIN1", "station_id": "S1", "confidence": 0.9}


def test_minor_defect_skips_the_llm():
    result = investigator().run(defect("scratch", "hood"))
    assert result["severity"] == "minor"
    assert result["diagnosis"] is None and result["excerpts"] == []
    assert result["action"]["action"] == "log_for_touch_up"


def test_major_defect_reads_the_manual():
    result = investigator().run(defect("crack", "front_bumper"))
    assert result["excerpts"][0]["heading"] == "Cracks"
    assert "crack" in result["diagnosis"]["recommended_fix"].lower()
    assert result["diagnosis"]["recommended_fix"].endswith(".")  # cut at a sentence, not mid-word
    assert result["diagnosis"]["citations"] == [1]
    assert result["action"]["action"] == "route_to_rework"


def test_missing_part_finds_its_section():
    result = investigator().run(defect("missing_part", "headlamp_left"))
    assert result["excerpts"][0]["heading"] == "Missing or loose parts"


def test_surface_anomaly_finds_its_section():
    result = investigator().run(defect("surface_anomaly", "front_bumper"))
    assert result["excerpts"][0]["heading"] == "Unclassified surface anomalies"


def test_llm_reply_parsing_tolerates_extra_text():
    reply = 'Sure! {"probable_cause": "die wear", "recommended_fix": "replace"} done'
    assert parse_json_object(reply)["probable_cause"] == "die wear"
    assert parse_json_object("no json here")["recommended_fix"] is None


def test_markdown_is_split_by_heading():
    chunks = split_markdown("m.md", "# Title\nintro\n## Dents\nbody one\n\nbody two\n## Scratches\nthree")
    assert [c.heading for c in chunks] == ["Title", "Dents", "Scratches"]
    assert "body two" in chunks[1].text
