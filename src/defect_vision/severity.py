"""Fast, rule-based severity, used for the immediate alert. The LLM investigation adds detail later,
but a worker never waits on it."""

from .schemas import Severity

BASE_SEVERITY = {
    "scratch": Severity.MINOR,
    "paint_run": Severity.MINOR,
    "dent": Severity.MAJOR,
    "crack": Severity.MAJOR,
    "missing_part": Severity.MAJOR,
    "surface_anomaly": Severity.MAJOR,  # an unclassified difference: a person should look at it
}

SAFETY_CRITICAL_PARTS = {
    "brake_caliper",
    "brake_line",
    "wheel_hub",
    "steering_column",
    "airbag_module",
    "seat_belt_anchor",
    "fuel_line",
}


def assess(defect_type: str, part: str) -> Severity:
    severity = BASE_SEVERITY.get(defect_type, Severity.MAJOR)
    if part in SAFETY_CRITICAL_PARTS:  # anything on a safety part goes up one level
        severity = Severity.CRITICAL if severity is not Severity.MINOR else Severity.MAJOR
    return severity
