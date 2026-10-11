"""Prometheus metrics, scraped from GET /metrics. Vehicle IDs are deliberately not labels:
one series per vehicle would grow without limit."""

from prometheus_client import Counter, Histogram

DEFECTS_RECEIVED = Counter("defects_received_total", "New defects accepted",
                           ["station_id", "part", "defect_type", "severity"])
DEFECTS_DUPLICATE = Counter("defects_duplicate_total", "Repeat sightings of a defect already alerted")
ALERTS_SENT = Counter("alerts_sent_total", "Alerts delivered", ["channel"])
INVESTIGATION_SECONDS = Histogram("investigation_seconds", "Time for the agent investigation",
                                  buckets=(0.1, 0.5, 1, 2, 5, 10, 20, 40))
INVESTIGATION_FAILURES = Counter("investigation_failures_total", "Investigations that raised an error")
