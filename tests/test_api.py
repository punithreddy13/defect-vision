import base64

import cv2
import numpy as np

from conftest import defect


def jpeg_b64() -> str:
    return base64.b64encode(cv2.imencode(".jpg", np.zeros((20, 20, 3), np.uint8))[1].tobytes()).decode()


def test_new_defect_is_stored_alerted_and_investigated(client):
    response = client.post("/defects", json=defect(image_b64=jpeg_b64()))
    assert response.status_code == 201
    body = response.json()
    assert body["alerted"] and not body["duplicate"] and body["severity"] == "major"

    stored = client.get(f"/defects/{body['id']}").json()
    assert stored["status"] == "open"
    assert stored["investigation"]["action"]["action"] == "route_to_rework"
    assert stored["investigation"]["excerpts"][0]["heading"] == "Dents"

    image = client.get(stored["image_url"])
    assert image.status_code == 200 and image.headers["content-type"] == "image/jpeg"


def test_same_defect_on_many_frames_alerts_once(client):
    first = client.post("/defects", json=defect()).json()
    again = client.post("/defects", json=defect(confidence=0.95))
    assert again.status_code == 200
    assert again.json() == {**first, "duplicate": True, "alerted": False}
    other_part = client.post("/defects", json=defect(part="hood"))
    assert other_part.status_code == 201


def test_safety_part_is_critical_and_holds_vehicle(client):
    body = client.post("/defects", json=defect(part="brake_caliper", defect_type="crack")).json()
    assert body["severity"] == "critical"
    action = client.get(f"/defects/{body['id']}").json()["investigation"]["action"]
    assert action["action"] == "hold_vehicle" and "quality_engineer" in action["notify"]


def test_low_confidence_and_bad_input_are_rejected(client):
    assert client.post("/defects", json=defect(confidence=0.2)).status_code == 422
    assert client.post("/defects", json=defect(image_b64="not base64!")).status_code == 422
    assert client.post("/defects", json=defect(station_id="../etc")).status_code == 422


def test_worker_acknowledges(client):
    defect_id = client.post("/defects", json=defect()).json()["id"]
    acked = client.post(f"/defects/{defect_id}/ack", json={"worker_id": "B-4471"}).json()
    assert acked["status"] == "acknowledged" and acked["acknowledged_by"] == "B-4471"
    assert client.get("/defects", params={"status": "open"}).json() == []
    assert client.post("/defects/nope/ack", json={"worker_id": "B-4471"}).status_code == 404


def test_station_screen_gets_alert_then_investigation(client):
    with client.websocket_connect("/ws/alerts") as screen:
        client.post("/defects", json=defect(defect_type="scratch"))
        alert = screen.receive_json()
        assert alert["type"] == "defect" and alert["defect"]["severity"] == "minor"
        update = screen.receive_json()
        assert update["type"] == "investigation"
        assert update["defect"]["investigation"]["action"]["action"] == "log_for_touch_up"


def test_health_metrics_and_screen(client):
    assert client.get("/health").json() == {"status": "ok"}
    client.post("/defects", json=defect())
    assert "defects_received_total" in client.get("/metrics").text
    assert "Open defects" in client.get("/").text
