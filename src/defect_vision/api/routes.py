import base64
import binascii
import logging
import time
import uuid
from datetime import timezone
from pathlib import Path

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, RedirectResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from ..schemas import AckIn, DefectAccepted, DefectIn, DefectOut, DefectStatus
from ..severity import assess
from ..storage.models import utcnow
from .metrics import DEFECTS_DUPLICATE, DEFECTS_RECEIVED, INVESTIGATION_FAILURES, INVESTIGATION_SECONDS

log = logging.getLogger(__name__)
router = APIRouter()
STATIC = Path(__file__).parent / "static"
MAX_IMAGE_BYTES = 5 * 1024 * 1024


def get_services(request: Request):
    return request.app.state.services


def _utc(value):
    return value.replace(tzinfo=timezone.utc) if value is not None and value.tzinfo is None else value


def to_out(record) -> DefectOut:
    return DefectOut(
        id=record.id, station_id=record.station_id, camera_id=record.camera_id, vehicle_id=record.vehicle_id,
        part=record.part, defect_type=record.defect_type, confidence=record.confidence, severity=record.severity,
        status=record.status, bbox=record.bbox, image_url=f"/defects/{record.id}/image" if record.image_uri else None,
        detected_at=_utc(record.detected_at), created_at=_utc(record.created_at),
        acknowledged_by=record.acknowledged_by, acknowledged_at=_utc(record.acknowledged_at),
        investigation=record.investigation,
    )


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.get("/", include_in_schema=False)
def station_screen():
    """The screen at each station. Add ?station=STATION-01 to show one station only."""
    return FileResponse(STATIC / "station.html")


@router.post("/defects", response_model=DefectAccepted, status_code=201)
async def report_defect(payload: DefectIn, background: BackgroundTasks, response: Response,
                        svc=Depends(get_services)):
    """Called by the camera pipeline for each defect it finds. Alerts first, investigates after."""
    settings = svc.settings
    if payload.confidence < settings.min_confidence:
        raise HTTPException(
            422, f"confidence {payload.confidence:.2f} is below MIN_CONFIDENCE {settings.min_confidence}")
    severity = assess(payload.defect_type, payload.part)

    # The same defect on the same vehicle within the window is one defect, not a new alert each frame.
    record_id = str(uuid.uuid4())
    key = f"defect:{payload.vehicle_id}:{payload.part}:{payload.defect_type}"
    existing = svc.cache.claim(key, record_id, settings.alert_dedupe_seconds)
    if existing:
        DEFECTS_DUPLICATE.inc()
        response.status_code = 200
        return DefectAccepted(id=existing, severity=severity, duplicate=True, alerted=False)

    image_uri = None
    if payload.image_b64:
        try:
            image = base64.b64decode(payload.image_b64, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(422, "image_b64 is not valid base64") from None
        if len(image) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "image is larger than 5 MB")
        now = utcnow()
        blob_key = f"{payload.station_id}/{now:%Y/%m/%d}/{record_id}.jpg"
        try:
            image_uri = await run_in_threadpool(svc.blobs.put, blob_key, image, "image/jpeg")
        except Exception:  # never let a storage outage stop the alert
            log.exception("Could not store the image for defect %s", record_id)

    record = await run_in_threadpool(
        svc.repo.create, id=record_id, station_id=payload.station_id, camera_id=payload.camera_id,
        vehicle_id=payload.vehicle_id, part=payload.part, defect_type=payload.defect_type,
        confidence=payload.confidence, severity=severity.value, status=DefectStatus.OPEN.value,
        bbox=payload.bbox.model_dump() if payload.bbox else None, image_uri=image_uri,
        detected_at=payload.detected_at or utcnow(),
    )
    DEFECTS_RECEIVED.labels(payload.station_id, payload.part, payload.defect_type, severity.value).inc()
    await svc.hub.defect_found(to_out(record).model_dump(mode="json"))
    background.add_task(investigate, svc, record.id)
    return DefectAccepted(id=record.id, severity=severity, duplicate=False, alerted=True)


async def investigate(svc, defect_id: str) -> None:
    """Runs the LangGraph investigation after the response is sent, then pushes the result to the screens."""
    record = await run_in_threadpool(svc.repo.get, defect_id)
    if record is None:
        return
    started = time.monotonic()
    try:
        result = await run_in_threadpool(svc.investigator.run, to_out(record).model_dump(mode="json"))
    except Exception as e:
        log.exception("Investigation failed for defect %s", defect_id)
        INVESTIGATION_FAILURES.inc()
        result = {"error": f"{type(e).__name__}: {e}"[:300]}
    INVESTIGATION_SECONDS.observe(time.monotonic() - started)
    updated = await run_in_threadpool(svc.repo.save_investigation, defect_id, result)
    if updated is not None:
        await svc.hub.investigation_done(to_out(updated).model_dump(mode="json"))


@router.get("/defects", response_model=list[DefectOut])
async def list_defects(status: DefectStatus | None = None, vehicle_id: str | None = None,
                       station_id: str | None = None, limit: int = Query(50, ge=1, le=500),
                       svc=Depends(get_services)):
    records = await run_in_threadpool(svc.repo.list, status.value if status else None, vehicle_id, station_id, limit)
    return [to_out(r) for r in records]


@router.get("/defects/{defect_id}", response_model=DefectOut)
async def get_defect(defect_id: str, svc=Depends(get_services)):
    record = await run_in_threadpool(svc.repo.get, defect_id)
    if record is None:
        raise HTTPException(404, "defect not found")
    return to_out(record)


@router.post("/defects/{defect_id}/ack", response_model=DefectOut)
async def acknowledge_defect(defect_id: str, body: AckIn, svc=Depends(get_services)):
    """A worker confirms they have seen the alert and are dealing with it."""
    record = await run_in_threadpool(svc.repo.acknowledge, defect_id, body.worker_id, body.note)
    if record is None:
        raise HTTPException(404, "defect not found")
    out = to_out(record)
    await svc.hub.acknowledged(out.model_dump(mode="json"))
    return out


@router.get("/defects/{defect_id}/image")
async def defect_image(defect_id: str, svc=Depends(get_services)):
    record = await run_in_threadpool(svc.repo.get, defect_id)
    if record is None or not record.image_uri:
        raise HTTPException(404, "no image for this defect")
    target = await run_in_threadpool(svc.blobs.resolve, record.image_uri)
    if isinstance(target, Path):
        if not target.is_file():
            raise HTTPException(404, "image file missing")
        return FileResponse(target, media_type="image/jpeg")
    return RedirectResponse(target)


@router.websocket("/ws/alerts")
async def alerts_socket(websocket: WebSocket):
    hub = websocket.app.state.services.hub
    await hub.connect(websocket)
    try:
        while True:
            await websocket.receive_text()  # screens do not send anything; this just waits for disconnect
    except WebSocketDisconnect:
        pass
    finally:
        hub.disconnect(websocket)
