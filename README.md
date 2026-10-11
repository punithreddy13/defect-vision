# defect-vision

Cameras on a vehicle assembly line find body and paint defects, and the worker at the station is told
within a second which vehicle, which part, what defect, and what to do about it. An LLM agent then reads the
repair manuals and adds the likely cause and fix to the alert.

```
camera ──RTSP──> OpenCV pipeline ──JSON──> FastAPI ──> PostgreSQL (records) + S3 (snapshots)
 (one per camera)  read VIN tag                │
                   detect defect               ├─ WebSocket ──> station screen          (milliseconds)
                   map box -> part             ├─ webhook ────> team channel
                                               └─ LangGraph ──> manuals (RAG, Titan) ──> Bedrock LLM
                                                                  └──> screen update     (seconds)
Prometheus scrapes /metrics ──> Grafana dashboard
```

## Quick start: no Docker, no AWS

Everything external has an offline stand-in (SQLite, in-memory cache, local image folder, a mock LLM and a
keyword embedder), so this runs on a laptop as-is.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                                 # runs in about a second

uvicorn defect_vision.api.main:app --reload
```

Open http://localhost:8000 (the station screen), then send a defect from another terminal:

```bash
python scripts/send_sample_defect.py --type crack --part brake_caliper   # critical: red, "Hold vehicle"
python scripts/send_sample_defect.py --type dent --part front_bumper     # major: amber, rework
python scripts/send_sample_defect.py --type scratch --part hood          # minor: logged
```

API docs are at http://localhost:8000/docs.

### Run the camera pipeline

The default detector compares each frame with a photo of a defect-free vehicle from the same camera, so it
needs no training data. Take that photo, then point the pipeline at a camera or a video file:

```bash
REFERENCE_IMAGE=config/reference/station-01.png \
python -m defect_vision.pipeline --source rtsp://user:pass@camera-01:554/stream1
# or --source recording.mp4, or --source 0 for a webcam; add --vehicle-id TEST123 if there is no VIN tag
```

Edit `config/station_zones.json` so the boxes match where each part sits in your camera's image.

## Full stack with Docker

```bash
cp .env.example .env
docker compose up --build
```

| Service | URL |
|---|---|
| Station screen and API | http://localhost:8000 (add `?station=STATION-01` to show one station) |
| Grafana (admin / admin) | http://localhost:3000, dashboard "Defect Vision" |
| Prometheus | http://localhost:9090 |

Add the camera pipeline with `docker compose --profile camera up --build` after setting `CAMERA_SOURCE` and
`REFERENCE_IMAGE` in `.env`.

## Turning on AWS

| Setting | Effect |
|---|---|
| `LLM_PROVIDER=bedrock`, `BEDROCK_MODEL_ID=<model id>` | Investigations use a Bedrock chat model (via `langchain-aws`) |
| `EMBEDDINGS_PROVIDER=titan` | Manuals are embedded with Titan Text Embeddings |
| `S3_BUCKET=<bucket>` | Snapshots go to S3; the screen gets short-lived presigned links |

Install the extras with `pip install -e ".[aws,postgres,redis]"`. The IAM role needs `bedrock:InvokeModel`
on the two models and `s3:PutObject` / `s3:GetObject` on the bucket. Model access must be enabled in the
Bedrock console for your region.

## Project layout

```
src/defect_vision/
  config.py              every setting, read from environment variables
  schemas.py             the JSON shapes (Pydantic): DefectIn, DefectOut, ...
  severity.py            minor / major / critical rules, used for the instant alert
  ingest/
    camera.py            RTSP reader on a thread that keeps only the newest frame, reconnects with backoff
    identify.py          reads the VIN from a QR tag with OpenCV
    zones.py             pixel box -> part name ("front_bumper"), plus ignore regions
  detection/
    classic.py           golden-image comparison with OpenCV (no training needed)
    torch_detector.py    Faster R-CNN (PyTorch) for when you have labelled defect images
  pipeline/runner.py     camera -> detect -> POST /defects, one process per camera
  api/
    main.py              FastAPI app, builds the shared services at startup
    routes.py            endpoints, WebSocket, dedupe, background investigation
    metrics.py           Prometheus counters and histograms
    static/station.html  the worker-facing screen
  alerts/notifier.py     pushes alerts to screens (WebSocket) and a webhook
  agents/
    graph.py             LangGraph workflow: triage -> manual lookup -> diagnose -> plan action
    llm.py               Bedrock chat model, or an offline stand-in
  rag/
    embeddings.py        Titan embeddings, or an offline keyword embedder
    store.py             splits manuals into sections and searches them
  storage/
    db.py, models.py     SQLAlchemy: SQLite locally, PostgreSQL in production
    repository.py        all database reads and writes
    cache.py             Redis (or in-memory) duplicate suppression
    blob.py              S3 (or local folder) for snapshots
  observability.py       optional OpenTelemetry tracing
data/manuals/            Markdown manuals indexed for RAG (sample content: replace it)
config/station_zones.json
scripts/send_sample_defect.py
deploy/helm/defect-vision/   Kubernetes: API + one Deployment per camera
monitoring/              Prometheus scrape config, Grafana datasource and dashboard
tests/
```

## API

| Method | Path | What it does |
|---|---|---|
| POST | `/defects` | Report a defect (called by the pipeline). 201 new, 200 repeat of one already alerted |
| GET | `/defects?status=open&station_id=&vehicle_id=` | List defects, newest first |
| GET | `/defects/{id}` | One defect, with its investigation once it has finished |
| POST | `/defects/{id}/ack` | A worker acknowledges: `{"worker_id": "B-4471"}` |
| GET | `/defects/{id}/image` | The snapshot |
| WS | `/ws/alerts` | Live stream of `defect`, `investigation` and `ack` messages |
| GET | `/health`, `/metrics` | Probes and Prometheus |

Example body for `POST /defects`:

```json
{
  "station_id": "STATION-01", "camera_id": "CAM-01", "vehicle_id": "1FTEW1EP5NKD12345",
  "part": "front_bumper", "defect_type": "dent", "confidence": 0.91,
  "bbox": {"x": 612, "y": 540, "w": 80, "h": 64},
  "image_b64": "<JPEG, base64>"
}
```

## Decisions worth knowing

**Alert first, investigate second.** The worker's alert uses fast rules and goes out before the LLM is
called. The investigation runs in the background and updates the screen when it finishes, so a slow or
failed LLM call never delays or blocks an alert. A failed image upload does not block it either.

**The LLM advises; code decides.** Whether a vehicle is held is decided by the rules in `severity.py` and
`plan_action`, which can be audited and tested. The LLM only explains the likely cause and fix, and is
told to answer from the manual excerpts or say it cannot.

**One defect, one alert.** A camera sees the same dent on every frame while the vehicle is at the station.
The API keys each defect by vehicle, part and type and ignores repeats for `ALERT_DEDUPE_SECONDS` (in Redis,
so this holds across API replicas).

**Newest frame only.** The camera reader keeps just the latest frame. Otherwise frames queue up while the
detector works and you end up inspecting the vehicle that already left.

## Before production

- **Authentication.** The API and screens are open. Add API keys for the pipelines and sign-in for the
  screens before this leaves a test network.
- **More than one API replica.** Connected screens are held in each process. Publish alerts on Redis
  pub/sub so every replica pushes to its own screens; until then the Helm chart runs one replica.
- **Migrations.** Tables are created on startup. Switch to Alembic once the schema settles.
- **Pipeline outbox.** If the API is down for longer than the retries, a defect is logged and dropped.
  Write undelivered defects to disk and resend them.
- **Train a model.** The golden-image detector is a starting point and is sensitive to lighting. Collect
  the snapshots it produces, label them, and train `torch_detector.py` on real defects.
- **Feedback loop.** Add a "false alarm" button on the screen and store it, so you can measure precision
  per camera and retrain.
- **Vehicle identity.** If your line gets the VIN from the MES or PLC, replace `ingest/identify.py`.

## Reading order, if you are learning from this code

1. `config.py` and `schemas.py`: what goes in and out
2. `severity.py`: a small, pure function with tests
3. `storage/cache.py`: a class with a lock and a monotonic clock
4. `api/routes.py`: one request from start to finish (`report_defect`)
5. `ingest/camera.py`: threads and reconnecting
6. `pipeline/runner.py`: the main loop on the camera side
7. `agents/graph.py`: the LangGraph workflow

Each has a matching test in `tests/` that shows how it is called.
