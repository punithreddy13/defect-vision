.PHONY: install test lint run sample camera up down

install:            ## local dev install
	python -m venv .venv && .venv/bin/pip install -e ".[dev]"

test:
	.venv/bin/pytest -q

lint:
	.venv/bin/ruff check src tests scripts

run:                ## API on http://localhost:8000 (station screen at /)
	.venv/bin/uvicorn defect_vision.api.main:app --reload

sample:             ## send a fake critical defect to the running API
	.venv/bin/python scripts/send_sample_defect.py --type crack --part brake_caliper

camera:             ## watch CAMERA_SOURCE from .env
	.venv/bin/python -m defect_vision.pipeline

up:
	docker compose up --build -d

down:
	docker compose down
