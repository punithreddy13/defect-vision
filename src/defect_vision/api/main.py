"""The FastAPI app. Run it with:  uvicorn defect_vision.api.main:app --reload"""

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI

from ..agents.graph import Investigator, build_investigator
from ..alerts.notifier import AlertHub
from ..config import Settings, get_settings
from ..observability import setup_tracing
from ..storage.blob import make_blob_store
from ..storage.cache import make_cache
from ..storage.db import Base, make_engine, make_session_factory
from ..storage.repository import DefectRepository
from .routes import router


@dataclass
class Services:
    """Everything a request needs, built once at startup and shared."""

    settings: Settings
    repo: DefectRepository
    cache: object
    blobs: object
    hub: AlertHub
    investigator: Investigator


def build_services(settings: Settings) -> Services:
    engine = make_engine(settings.database_url)
    Base.metadata.create_all(engine)  # fine to start; use Alembic migrations once the schema settles
    return Services(
        settings=settings,
        repo=DefectRepository(make_session_factory(engine)),
        cache=make_cache(settings.redis_url),
        blobs=make_blob_store(settings),
        hub=AlertHub(settings.alert_webhook_url),
        investigator=build_investigator(settings),
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = build_services(settings)
        yield

    app = FastAPI(title="Defect Vision", version="0.1.0", lifespan=lifespan,
                  description="Receives defects from line cameras, alerts workers, and investigates with the manuals.")
    app.include_router(router)
    setup_tracing(app, settings.app_name, settings.otel_exporter_otlp_endpoint)
    return app


app = create_app()
