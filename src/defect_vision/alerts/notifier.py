"""Getting the alert to people. Station screens hold a WebSocket open and get every alert instantly;
an optional webhook posts major and critical defects to a team channel.

Note: connected screens live in this process's memory. With more than one API replica, fan alerts out
through Redis pub/sub so every replica pushes to its own screens (see README, next steps)."""

import logging

import httpx
from fastapi import WebSocket

from ..api.metrics import ALERTS_SENT

log = logging.getLogger(__name__)


class AlertHub:
    def __init__(self, webhook_url: str | None = None):
        self._screens: set[WebSocket] = set()
        self._webhook_url = webhook_url

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._screens.add(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        self._screens.discard(websocket)

    async def broadcast(self, message: dict) -> None:
        for screen in list(self._screens):
            try:
                await screen.send_json(message)
                ALERTS_SENT.labels(channel="screen").inc()
            except Exception:  # screen went away mid-send
                self.disconnect(screen)

    async def defect_found(self, defect: dict) -> None:
        log.warning("[%s] vehicle %s: %s on %s (station %s)", defect["severity"].upper(), defect["vehicle_id"],
                    defect["defect_type"], defect["part"], defect["station_id"])
        await self.broadcast({"type": "defect", "defect": defect})
        if defect["severity"] in ("major", "critical"):
            await self._post_webhook(
                f"[{defect['severity']}] Vehicle {defect['vehicle_id']}: {defect['defect_type'].replace('_', ' ')} "
                f"on {defect['part'].replace('_', ' ')} at {defect['station_id']} "
                f"({defect['confidence']:.0%} confidence)")

    async def investigation_done(self, defect: dict) -> None:
        await self.broadcast({"type": "investigation", "defect": defect})

    async def acknowledged(self, defect: dict) -> None:
        await self.broadcast({"type": "ack", "defect": defect})

    async def _post_webhook(self, text: str) -> None:
        if not self._webhook_url:
            return
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                response = await client.post(self._webhook_url, json={"text": text})
                response.raise_for_status()
            ALERTS_SENT.labels(channel="webhook").inc()
        except httpx.HTTPError as e:
            log.error("Webhook alert failed: %s", e)
