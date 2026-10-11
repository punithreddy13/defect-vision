"""Turns "a defect at pixel (812, 344)" into "a defect on the front bumper".

At a fixed station the vehicle stops in the same place every time, so each part sits in a known region
of the camera image. Draw those regions once per camera in config/station_zones.json. "ignore" regions are
places where change is normal (the VIN tag, a walkway): anything found there is dropped."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Zone:
    part: str
    x: int
    y: int
    w: int
    h: int


class ZoneMap:
    def __init__(self, zones: list[Zone], frame_size: tuple[int, int] | None = None, ignore: list[Zone] = ()):
        self.zones = zones
        self.ignore = list(ignore)
        self.frame_size = frame_size  # (width, height) the zones were drawn on

    @classmethod
    def load(cls, path: str) -> "ZoneMap":
        file = Path(path)
        if not file.is_file():
            return cls([])
        data = json.loads(file.read_text())
        size = tuple(data["frame_size"]) if data.get("frame_size") else None
        ignore = [Zone(part=z.get("name", "ignored"), x=z["x"], y=z["y"], w=z["w"], h=z["h"])
                  for z in data.get("ignore", [])]
        return cls([Zone(**z) for z in data.get("zones", [])], size, ignore)

    def part_for(self, x: int, y: int, w: int, h: int, frame_shape: tuple[int, ...]) -> str | None:
        """The part whose zone contains the centre of the box, "unmapped" if none does, or None if the box is
        in an ignore region. Scales if the camera resolution differs from the one the zones were drawn on."""
        cx, cy = x + w / 2, y + h / 2
        if self.frame_size:
            cx *= self.frame_size[0] / frame_shape[1]
            cy *= self.frame_size[1] / frame_shape[0]
        if any(self._inside(zone, cx, cy) for zone in self.ignore):
            return None
        for zone in self.zones:
            if self._inside(zone, cx, cy):
                return zone.part
        return "unmapped"

    @staticmethod
    def _inside(zone: Zone, cx: float, cy: float) -> bool:
        return zone.x <= cx < zone.x + zone.w and zone.y <= cy < zone.y + zone.h
