"""Every database read and write goes through here, so the API code never builds SQL itself."""

from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from .models import DefectRecord, utcnow


class DefectRepository:
    def __init__(self, session_factory: sessionmaker):
        self._session = session_factory

    def create(self, **fields) -> DefectRecord:
        with self._session() as session:
            record = DefectRecord(**fields)
            session.add(record)
            session.commit()
            return record

    def get(self, defect_id: str) -> DefectRecord | None:
        with self._session() as session:
            return session.get(DefectRecord, defect_id)

    def list(self, status: str | None = None, vehicle_id: str | None = None,
             station_id: str | None = None, limit: int = 50) -> list[DefectRecord]:
        query = select(DefectRecord).order_by(DefectRecord.created_at.desc()).limit(limit)
        if status:
            query = query.where(DefectRecord.status == status)
        if vehicle_id:
            query = query.where(DefectRecord.vehicle_id == vehicle_id)
        if station_id:
            query = query.where(DefectRecord.station_id == station_id)
        with self._session() as session:
            return list(session.scalars(query))

    def acknowledge(self, defect_id: str, worker_id: str, note: str | None = None) -> DefectRecord | None:
        with self._session() as session:
            record = session.get(DefectRecord, defect_id)
            if record is None:
                return None
            record.status = "acknowledged"
            record.acknowledged_by = worker_id
            record.acknowledged_at = utcnow()
            record.ack_note = note
            session.commit()
            return record

    def save_investigation(self, defect_id: str, investigation: dict) -> DefectRecord | None:
        with self._session() as session:
            record = session.get(DefectRecord, defect_id)
            if record is None:
                return None
            record.investigation = investigation
            session.commit()
            return record
