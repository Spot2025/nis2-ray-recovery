"""Version 1 of the coordinator's recovery journal; standard library only."""

import json
import time
import uuid
from pathlib import Path

SCHEMA_VERSION = 1
ENVELOPE = {"schema_version", "run_id", "clock_id", "seq", "ts_ns", "event"}
EVENTS = {
    "run_started", "crash_requested", "fault_observed", "actor_ready",
    "update_attempt", "update_deduplicated", "update_replayed",
    "step_confirmed", "run_finished",
}


class EventFormatError(ValueError):
    """Malformed or inconsistent measurement input."""


def require_int(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise EventFormatError(f"{field}: expected integer >= {minimum}")


def require_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise EventFormatError(f"{field}: expected nonempty string")


def validate_event(row):
    if not isinstance(row, dict):
        raise EventFormatError("Event must be an object")
    if type(row.get("schema_version")) is not int or row["schema_version"] != SCHEMA_VERSION:
        raise EventFormatError("Unsupported schema_version")
    for field in ("run_id", "clock_id"):
        require_text(row.get(field), field)
    for field in ("seq", "ts_ns"):
        require_int(row.get(field), field)
    event = row.get("event")
    if not isinstance(event, str) or event not in EVENTS:
        raise EventFormatError(f"Unknown event: {event!r}")
    if event == "run_started":
        if row.get("data_kind") not in ("observed", "synthetic"):
            raise EventFormatError("data_kind must be observed or synthetic")
        source_ids = row.get("source_ids")
        if not isinstance(source_ids, list) or not source_ids:
            raise EventFormatError("source_ids must be a nonempty list")
        for shard in source_ids:
            require_int(shard, "source_ids[]")
        if len(set(source_ids)) != len(source_ids):
            raise EventFormatError("Duplicate source ID")
    if event in ("crash_requested", "fault_observed", "actor_ready", "update_replayed"):
        require_text(row.get("fault_id"), "fault_id")
    if event in ("crash_requested", "actor_ready"):
        require_text(row.get("target"), "target")
        require_int(row.get("pid"), "pid", 1)
    if event == "crash_requested":
        require_text(row.get("phase"), "phase")
    if event == "fault_observed":
        require_text(row.get("error"), "error")
    if event in ("crash_requested", "update_attempt", "update_deduplicated", "update_replayed", "step_confirmed"):
        require_int(row.get("step"), "step", 1)
    if event in ("update_attempt", "update_deduplicated", "step_confirmed"):
        require_text(row.get("operation_id"), "operation_id")
    if event in ("update_attempt", "update_deduplicated"):
        require_int(row.get("attempt"), "attempt", 1)
    if event == "step_confirmed":
        require_int(row.get("model_version"), "model_version")
        require_text(row.get("state_ref"), "state_ref")
        sources = row.get("sources")
        if not isinstance(sources, list) or not sources:
            raise EventFormatError("step_confirmed requires source replies")
        for source in sources:
            if not isinstance(source, dict):
                raise EventFormatError("Source reply must be an object")
            for field in ("shard", "position", "committed_step"):
                require_int(source.get(field), f"sources[].{field}")
    if event == "run_finished" and row.get("outcome") not in ("completed", "failed", "timeout"):
        raise EventFormatError("Unknown run outcome")


class EventLog:
    """Single writer in the live coordinator; never instantiate in actors.

    Closing does not imply success: the caller explicitly emits run_finished.
    ts_ns is observed at emit(), before serialization/flush, using one clock.
    The clock argument is for deterministic tests.
    """

    def __init__(self, path, *, run_id, source_ids, clock=time.perf_counter_ns,
                 data_kind="observed"):
        self.path = Path(path)
        self.run_id, self.clock_id = run_id, uuid.uuid4().hex
        self.source_ids = list(source_ids)
        self.clock, self.seq, self.last_ts, self.finished = clock, 0, None, False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("x", encoding="utf-8")
        try:
            self.emit("run_started", source_ids=self.source_ids, data_kind=data_kind)
        except Exception:
            self.file.close()
            raise

    def emit(self, event, **payload):
        if ENVELOPE.intersection(payload):
            raise EventFormatError("Payload cannot override envelope or timestamps")
        if self.finished:
            raise EventFormatError("Cannot append after run_finished")
        row = {"schema_version": SCHEMA_VERSION, "run_id": self.run_id,
               "clock_id": self.clock_id, "seq": self.seq,
               "ts_ns": self.clock(), "event": event, **payload}
        validate_event(row)
        if self.last_ts is not None and row["ts_ns"] < self.last_ts:
            raise EventFormatError("Coordinator clock moved backwards")
        encoded = json.dumps(row, ensure_ascii=False, allow_nan=False)
        self.file.write(encoded + "\n")
        self.file.flush()
        self.last_ts, self.seq = row["ts_ns"], self.seq + 1
        self.finished = event == "run_finished"
        return row

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
