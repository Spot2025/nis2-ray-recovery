"""Атомарные файлы checkpoint и журнала; один писатель, локальный диск."""

import hashlib
import io
import os
from pathlib import Path

import torch


def save_record(path, record, *, replace=True):
    """Publish a complete checksummed record; ignore leftover .tmp on restore.

    Publication can succeed even if the final directory fsync raises. The caller
    must stop accepting updates after any write error and reload from disk.
    This is a single-writer protocol, not a lock for competing server processes.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not replace and path.exists():
        raise FileExistsError(f"Recovery record already exists: {path}")
    buffer = io.BytesIO()
    torch.save(record, buffer)
    payload = buffer.getvalue()
    envelope = {"format_version": 1, "sha256": hashlib.sha256(payload).hexdigest(),
                "payload": payload}
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as output:
        torch.save(envelope, output)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def load_record(path):
    """Reject truncated/corrupt published files instead of resetting progress."""
    path = Path(path)
    try:
        envelope = torch.load(path, map_location="cpu", weights_only=True)
        if (not isinstance(envelope, dict) or type(envelope.get("format_version")) is not int
                or envelope["format_version"] != 1
                or not isinstance(envelope.get("payload"), bytes)):
            raise ValueError("Unsupported recovery envelope")
        payload = envelope["payload"]
        if hashlib.sha256(payload).hexdigest() != envelope.get("sha256"):
            raise ValueError("Recovery checksum mismatch")
        record = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        if not isinstance(record, dict):
            raise ValueError("Expected a recovery record")
        return record
    except Exception as error:
        raise ValueError(f"Cannot load recovery record {path}: {error}") from error
