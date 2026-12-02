"""Состояние шага фиксируется после отметки времени и до следующего обновления."""

import json
from pathlib import Path
import tempfile
import unittest

import torch

from ray_ps.event_log import EventFormatError, EventLog
from ray_ps.recording import record_confirmed_step


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.tick = 10
        self.events = EventLog(self.root / "events.jsonl", run_id="capture-test",
                               source_ids=[0, 1], clock=lambda: self.tick)
        self.addCleanup(self.events.close)
        self.events.emit("update_attempt", step=1, operation_id="train-1", attempt=1)
        self.sources = [{"shard": shard, "position": 32, "committed_step": 1}
                        for shard in range(2)]
        self.state = {"step": 1, "weights": {"w": torch.tensor([1.0])},
                      "momentum": {"w": torch.tensor([0.2])}, "pid": 123}

    def capture(self, snapshot=None):
        return record_confirmed_step(
            self.events, step=1, operation_id="train-1", model_version=1,
            sources=self.sources, snapshot=snapshot or (lambda: self.state),
        )

    def test_timestamp_precedes_state_fetch_and_saved_state_is_independent(self):
        def snapshot():
            rows = [json.loads(line) for line in self.events.path.read_text().splitlines()]
            self.assertEqual(rows[-1]["event"], "step_confirmed")
            self.tick = 1000  # A slow snapshot RPC must not change acknowledgement time.
            return self.state

        confirmation, saved = self.capture(snapshot)
        self.assertEqual(confirmation["ts_ns"], 10)
        self.state["weights"]["w"].add_(5)
        self.sources[0]["position"] = 999
        loaded = torch.load(self.root / confirmation["state_ref"], weights_only=True)
        self.assertEqual(loaded["weights"]["w"].item(), 1.0)
        self.assertEqual(loaded["sources"][0]["position"], 32)
        self.assertEqual(saved["sources"][0]["position"], 32)
        self.assertEqual(loaded["run_id"], "capture-test")
        self.assertEqual(loaded["confirmation_seq"], confirmation["seq"])

    def test_cannot_confirm_without_both_source_commits(self):
        self.sources[1]["committed_step"] = 0
        with self.assertRaises(EventFormatError):
            self.capture()
        self.assertNotIn("step_confirmed", self.events.path.read_text())

    def test_state_of_another_step_is_not_saved_as_the_requested_step(self):
        self.state["step"] = 2
        with self.assertRaises(EventFormatError):
            self.capture()
        self.events.emit("run_finished", outcome="failed")
        self.assertFalse((self.root / "states/step-000001.pt").exists())

    def test_existing_snapshot_cannot_be_overwritten(self):
        confirmation, _ = self.capture()
        path = self.root / confirmation["state_ref"]
        original = path.read_bytes()
        with self.assertRaises(FileExistsError):
            self.capture()
        self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
