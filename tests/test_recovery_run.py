"""Проверка сохранённого реального прогона; запускать с RAY_RECOVERY_RUN_DIR."""

import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import torch

from ray_ps.metrics import analyze, load_journal
from ray_ps.model import tensor_digest
from ray_ps.verify import verify


@unittest.skipUnless(os.environ.get("RAY_RECOVERY_RUN_DIR"), "Set RAY_RECOVERY_RUN_DIR to a completed crash run")
class RecoveryRunTests(unittest.TestCase):
    def test_lost_reply_events_and_both_states_match_sequential_reference(self):
        root = Path(os.environ["RAY_RECOVERY_RUN_DIR"]).resolve()
        config = json.loads((root / "config.json").read_text())
        events, _, crash = load_journal(root / "events.jsonl")
        rows = [json.loads(line) for line in (root / "steps.jsonl").read_text().splitlines()]
        step = config["crash_step"]
        self.assertGreater(step, 0)
        self.assertEqual(crash["step"], step)
        self.assertEqual(crash["phase"], "after_apply_before_reply")
        recovery_events = events[crash["seq"] - 1:]
        expected_replay = list(range(step // config["checkpoint_interval"] * config["checkpoint_interval"] + 1, step + 1))
        self.assertEqual([row["event"] for row in recovery_events[:7 + len(expected_replay)]],
                         ["update_attempt", "crash_requested", "fault_observed"]
                         + ["update_replayed"] * len(expected_replay)
                         + ["actor_ready", "update_attempt", "update_deduplicated", "step_confirmed"])
        self.assertEqual([row["step"] for row in events if row["event"] == "update_replayed"], expected_replay)
        attempts = [row for row in events if row["event"] == "update_attempt" and row["step"] == step]
        self.assertEqual([(row["operation_id"], row["attempt"]) for row in attempts],
                         [(f"train-{step}", 1), (f"train-{step}", 2)])
        confirmations = [row for row in events if row["event"] == "step_confirmed"]
        self.assertEqual([row["step"] for row in confirmations], list(range(1, config["steps"] + 1)))
        ready = next(row for row in events if row["event"] == "actor_ready")
        self.assertNotEqual(crash["pid"], ready["pid"])
        source_pids = [source["pid"] for source in rows[0]["sources"]]
        for row in rows:
            self.assertEqual([source["pid"] for source in row["sources"]], source_pids)
            self.assertEqual(row["attempt"], 2 if row["step"] == step else 1)

        for checked_step in (step, step + 1):
            with self.subTest(step=checked_step), tempfile.TemporaryDirectory() as directory:
                state_path = root / f"states/step-{checked_step:06d}.pt"
                state = torch.load(state_path, weights_only=True)
                self.assertEqual(state["step"], checked_step)
                self.assertEqual(state["pid"], ready["pid"])
                self.assertEqual([source["position"] for source in state["sources"]],
                                 [checked_step * config["batch_size"]] * config["workers"])
                if checked_step == step:
                    self.assertEqual(tensor_digest(state["weights"]), crash["applied_state"]["weights_sha256"])
                    self.assertEqual(tensor_digest(state["momentum"]), crash["applied_state"]["momentum_sha256"])
                # Reuse the existing independent combined-batch verifier on a
                # prefix manifest and this step's snapshot as its final state.
                prefix = Path(directory)
                (prefix / "config.json").write_text(json.dumps({**config, "steps": checked_step}))
                (prefix / "steps.jsonl").write_text("\n".join(json.dumps(row) for row in rows[:checked_step]) + "\n")
                shutil.copyfile(state_path, prefix / "final-state.pt")
                self.assertEqual(verify(prefix, data_root=os.environ.get("RAY_RECOVERY_DATA_ROOT"))["status"], "passed")

        # This test does not publish the team's independent verification file.
        # Without that file the metrics tool must not claim verified recovery.
        metrics = analyze(root / "events.jsonl")
        self.assertEqual(metrics["status"], "unverified")
        self.assertIsNone(metrics["recovery_ms"])
        self.assertIsNone(metrics["next_new_step_ms"])
        self.assertIsNotNone(metrics["actor_ready_ms"])


if __name__ == "__main__":
    unittest.main()
