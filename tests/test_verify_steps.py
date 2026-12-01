"""Positive and deliberately corrupted snapshots from a completed recovery run."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import torch

from ray_ps.metrics import analyze
from ray_ps.verify_steps import verify_steps


@unittest.skipUnless(os.environ.get("RAY_RECOVERY_RUN_DIR"), "Set RAY_RECOVERY_RUN_DIR to a completed crash run")
class StepVerificationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(os.environ["RAY_RECOVERY_RUN_DIR"]).resolve()
        self.config = json.loads((self.root / "config.json").read_text())
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.copy = Path(self.directory.name)
        for name in ("config.json", "events.jsonl", "steps.jsonl"):
            shutil.copyfile(self.root / name, self.copy / name)
        (self.copy / "states").mkdir()
        for step in (self.config["crash_step"], self.config["crash_step"] + 1):
            name = f"states/step-{step:06d}.pt"
            shutil.copyfile(self.root / name, self.copy / name)
        self.snapshot = self.copy / f"states/step-{self.config['crash_step']:06d}.pt"
        self.proof = self.copy / "checks.json"

    def test_correct_snapshots_produce_measured_recovery(self):
        report = verify_steps(self.copy, self.proof)
        self.assertEqual([check["passed"] for check in report["checks"]], [True, True])
        metrics = analyze(self.copy / "events.jsonl", self.proof)
        self.assertEqual(metrics["status"], "measured")
        self.assertIsNotNone(metrics["next_new_step_ms"])

    def test_corrupted_momentum_is_rejected_without_changing_original(self):
        original = self.root / self.snapshot.relative_to(self.copy)
        digest = hashlib.sha256(original.read_bytes()).hexdigest()
        state = torch.load(self.snapshot, weights_only=True)
        next(iter(state["momentum"].values())).reshape(-1)[0] += 1
        torch.save(state, self.snapshot)
        report = verify_steps(self.copy, self.proof)
        self.assertEqual([check["passed"] for check in report["checks"]], [False, True])
        self.assertEqual(report["checks"][0]["diagnostics"]["error_type"], "AssertionError")
        metrics = analyze(self.copy / "events.jsonl", self.proof)
        self.assertEqual(metrics["status"], "verification_failed")
        self.assertIsNone(metrics["recovery_ms"])
        self.assertEqual(hashlib.sha256(original.read_bytes()).hexdigest(), digest)

    def test_snapshot_cannot_claim_another_confirmation(self):
        state = torch.load(self.snapshot, weights_only=True)
        state["confirmation_seq"] += 1
        torch.save(state, self.snapshot)
        report = verify_steps(self.copy, self.proof)
        self.assertFalse(report["checks"][0]["passed"])
        self.assertEqual(report["checks"][0]["diagnostics"]["error_type"], "ValueError")


if __name__ == "__main__":
    unittest.main()
