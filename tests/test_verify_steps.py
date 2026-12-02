"""Positive and deliberately corrupted snapshots from a completed recovery run."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import torch

from ray_ps.metrics import analyze
from ray_ps.verify_steps import verify_steps
from ray_ps.verification_audit import audit_case


@unittest.skipUnless(os.environ.get("RAY_RECOVERY_RUN_DIR"), "Set RAY_RECOVERY_RUN_DIR to a completed crash run")
class StepVerificationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(os.environ["RAY_RECOVERY_RUN_DIR"]).resolve()
        self.config = json.loads((self.root / "config.json").read_text())
        self.data_root = os.environ.get("RAY_RECOVERY_DATA_ROOT")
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
        report = verify_steps(self.copy, self.proof, data_root=self.data_root)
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
        report = verify_steps(self.copy, self.proof, data_root=self.data_root)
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
        report = verify_steps(self.copy, self.proof, data_root=self.data_root)
        self.assertFalse(report["checks"][0]["passed"])
        self.assertEqual(report["checks"][0]["diagnostics"]["error_type"], "ValueError")

    def test_matching_snapshot_and_event_ids_cannot_disagree_with_manifest(self):
        step = self.config["crash_step"]
        other_id = f"different-operation-{step}"
        events = [json.loads(line) for line in (self.copy / "events.jsonl").read_text().splitlines()]
        for event in events:
            if event.get("step") == step and "operation_id" in event:
                event["operation_id"] = other_id
        (self.copy / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
        state = torch.load(self.snapshot, weights_only=True)
        state["operation_id"] = other_id
        torch.save(state, self.snapshot)
        # Keep the manifest's original train-N ID while snapshot/event agree.
        report = verify_steps(self.copy, self.proof, data_root=self.data_root)
        self.assertEqual([check["passed"] for check in report["checks"]], [False, True])
        self.assertEqual(report["checks"][0]["diagnostics"]["error"],
                         "Snapshot operation_id differs from manifest")
        metrics = analyze(self.copy / "events.jsonl", self.proof)
        self.assertEqual(metrics["status"], "verification_failed")
        self.assertIsNone(metrics["recovery_ms"])
        self.assertIsNone(metrics["next_new_step_ms"])

    def test_cli_keeps_failed_case_after_temporary_directory_cleanup(self):
        output = self.copy / "failed-audit"
        process = subprocess.run([
            sys.executable, "-m", "ray_ps.verification_audit",
            "--run-dir", str(self.root), "--data-root", str(self.copy / "missing-data"),
            "--output", str(output),
        ], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
        self.assertNotEqual(process.returncode, 0)
        diagnostic = output / "failed-case.json"
        self.assertTrue(diagnostic.is_file(), process.stderr)
        report = json.loads(diagnostic.read_text())
        self.assertFalse(report["case_passed"])
        self.assertEqual(report["actual_checks"], [False, False])
        self.assertEqual(report["metrics_status"], "verification_failed")
        self.assertIn(str(diagnostic), process.stderr.splitlines()[-1])
        self.assertFalse((output / "audit.json").exists())

    def _check_both_steps(self, corruption):
        for step in (self.config["crash_step"], self.config["crash_step"] + 1):
            with self.subTest(corruption=corruption, step=step):
                result = audit_case(self.root, self.copy / f"audit-{corruption}-{step}",
                                    data_root=self.data_root, corruption=corruption, step=step)
                self.assertTrue(result["case_passed"])
                self.assertEqual(result["actual_checks"],
                                 [number != step for number in (self.config["crash_step"], self.config["crash_step"] + 1)])
                self.assertTrue(result["original_inputs_unchanged"])

    def test_wrong_weights_are_rejected_even_with_matching_manifest_hash(self):
        self._check_both_steps("weights")

    def test_wrong_momentum_is_rejected_at_each_critical_step(self):
        self._check_both_steps("momentum")

    def test_consistently_wrong_source_position_is_rejected_by_reference(self):
        self._check_both_steps("position")

    def test_wrong_snapshot_version_is_rejected_at_each_critical_step(self):
        self._check_both_steps("version")


if __name__ == "__main__":
    unittest.main()
