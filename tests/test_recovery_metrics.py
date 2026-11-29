"""Contract checks: timing boundaries, missing proof, retries and corrupt input."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ray_ps.event_log import EventFormatError, EventLog
from ray_ps.metrics import analyze, write_verification

ROOT = Path(__file__).resolve().parents[1]


class RecoveryMetricsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.events = Path(self.directory.name) / "events.jsonl"
        self.proof = Path(self.directory.name) / "checks.json"
        self.rows = [json.loads(line) for line in
                     (ROOT / "examples/metrics-lost-reply.synthetic.jsonl").read_text().splitlines()]
        self.checks = json.loads((ROOT / "examples/metrics-verification.synthetic.json").read_text())
        self.write()

    def write(self, rebind=True):
        raw = ("\n".join(json.dumps(row) for row in self.rows) + "\n").encode()
        self.events.write_bytes(raw)
        if rebind:
            self.checks["events_sha256"] = hashlib.sha256(raw).hexdigest()
        self.proof.write_text(json.dumps(self.checks))

    def test_recovery_is_completed_step_not_actor_readiness(self):
        result = analyze(self.events, self.proof)
        self.assertEqual(result["status"], "measured")
        self.assertEqual(result["data_kind"], "synthetic")
        self.assertEqual(result["actor_ready_ms"], 300)
        self.assertEqual(result["recovery_ms"], 500)
        self.assertEqual(result["next_new_step_ms"], 650)
        self.assertEqual(result["confirmed_step"], 10)
        self.assertEqual(result["observed_repeated_update_attempts"], 1)
        self.assertEqual(result["observed_replayed_updates"], 2)
        self.assertEqual(result["observed_deduplicated_requests"], 1)

    def test_no_proof_does_not_claim_success(self):
        result = analyze(self.events)
        self.assertEqual(result["status"], "unverified")
        self.assertIsNone(result["recovery_ms"])
        self.assertEqual(result["actor_ready_ms"], 300)

    def test_later_verified_step_cannot_hide_unchecked_first_step(self):
        self.checks["checks"].pop(0)
        self.write()
        result = analyze(self.events, self.proof)
        self.assertEqual(result["status"], "unverified")
        self.assertIsNone(result["recovery_ms"])

    def test_partial_proof_does_not_claim_the_next_step_is_correct(self):
        self.checks["checks"].pop()
        self.write()
        result = analyze(self.events, self.proof)
        self.assertEqual(result["recovery_ms"], 500)
        self.assertIsNone(result["next_new_step_ms"])
        self.assertEqual(result["unverified_confirmations"], 1)

    def test_incorrect_state_withholds_recovery_measurement(self):
        self.checks["checks"][0]["passed"] = False
        self.write()
        result = analyze(self.events, self.proof)
        self.assertEqual(result["status"], "verification_failed")
        self.assertIsNone(result["recovery_ms"])

    def test_stale_or_wrong_verification_is_rejected(self):
        for field, value in [("events_sha256", "0" * 64), ("run_id", "another-run")]:
            with self.subTest(field=field):
                original = self.checks[field]
                self.checks[field] = value
                self.write(rebind=False)
                with self.assertRaises(EventFormatError):
                    analyze(self.events, self.proof)
                self.checks[field] = original
        self.checks["checks"][0]["state_ref"] = "wrong-state"
        self.write()
        with self.assertRaises(EventFormatError):
            analyze(self.events, self.proof)

    def test_mixed_clocks_reordering_and_wrong_types_are_rejected(self):
        mutations = [("clock_id", "actor-clock"), ("seq", 2),
                     ("ts_ns", 0), ("ts_ns", "110000000"), ("schema_version", True)]
        for field, value in mutations:
            with self.subTest(field=field, value=value):
                original = self.rows[3][field]
                self.rows[3][field] = value
                self.write()
                with self.assertRaises(EventFormatError):
                    analyze(self.events, self.proof)
                self.rows[3][field] = original

    def test_both_source_replies_are_required(self):
        self.rows[9]["sources"].pop()
        self.write()
        with self.assertRaises(EventFormatError):
            analyze(self.events, self.proof)

    def test_sources_must_have_confirmed_the_model_step(self):
        self.rows[9]["sources"][0]["committed_step"] = 9
        self.write()
        with self.assertRaises(EventFormatError):
            analyze(self.events, self.proof)

    def test_retry_must_not_be_logged_as_another_logical_completion(self):
        self.rows[11] = {**copy.deepcopy(self.rows[9]), "seq": 11, "ts_ns": 750000000}
        self.write()
        with self.assertRaises(EventFormatError):
            analyze(self.events, self.proof)

    def test_retry_must_keep_the_original_operation_id(self):
        self.rows[7].update(operation_id="new-id-for-retry", attempt=1)
        self.write()
        with self.assertRaises(EventFormatError):
            analyze(self.events, self.proof)

    def test_crash_request_without_a_new_process_is_not_recovery(self):
        self.rows[6]["pid"] = self.rows[2]["pid"]
        self.write()
        result = analyze(self.events, self.proof)
        self.assertEqual(result["reason"], "restart_not_confirmed_before_step")
        self.assertIsNone(result["recovery_ms"])
        self.rows[6] = {**self.rows[3], "seq": 6, "ts_ns": 400000000}
        self.write()
        result = analyze(self.events, self.proof)
        self.assertEqual(result["reason"], "restart_not_confirmed_before_step")
        self.assertIsNone(result["recovery_ms"])

    def test_missing_interrupted_step_cannot_be_replaced_by_next_step(self):
        self.rows.pop(9)
        for seq, row in enumerate(self.rows):
            row["seq"] = seq
        self.checks["checks"] = [{**self.checks["checks"][1], "confirmation_seq": 10}]
        self.write()
        result = analyze(self.events, self.proof)
        self.assertEqual(result["reason"], "missing_confirmation_for_interrupted_step")
        self.assertIsNone(result["recovery_ms"])

    def test_crash_after_completed_step_measures_the_next_step(self):
        self.rows[9]["ts_ns"] = 95000000
        # Step 10 had already been acknowledged before the crash; no retry.
        self.rows = (self.rows[:2] + [self.rows[9]] + self.rows[2:7]
                     + self.rows[10:])
        for seq, row in enumerate(self.rows):
            row["seq"] = seq
        self.checks["checks"][0]["confirmation_seq"] = 2
        self.checks["checks"][1]["confirmation_seq"] = 9
        self.write()
        result = analyze(self.events, self.proof)
        self.assertEqual(result["status"], "measured")
        self.assertEqual(result["confirmed_step"], 11)
        self.assertEqual(result["recovery_ms"], 650)
        self.assertEqual(result["next_new_step_ms"], 650)

    def test_timeout_or_truncated_run_has_no_successful_measurement(self):
        self.rows[-1]["outcome"] = "timeout"
        self.write()
        result = analyze(self.events, self.proof)
        self.assertEqual(result["status"], "run_failed")
        self.assertIsNone(result["recovery_ms"])
        self.rows.pop()
        self.write()
        result = analyze(self.events, self.proof)
        self.assertEqual(result["reason"], "missing_run_finished")
        self.assertIsNone(result["recovery_ms"])

    def test_two_faults_are_not_silently_combined(self):
        self.rows[3] = {**copy.deepcopy(self.rows[2]), "seq": 3, "ts_ns": 110000000, "fault_id": "f2"}
        self.write()
        with self.assertRaises(EventFormatError):
            analyze(self.events, self.proof)

    def test_cli_writes_report_and_preserves_existing_output(self):
        output = self.events.parent / "report.json"
        command = [sys.executable, "-m", "ray_ps.metrics", "--events", str(self.events),
                   "--verification", str(self.proof), "--output", str(output)]
        first = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertIn("synthetic", first.stdout)
        report_bytes = output.read_bytes()
        second = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(second.returncode, 2)
        self.assertEqual(output.read_bytes(), report_bytes)

    def test_checker_helper_binds_results_without_changing_failures(self):
        output = self.events.parent / "generated-checks.json"
        self.checks["checks"][0]["passed"] = False
        self.checks["checks"][0]["diagnostics"] = {"error": "wrong momentum"}
        report = write_verification(self.events, output, checker="unit-test",
                                    checks=self.checks["checks"])
        self.assertEqual(report["events_sha256"], hashlib.sha256(self.events.read_bytes()).hexdigest())
        self.assertEqual(report["checks"][0]["diagnostics"]["error"], "wrong momentum")
        self.assertEqual(analyze(self.events, output)["status"], "verification_failed")
        with self.assertRaises(FileExistsError):
            write_verification(self.events, output, checker="unit-test", checks=[])

    def test_checker_helper_rejects_mismatched_state(self):
        output = self.events.parent / "generated-checks.json"
        self.checks["checks"][0]["state_ref"] = "another-state.pt"
        with self.assertRaises(EventFormatError):
            write_verification(self.events, output, checker="unit-test", checks=self.checks["checks"])
        self.assertFalse(output.exists())

    def test_checker_helper_requires_finished_journal(self):
        self.rows.pop()
        self.write()
        with self.assertRaises(EventFormatError):
            write_verification(self.events, self.events.parent / "generated-checks.json",
                               checker="unit-test", checks=self.checks["checks"])

    def test_no_fault_has_no_recovery_but_still_reports_a_failed_run(self):
        self.rows = [self.rows[index] for index in (0, 1, 9, 10, 11, 12)]
        for seq, row in enumerate(self.rows):
            row["seq"] = seq
        self.write()
        self.assertEqual(analyze(self.events)["reason"], "no_crash_requested")
        self.rows[-1]["outcome"] = "timeout"
        self.write()
        result = analyze(self.events)
        self.assertEqual(result["status"], "run_failed")
        self.assertEqual(result["reason"], "timeout")
        self.assertIsNone(result["recovery_ms"])


class EventWriterTests(unittest.TestCase):
    def test_writer_assigns_order_and_one_clock_without_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            ticks = iter([100, 200])
            with EventLog(path, run_id="test", source_ids=[0, 1],
                          data_kind="synthetic", clock=lambda: next(ticks)) as log:
                end = log.emit("run_finished", outcome="completed")
                self.assertEqual(end["seq"], 1)
                with self.assertRaises(EventFormatError):
                    log.emit("actor_ready")
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([row["ts_ns"] for row in rows], [100, 200])
            self.assertEqual(len({row["clock_id"] for row in rows}), 1)
            with self.assertRaises(FileExistsError):
                EventLog(path, run_id="test", source_ids=[0, 1])

    def test_writer_rejects_foreign_timestamp_and_backwards_clock(self):
        with tempfile.TemporaryDirectory() as directory:
            ticks = iter([200, 100])
            with EventLog(Path(directory) / "events.jsonl", run_id="test", source_ids=[0],
                          clock=lambda: next(ticks)) as log:
                with self.assertRaises(EventFormatError):
                    log.emit("run_finished", outcome="completed", ts_ns=10)
                with self.assertRaises(EventFormatError):
                    log.emit("run_finished", outcome="completed")


if __name__ == "__main__":
    unittest.main()
