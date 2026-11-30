"""Восстановление версии 10 из checkpoint 8 и журнала, включая границы записи."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from ray_ps.parameter_server import ParameterServerState
from ray_ps.recovery_store import load_record, save_record


class ParameterServerRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.config = dict(seed=2026, learning_rate=0.01, momentum=0.9, workers=2)
        self.server = self.open_server()

    def open_server(self, **changes):
        return ParameterServerState(**{**self.config, **changes}, recovery_dir=self.root,
                                    checkpoint_interval=4)

    def results(self, step):
        return [{"step": step, "base_version": step - 1,
                 "batch": {"step": step, "shard": shard,
                           "batch_id": f"step-{step}:shard-{shard}", "indices": [step + shard]},
                 "gradients": {name: torch.full_like(parameter, (step + shard + index) / 100)
                               for index, (name, parameter) in enumerate(self.server.model.named_parameters())}}
                for shard in range(2)]

    def train(self, server, last_step):
        for step in range(server.step + 1, last_step + 1):
            server.apply(f"train-{step}", step, self.results(step))

    def assert_state_equal(self, actual, expected):
        self.assertEqual(actual.step, expected.step)
        torch.testing.assert_close(actual.model.state_dict(), expected.model.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(actual.optimizer.state_dict(), expected.optimizer.state_dict(), atol=0, rtol=0)
        self.assertEqual(actual.applied_operations, expected.applied_operations)

    def reference(self, step):
        reference = ParameterServerState(**self.config)
        self.train(reference, step)
        return reference

    def test_checkpoint8_replays_only9_and10_then_retry_and11_are_correct(self):
        self.train(self.server, 10)
        checkpoint = load_record(self.root / "checkpoint.pt")
        self.assertEqual(checkpoint["step"], 8)
        self.assertEqual(len(checkpoint["applied_operations"]), 8)
        self.assertIn("state", checkpoint["optimizer"])
        reference11 = self.reference(11)
        original_step = torch.optim.SGD.step
        with patch.object(torch.optim.SGD, "step", autospec=True, side_effect=original_step) as update:
            restored = self.open_server()
            self.assertEqual(update.call_count, 2)
            self.assertEqual(restored.recovery_status()["loaded_checkpoint_step"], 8)
            self.assertEqual(restored.replayed_updates,
                             [{"step": 9, "operation_id": "train-9"},
                              {"step": 10, "operation_id": "train-10"}])
            self.assert_state_equal(restored, self.server)
            with patch("ray_ps.parameter_server.save_record", side_effect=AssertionError("Retry wrote to disk")):
                reply = restored.apply("train-10", 10, self.results(10))
            self.assertTrue(reply["deduplicated"])
            self.assertEqual(update.call_count, 2)
            self.assert_state_equal(restored, self.server)
            restored.apply("train-11", 11, self.results(11))
            self.assertEqual(update.call_count, 3)
            self.assert_state_equal(restored, reference11)

    def test_checkpoint_itself_restores_ids_without_replay(self):
        self.train(self.server, 8)
        restored = self.open_server()
        self.assertEqual(restored.replayed_updates, [])
        self.assertTrue(restored.apply("train-8", 8, self.results(8))["deduplicated"])
        with self.assertRaisesRegex(ValueError, "different update"):
            restored.apply("train-1", 9, self.results(9))
        self.assert_state_equal(restored, self.server)

    def test_replayed_operation_rejects_changed_gradient_or_batch(self):
        self.train(self.server, 10)
        restored = self.open_server()
        for change in ("gradient", "batch"):
            with self.subTest(change=change):
                results = self.results(10)
                if change == "gradient":
                    next(iter(results[0]["gradients"].values())).add_(1)
                else:
                    results[0]["batch"]["batch_id"] = "another-batch"
                with self.assertRaisesRegex(ValueError, "different update"):
                    restored.apply("train-10", 10, results)
                self.assert_state_equal(restored, self.server)

    def test_initial_checkpoint_and_read_only_repeated_restore(self):
        self.train(self.server, 3)
        before = {str(path): path.read_bytes() for path in self.root.rglob("*.pt")}
        for _ in range(2):
            restored = self.open_server()
            self.assertEqual(restored.loaded_checkpoint_step, 0)
            self.assertEqual([row["step"] for row in restored.replayed_updates], [1, 2, 3])
            self.assert_state_equal(restored, self.server)
        self.assertEqual(before, {str(path): path.read_bytes() for path in self.root.rglob("*.pt")})

    def test_unpublished_update_and_checkpoint_temporary_files_are_ignored(self):
        self.train(self.server, 9)
        (self.root / "updates/step-000010.tmp").write_bytes(b"incomplete update")
        (self.root / "checkpoint.tmp").write_bytes(b"incomplete checkpoint")
        restored = self.open_server()
        self.assert_state_equal(restored, self.server)
        self.assertEqual([row["step"] for row in restored.replayed_updates], [9])
        restored.apply("train-10", 10, self.results(10))
        self.assert_state_equal(restored, self.reference(10))

    def test_failed_file_fsync_or_replace_never_applies_unpublished_update(self):
        self.train(self.server, 9)
        for failure in ("fsync", "replace"):
            with self.subTest(failure=failure):
                server = self.open_server()
                with patch(f"ray_ps.recovery_store.os.{failure}", side_effect=OSError("write failed")):
                    with self.assertRaises(OSError):
                        server.apply("train-10", 10, self.results(10))
                self.assert_state_equal(server, self.server)
                self.assertFalse((self.root / "updates/step-000010.pt").exists())
                with self.assertRaisesRegex(RuntimeError, "recreate server"):
                    server.apply("train-10", 10, self.results(10))
                self.assert_state_equal(self.open_server(), self.server)
        restored = self.open_server()
        restored.apply("train-10", 10, self.results(10))
        self.assert_state_equal(restored, self.reference(10))

    def test_directory_fsync_failure_after_publication_is_resolved_by_reload(self):
        self.train(self.server, 9)
        # File fsync succeeds; directory fsync fails after os.replace.
        with patch("ray_ps.recovery_store.os.fsync", side_effect=[None, OSError("directory fsync failed")]):
            with self.assertRaises(OSError):
                self.server.apply("train-10", 10, self.results(10))
        self.assertEqual(self.server.step, 9)
        self.assertTrue((self.root / "updates/step-000010.pt").exists())
        with self.assertRaises(RuntimeError):
            self.server.apply("train-10", 10, self.results(10))
        restored = self.open_server()
        self.assert_state_equal(restored, self.reference(10))
        self.assertTrue(restored.apply("train-10", 10, self.results(10))["deduplicated"])

    def test_durable_update_is_replayed_after_optimizer_failure(self):
        self.train(self.server, 9)
        original_step = self.server.optimizer.step

        def fail_after_changing_weights():
            original_step()
            raise RuntimeError("interrupted after SGD")

        with patch.object(self.server.optimizer, "step", side_effect=fail_after_changing_weights):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.server.apply("train-10", 10, self.results(10))
        self.assertTrue(self.server.needs_restore)
        self.assertEqual(self.server.step, 9)
        restored = self.open_server()
        self.assert_state_equal(restored, self.reference(10))
        self.assertTrue(restored.apply("train-10", 10, self.results(10))["deduplicated"])

    def test_failed_checkpoint_keeps_old_file_and_recovers_from_journal(self):
        self.train(self.server, 7)
        original_checkpoint = (self.root / "checkpoint.pt").read_bytes()
        original_replace = os.replace

        def fail_checkpoint(source, destination):
            if Path(destination).name == "checkpoint.pt":
                raise OSError("checkpoint publication failed")
            original_replace(source, destination)

        with patch("ray_ps.recovery_store.os.replace", side_effect=fail_checkpoint):
            with self.assertRaises(OSError):
                self.server.apply("train-8", 8, self.results(8))
        self.assertEqual((self.root / "checkpoint.pt").read_bytes(), original_checkpoint)
        self.assertTrue(self.server.needs_restore)
        restored = self.open_server()
        self.assertEqual(restored.loaded_checkpoint_step, 4)
        self.assertEqual([row["step"] for row in restored.replayed_updates], [5, 6, 7, 8])
        self.assert_state_equal(restored, self.reference(8))

    def test_corrupt_published_files_fail_instead_of_resetting_progress(self):
        self.train(self.server, 10)
        for relative in ("checkpoint.pt", "updates/step-000010.pt"):
            path = self.root / relative
            original = path.read_bytes()
            with self.subTest(path=relative):
                path.write_bytes(original[:len(original) // 2])
                with self.assertRaisesRegex(ValueError, "Cannot load recovery record"):
                    self.open_server()
                path.write_bytes(original)
                envelope = torch.load(path, weights_only=True)
                envelope["payload"] += b"corruption"
                torch.save(envelope, path)
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    self.open_server()
                path.write_bytes(original)

    def test_gap_wrong_base_version_and_foreign_record_are_rejected(self):
        self.train(self.server, 10)
        missing = self.root / "updates/step-000009.pt"
        original = missing.read_bytes()
        missing.unlink()
        with self.assertRaisesRegex(ValueError, "gap"):
            self.open_server()
        missing.write_bytes(original)
        path = self.root / "updates/step-000010.pt"
        record = load_record(path)
        for field, value in (("base_version", 8), ("store_id", "another-run")):
            with self.subTest(field=field):
                save_record(path, {**record, field: value})
                with self.assertRaisesRegex(ValueError, "gap, wrong version or foreign record"):
                    self.open_server()
        save_record(path, record)

    def test_missing_checkpoint_configuration_and_optimizer_corruption_are_rejected(self):
        self.train(self.server, 8)
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            self.open_server(learning_rate=0.02)
        path = self.root / "checkpoint.pt"
        checkpoint = load_record(path)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "without an initial checkpoint"):
            self.open_server()
        checkpoint["optimizer"]["state"] = {}
        save_record(path, checkpoint)
        with self.assertRaisesRegex(ValueError, "tensor names differ"):
            self.open_server()


if __name__ == "__main__":
    unittest.main()
