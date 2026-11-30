"""Повтор train-10 сохраняет состояние; train-11 совпадает с проходом без повтора."""

import copy
import unittest
from unittest.mock import patch

import torch

from ray_ps.parameter_server import ParameterServerState


class ParameterServerTests(unittest.TestCase):
    def setUp(self):
        self.server = ParameterServerState(seed=2026, learning_rate=0.01, momentum=0.9, workers=2)
        for step in range(1, 10):
            self.server.apply(f"train-{step}", step, self.results(step))
        self.step10 = self.results(10)

    def results(self, step):
        # Nonzero, changing gradients exercise both weights and SGD momentum.
        return [{
            "step": step, "base_version": step - 1,
            "batch": {"step": step, "shard": shard,
                      "batch_id": f"step-{step}:shard-{shard}",
                      "indices": [step * 2 + shard]},
            "attempt": 1, "pid": 100 + shard, "loss": 0.5, "duration_ns": 10,
            "gradients": {name: torch.full_like(parameter, (step + shard + index) / 100)
                          for index, (name, parameter) in enumerate(self.server.model.named_parameters())},
        } for shard in range(2)]

    def assert_tensors_equal(self, actual, expected):
        self.assertEqual(set(actual), set(expected))
        for name in expected:
            torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)

    def assert_state_equal(self, actual, expected):
        self.assertEqual(actual["step"], expected["step"])
        self.assert_tensors_equal(actual["weights"], expected["weights"])
        self.assert_tensors_equal(actual["momentum"], expected["momentum"])

    def test_train10_retry_does_not_call_optimizer_or_change_state(self):
        with patch.object(self.server.optimizer, "step", wraps=self.server.optimizer.step) as update:
            first = self.server.apply("train-10", 10, self.step10)
            before_retry = self.server.snapshot()
            retry = self.server.apply("train-10", 10, copy.deepcopy(self.step10))
            self.assertEqual(update.call_count, 1)
        self.assertFalse(first["deduplicated"])
        self.assertTrue(retry["deduplicated"])
        self.assertEqual(retry["operation_id"], "train-10")
        self.assertEqual(retry["step"], 10)
        self.assert_tensors_equal(retry["weights"], first["weights"])
        self.assert_state_equal(self.server.snapshot(), before_retry)

    def test_train11_matches_run_without_retry(self):
        reference = ParameterServerState(seed=2026, learning_rate=0.01, momentum=0.9, workers=2)
        for step in range(1, 12):
            reference.apply(f"train-{step}", step, self.results(step))
        self.server.apply("train-10", 10, self.step10)
        self.server.apply("train-10", 10, self.step10)
        reply = self.server.apply("train-11", 11, self.results(11))
        self.assertFalse(reply["deduplicated"])
        self.assert_state_equal(self.server.snapshot(), reference.snapshot())

    def test_retry_ignores_result_order_and_diagnostic_fields(self):
        self.server.apply("train-10", 10, self.step10)
        retry = copy.deepcopy(list(reversed(self.step10)))
        for result in retry:
            result.update(attempt=2, pid=999, duration_ns=20, loss=0.6)
        self.assertTrue(self.server.apply("train-10", 10, retry)["deduplicated"])

    def test_conflicting_retry_does_not_change_state(self):
        self.server.apply("train-10", 10, self.step10)
        before = self.server.snapshot()
        for field in ("gradient", "batch_id", "indices", "base_version", "batch_step"):
            with self.subTest(field=field):
                conflicting = copy.deepcopy(self.step10)
                if field == "gradient":
                    next(iter(conflicting[0]["gradients"].values())).add_(1)
                elif field == "batch_id":
                    conflicting[0]["batch"]["batch_id"] = "other-batch"
                elif field == "indices":
                    conflicting[0]["batch"]["indices"] = [999]
                elif field == "batch_step":
                    conflicting[0]["batch"]["step"] = 9
                else:
                    conflicting[0][field] = 8
                with self.assertRaises(ValueError):
                    self.server.apply("train-10", 10, conflicting)
                self.assert_state_equal(self.server.snapshot(), before)

    def test_step10_with_a_new_id_is_not_another_update(self):
        self.server.apply("train-10", 10, self.step10)
        before = self.server.snapshot()
        with self.assertRaisesRegex(ValueError, "Unexpected step"):
            self.server.apply("another-id", 10, self.step10)
        self.assert_state_equal(self.server.snapshot(), before)

    def test_old_id_cannot_be_reused_for_a_new_step(self):
        before = self.server.snapshot()
        with self.assertRaisesRegex(ValueError, "different update"):
            self.server.apply("train-1", 10, self.step10)
        self.assert_state_equal(self.server.snapshot(), before)

    def test_old_retry_cannot_return_weights_from_a_later_step(self):
        before = self.server.snapshot()
        with self.assertRaisesRegex(ValueError, "Only the latest step"):
            self.server.apply("train-1", 1, self.results(1))
        self.assert_state_equal(self.server.snapshot(), before)

    def test_missing_duplicate_shards_and_out_of_order_step_are_rejected(self):
        duplicate = copy.deepcopy(self.step10)
        duplicate[1] = copy.deepcopy(duplicate[0])
        before = self.server.snapshot()
        for step, results in ((10, self.step10[:1]), (10, duplicate), (11, self.results(11))):
            with self.subTest(step=step, shards=[result["batch"]["shard"] for result in results]):
                with self.assertRaises(ValueError):
                    self.server.apply(f"train-{step}", step, results)
                self.assert_state_equal(self.server.snapshot(), before)

    def test_reply_weights_do_not_alias_server_state(self):
        first = self.server.apply("train-10", 10, self.step10)
        before = self.server.snapshot()
        next(iter(first["weights"].values())).add_(100)
        retry = self.server.apply("train-10", 10, self.step10)
        self.assert_tensors_equal(retry["weights"], before["weights"])
        self.assert_state_equal(self.server.snapshot(), before)


if __name__ == "__main__":
    unittest.main()
