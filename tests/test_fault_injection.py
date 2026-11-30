"""Сигнал без sleep, проверка рестарта и отказ от сбоя до достижения нужной точки."""

import asyncio
from contextlib import redirect_stderr
from copy import deepcopy
import io
import unittest
from unittest.mock import MagicMock, patch

from ray_ps.fault_injection import AppliedSignalState, apply_update, validate_recovery
from ray_ps.pilot import main


class AppliedSignalTests(unittest.IsolatedAsyncioTestCase):
    async def test_waiting_does_not_prevent_sending(self):
        signal = AppliedSignalState()
        started = asyncio.Event()

        async def wait():
            started.set()
            return await signal.wait()

        waiter = asyncio.create_task(wait())
        await started.wait()
        self.assertFalse(waiter.done())
        await signal.send({"step": 10, "pid": 100})
        self.assertEqual(await asyncio.wait_for(waiter, timeout=1), {"step": 10, "pid": 100})

    async def test_signal_is_retained_isolated_and_single_use(self):
        signal = AppliedSignalState()
        payload = {"step": 10}
        await signal.send(payload)
        payload["step"] = 11
        reply = await signal.wait()
        self.assertEqual(reply["step"], 10)
        reply["step"] = 12
        self.assertEqual((await signal.wait())["step"], 10)
        with self.assertRaises(ValueError):
            await signal.send({"step": 11})


class FaultInjectionTests(unittest.TestCase):
    def test_readiness_requires_new_pid_and_exact_replay(self):
        status = {"enabled": True, "needs_restore": False, "pid": 200, "step": 10,
                  "loaded_checkpoint_step": 8,
                  "replayed_updates": [{"step": 9, "operation_id": "train-9"},
                                       {"step": 10, "operation_id": "train-10"}]}
        validate_recovery(status, old_pid=100, step=10, checkpoint_interval=4)
        for field, value in (("pid", 100), ("step", 9), ("loaded_checkpoint_step", 10),
                             ("enabled", False), ("needs_restore", True),
                             ("replayed_updates", []),
                             ("replayed_updates", list(reversed(status["replayed_updates"])))):
            with self.subTest(field=field, value=value):
                corrupt = {**deepcopy(status), field: value}
                with self.assertRaises(RuntimeError):
                    validate_recovery(corrupt, old_pid=100, step=10, checkpoint_interval=4)

    def prepare(self):
        server, signal, events = MagicMock(), MagicMock(), MagicMock()
        return server, signal, events, dict(step=10, operation_id="train-10", results=[],
                                           events=events, expected_pid=100,
                                           checkpoint_interval=4, signal=signal, timeout=1)

    def test_timeout_before_signal_never_requests_a_crash_or_retry(self):
        server, signal, events, kwargs = self.prepare()
        with patch("ray_ps.fault_injection.ray.wait", return_value=([], [])), \
                patch("ray_ps.fault_injection.ray.kill") as kill:
            with self.assertRaises(TimeoutError):
                apply_update(server, **kwargs)
            kill.assert_not_called()
        self.assertEqual([call.args[0] for call in events.emit.call_args_list], ["update_attempt"])
        server.apply.remote.assert_called_once()

    def test_apply_error_before_signal_is_propagated_without_injection(self):
        server, signal, events, kwargs = self.prepare()
        with patch("ray_ps.fault_injection.ray.wait", return_value=([server.apply.remote.return_value], [])), \
                patch("ray_ps.fault_injection.ray.get", side_effect=ValueError("bad gradient")), \
                patch("ray_ps.fault_injection.ray.kill") as kill:
            with self.assertRaisesRegex(ValueError, "bad gradient"):
                apply_update(server, **kwargs)
            kill.assert_not_called()
        self.assertEqual([call.args[0] for call in events.emit.call_args_list], ["update_attempt"])

    def test_foreign_signal_never_requests_a_crash(self):
        server, signal, events, kwargs = self.prepare()
        with patch("ray_ps.fault_injection.ray.wait", return_value=([signal.wait.remote.return_value], [])), \
                patch("ray_ps.fault_injection.ray.get", return_value={"step": 9, "pid": 999}), \
                patch("ray_ps.fault_injection.ray.kill") as kill:
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                apply_update(server, **kwargs)
            kill.assert_not_called()

    def test_invalid_crash_configuration_fails_before_dataset_or_ray_start(self):
        configurations = [[], ["--checkpoint-interval", "4", "--steps", "10"],
                          ["--checkpoint-interval", "5"], ["--checkpoint-interval", "-1"]]
        for extra in configurations:
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), \
                    patch("sys.argv", ["pilot", "--output", "unused", "--crash-step", "10", *extra]), \
                    patch("ray_ps.pilot.MNIST") as dataset, patch("ray_ps.pilot.ray.init") as initialize:
                with self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)
                dataset.assert_not_called()
                initialize.assert_not_called()


if __name__ == "__main__":
    unittest.main()
