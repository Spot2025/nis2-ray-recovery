"""Сигнал after-apply и один управляемый сбой; события пишет только координатор."""

import asyncio
from copy import deepcopy

import ray


class AppliedSignalState:
    """One-shot signal. Async waiting leaves the actor free to accept send()."""

    def __init__(self):
        self.applied = asyncio.Event()
        self.payload = None

    async def send(self, payload):
        if self.payload is not None:
            raise ValueError("After-apply signal was already sent")
        self.payload = deepcopy(payload)
        self.applied.set()

    async def wait(self):
        await self.applied.wait()
        return deepcopy(self.payload)


AppliedSignal = ray.remote(num_cpus=0, max_restarts=0, max_task_retries=0)(AppliedSignalState)


def validate_recovery(status, *, old_pid, step, checkpoint_interval):
    checkpoint_step = step // checkpoint_interval * checkpoint_interval
    expected_replay = [{"step": replay_step, "operation_id": f"train-{replay_step}"}
                       for replay_step in range(checkpoint_step + 1, step + 1)]
    if (not status.get("enabled") or status.get("needs_restore")
            or type(status.get("pid")) is not int or status["pid"] <= 0 or status["pid"] == old_pid
            or status.get("step") != step or status.get("loaded_checkpoint_step") != checkpoint_step
            or not expected_replay or status.get("replayed_updates") != expected_replay):
        raise RuntimeError("Expected a new process restored from checkpoint and the exact journal suffix")


def apply_update(server, *, step, operation_id, results, events, expected_pid,
                 checkpoint_interval, signal=None, timeout=120):
    """Return (reply, attempt, fault details); never retry an unplanned error."""
    events.emit("update_attempt", step=step, operation_id=operation_id, attempt=1)
    pending = server.apply.remote(operation_id, step, results, failure_signal=signal)
    if signal is None:
        return ray.get(pending, timeout=timeout), 1, None

    reached = signal.wait.remote()
    ready, _ = ray.wait([pending, reached], num_returns=1, timeout=timeout)
    if not ready:
        raise TimeoutError("Server did not reach the after-apply barrier")
    if pending in ready:
        ray.get(pending)  # Surface the actual error if apply failed before reaching the barrier.
        raise RuntimeError("Server replied before the requested crash")
    proof = ray.get(reached)
    if (proof.get("step") != step or proof.get("operation_id") != operation_id
            or proof.get("model_version") != step or proof.get("pid") != expected_pid):
        raise RuntimeError("After-apply signal does not match the expected operation/process")
    # The actor's apply cannot return after sending the signal: it waits until killed.
    fault_id = f"ps-step-{step}"
    events.emit("crash_requested", fault_id=fault_id, step=step, target="parameter_server",
                pid=proof["pid"], phase="after_apply_before_reply", applied_state=proof)
    ray.kill(server, no_restart=False)
    try:
        ray.get(pending, timeout=timeout)
    except ray.exceptions.RayActorError as error:
        events.emit("fault_observed", fault_id=fault_id, error=str(error),
                    error_type=type(error).__name__)
    else:
        raise RuntimeError("The interrupted apply unexpectedly returned a reply")

    # Automatic retry is allowed only for this read while Ray starts the new process.
    status = ray.get(server.recovery_status.options(max_task_retries=-1).remote(), timeout=timeout)
    validate_recovery(status, old_pid=proof["pid"], step=step, checkpoint_interval=checkpoint_interval)
    for replayed in status["replayed_updates"]:
        events.emit("update_replayed", fault_id=fault_id, **replayed)
    events.emit("actor_ready", fault_id=fault_id, target="parameter_server", pid=status["pid"],
                model_version=status["step"], checkpoint_step=status["loaded_checkpoint_step"])

    events.emit("update_attempt", step=step, operation_id=operation_id, attempt=2)
    reply = ray.get(server.apply.remote(operation_id, step, results), timeout=timeout)
    if reply.get("step") != step or reply.get("operation_id") != operation_id or not reply.get("deduplicated"):
        raise RuntimeError("Restored server did not recognize the interrupted operation")
    events.emit("update_deduplicated", step=step, operation_id=operation_id, attempt=2)
    return reply, 2, {"fault_id": fault_id, "before_crash": proof, "after_restart": status}
