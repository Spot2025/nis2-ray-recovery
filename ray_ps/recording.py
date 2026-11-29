"""Снимки подтверждённых шагов для независимой проверки, не для восстановления."""

from copy import deepcopy

import torch

from .event_log import EventFormatError


def record_confirmed_step(events, *, step, operation_id, model_version, sources, snapshot):
    """Call after all replies, before starting the next training step.

    snapshot is a callback fetching the model state. The acknowledgement is
    timestamped before that extra RPC and disk I/O. The synchronous coordinator
    must not advance the model or sources until this function returns.
    A failed capture must fail the run; the caller records run_finished=failed.
    """
    if model_version != step:
        raise EventFormatError("Model reply belongs to another step")
    if (sorted(source["shard"] for source in sources) != sorted(events.source_ids)
            or any(source["committed_step"] != step for source in sources)):
        raise EventFormatError("Confirmation requires matching replies from all sources")
    state_ref = f"states/step-{step:06d}.pt"
    confirmation = events.emit(
        "step_confirmed", step=step, operation_id=operation_id,
        model_version=model_version, sources=sources, state_ref=state_ref,
    )
    state = snapshot()
    if state["step"] != step:
        raise EventFormatError("Snapshot belongs to another step")
    if "weights" not in state or "momentum" not in state:
        raise EventFormatError("Snapshot requires weights and optimizer momentum")
    state = {**state, "sources": deepcopy(sources), "run_id": events.run_id,
             "operation_id": operation_id, "confirmation_seq": confirmation["seq"]}
    destination = events.path.parent / state_ref
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as output:
        torch.save(state, output)
    return confirmation, state
