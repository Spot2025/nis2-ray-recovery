"""Проверка checkpoint 8 → replay 9–10 → повтор train-10 → шаг 11 без падения процесса."""

import argparse
import json
import platform
from pathlib import Path

import torch

from .model import tensor_digest
from .parameter_server import ParameterServerState


def synthetic_results(server, step):
    """Known nonzero gradients exercise SGD and momentum without MNIST."""
    return [{"step": step, "base_version": step - 1,
             "batch": {"step": step, "shard": shard,
                       "batch_id": f"step-{step}:shard-{shard}"},
             "gradients": {name: torch.full_like(parameter, (step + shard + index) / 100)
                           for index, (name, parameter) in enumerate(server.model.named_parameters())}}
            for shard in range(server.workers)]


def assert_same_state(actual, expected):
    if actual["step"] != expected["step"]:
        raise AssertionError("Model versions differ")
    for field in ("weights", "momentum"):
        torch.testing.assert_close(actual[field], expected[field], rtol=0, atol=0)


def state_digests(state):
    return {"step": state["step"], "weights_sha256": tensor_digest(state["weights"]),
            "momentum_sha256": tensor_digest(state["momentum"])}


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    config = dict(seed=2026, learning_rate=0.01, momentum=0.9, workers=2)
    server = ParameterServerState(**config, recovery_dir=output / "recovery", checkpoint_interval=4)
    for step in range(1, 11):
        results = synthetic_results(server, step)
        server.apply(f"train-{step}", step, results)
    step10_request = results
    before = server.snapshot()
    torch.save(before, output / "before-reload-step-10.pt")
    del server  # Object recreation only: the Python process remains alive.

    restored = ParameterServerState(**config, recovery_dir=output / "recovery", checkpoint_interval=4)
    recovery = restored.recovery_status()
    if (recovery["loaded_checkpoint_step"] != 8
            or [row["step"] for row in recovery["replayed_updates"]] != [9, 10]):
        raise AssertionError("Expected checkpoint 8 and exactly two replayed updates")
    after = restored.snapshot()
    assert_same_state(after, before)
    retry = restored.apply("train-10", 10, step10_request)
    if not retry["deduplicated"] or retry["step"] != 10:
        raise AssertionError("train-10 was not recognized after reload")
    assert_same_state(restored.snapshot(), after)
    torch.save(after, output / "restored-step-10.pt")

    restored.apply("train-11", 11, synthetic_results(restored, 11))
    final = restored.snapshot()
    torch.save(final, output / "continued-step-11.pt")
    reference = ParameterServerState(**config)
    for step in range(1, 12):
        reference.apply(f"train-{step}", step, synthetic_results(reference, step))
    assert_same_state(final, reference.snapshot())
    report = {
        "status": "passed", "scenario": "checkpoint_replay_object_recreation",
        "data_kind": "synthetic", "config": {**config, "checkpoint_interval": 4},
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "platform": platform.platform()},
        "recovery": recovery, "retry_deduplicated": retry["deduplicated"],
        "step10_matches_before_reload": True, "retry_preserves_step10": True,
        "step11_matches_no_retry": True, "step10": state_digests(after), "step11": state_digests(final),
        "limitations": "Artificial gradients; same-process object recreation; shared implementation for "
                       "comparison; no Ray crash, MNIST, DataShard or independent verification",
    }
    (output / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for this demo")
    args = parser.parse_args()
    print(json.dumps(run(args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
