"""Recheck published snapshots and reject controlled corruptions of copies."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import platform
import shutil
import tempfile

import numpy as np
import torch
import torchvision

from .metrics import analyze, load_journal
from .model import tensor_digest
from .verify_steps import verify_steps


def _write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def audit_case(run_dir, output, *, data_root=None, corruption=None, step=None,
               failure_output=None):
    """Run the real reference on copies; keep original input hashes and reports.

    For weights/position, also change the matching journal/manifest fields so
    rejection cannot rely only on inconsistent copies or an old weight hash.
    A version corruption intentionally tests snapshot-to-confirmation identity.
    failure_output keeps diagnostics outside temporary report directories.
    """
    root, output = Path(run_dir).resolve(), Path(output).resolve()
    if output.is_relative_to(root):
        raise ValueError("Audit output must be outside the original run directory")
    config = json.loads((root / "config.json").read_text())
    steps = (config["crash_step"], config["crash_step"] + 1)
    if corruption not in (None, "weights", "momentum", "position", "version"):
        raise ValueError("Unknown corruption")
    if corruption is not None and step not in steps:
        raise ValueError("Corrupt one of the two critical steps")
    names = ["config.json", "events.jsonl", "steps.jsonl"] + [
        f"states/step-{number:06d}.pt" for number in steps
    ]
    original_hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                       for name in names}
    output.mkdir(parents=True, exist_ok=False)
    mutation = None
    with tempfile.TemporaryDirectory(prefix="verification-audit-") as directory:
        copy = Path(directory)
        for name in names:
            target = copy / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, target)
        if corruption is not None:
            state_path = copy / f"states/step-{step:06d}.pt"
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            rows = [json.loads(line) for line in (copy / "steps.jsonl").read_text().splitlines()]
            events, _, _ = load_journal(copy / "events.jsonl")
            mutation = {"kind": corruption, "step": step}
            if corruption in ("weights", "momentum"):
                name = sorted(state[corruption])[0]
                tensor = state[corruption][name].clone().contiguous()
                before = float(tensor.view(-1)[0])
                tensor.view(-1)[0] += 1
                state[corruption][name] = tensor
                mutation.update(tensor=name, element=0, before=before,
                                after=float(tensor.view(-1)[0]))
                if corruption == "weights":
                    rows[step - 1]["weights_sha256"] = tensor_digest(state["weights"])
            elif corruption == "position":
                source = state["sources"][0]
                before = source["position"]
                source["position"] += config["batch_size"]
                mutation.update(shard=source["shard"], before=before, after=source["position"])
                rows[step - 1]["sources"] = deepcopy(state["sources"])
                confirmation = next(row for row in events
                                    if row["event"] == "step_confirmed" and row["step"] == step)
                confirmation["sources"] = deepcopy(state["sources"])
            else:
                state["step"] += 1
                mutation.update(before=step, after=state["step"])
            torch.save(state, state_path)
            _write_rows(copy / "steps.jsonl", rows)
            _write_rows(copy / "events.jsonl", events)

        # A report is bound to the exact journal bytes, including synthetic changes.
        observed = []
        for number in steps:
            state = torch.load(copy / f"states/step-{number:06d}.pt",
                               map_location="cpu", weights_only=True)
            observed.append({"expected_step": number, "actual_step": state["step"],
                             "operation_id": state["operation_id"],
                             "source_progress": [
                                 {key: source[key] for key in ("shard", "position", "committed_step")}
                                 for source in state["sources"]],
                             "weights_sha256": tensor_digest(state["weights"]),
                             "momentum_sha256": tensor_digest(state["momentum"])})
        report = verify_steps(copy, output / "step-verification.json", data_root=data_root)
        metrics = analyze(copy / "events.jsonl", output / "step-verification.json")

    expected = [number != step if corruption else True for number in steps]
    actual = [check["passed"] for check in report["checks"]]
    error = None
    if corruption:
        failed = report["checks"][steps.index(step)]
        error = failed["diagnostics"].get("error_type")
        expected_error = "AssertionError" if corruption in ("weights", "momentum") else "ValueError"
        valid = (actual == expected and error == expected_error
                 and metrics["status"] == "verification_failed"
                 and metrics["recovery_ms"] is None and metrics["next_new_step_ms"] is None)
        if corruption == "position":
            valid = valid and failed["diagnostics"].get("error") == "Wrong source progress"
    else:
        valid = (actual == expected and metrics["status"] == "measured"
                 and metrics["recovery_ms"] is not None and metrics["next_new_step_ms"] is not None)
    unchanged = all(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
                    for name, digest in original_hashes.items())
    result = {"case_passed": valid and unchanged, "mutation": mutation,
              "synthetic_corruption": corruption is not None,
              "source_run_id": config["run_id"], "source_sha256": original_hashes,
              "observed_states": observed,
              "checked_steps": list(steps), "expected_checks": expected,
              "actual_checks": actual, "error_type": error,
              "verification": report, "metrics": metrics,
              "metrics_status": metrics["status"], "original_inputs_unchanged": unchanged}
    if not result["case_passed"]:
        failure_path = Path(failure_output) if failure_output is not None else output / "case.json"
        _write_json(failure_path, result)
        raise AssertionError(f"Unexpected audit result; see {failure_path}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New audit directory")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.run_dir.resolve()):
        parser.error("output must be outside the original run directory")
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads((args.run_dir / "config.json").read_text())
    negative_cases = {}
    with tempfile.TemporaryDirectory(prefix="verification-reports-") as directory:
        temporary = Path(directory)
        positive = audit_case(args.run_dir, temporary / "positive", data_root=args.data_root,
                              failure_output=args.output / "failed-case.json")
        # Preserve the standard write_verification output for the original journal.
        shutil.copyfile(temporary / "positive/step-verification.json",
                        args.output / "step-verification.json")
        _write_json(args.output / "metrics.json", positive["metrics"])
        for kind in ("weights", "momentum", "position", "version"):
            for step in (config["crash_step"], config["crash_step"] + 1):
                name = f"{kind}-{step}"
                case = audit_case(args.run_dir, temporary / name, data_root=args.data_root,
                                  corruption=kind, step=step,
                                  failure_output=args.output / "failed-case.json")
                negative_cases[name] = {key: case[key] for key in (
                    "mutation", "synthetic_corruption", "case_passed", "actual_checks",
                    "verification", "original_inputs_unchanged")}
                negative_cases[name]["metrics"] = {key: case["metrics"][key] for key in (
                    "status", "recovery_ms", "next_new_step_ms")}
                print(f"PASS {name}: corrupted step rejected, other step accepted", flush=True)
    code_hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                   for name in ("verification_audit.py", "verify_steps.py", "verify.py", "model.py", "metrics.py", "event_log.py")}
    _write_json(args.output / "audit.json", {
        "schema_version": 1, "status": "passed", "case_count": 1 + len(negative_cases),
        "source_run_id": config["run_id"], "source_sha256": positive["source_sha256"],
        "positive": {key: positive[key] for key in (
            "case_passed", "actual_checks", "observed_states", "original_inputs_unchanged")},
        "negative_cases": negative_cases, "checker_source_sha256": code_hashes,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "torch": torch.__version__, "torchvision": torchvision.__version__,
                        "numpy": np.__version__},
        "scope": "Offline verification of published snapshots; no new Ray training or fault run.",
    })
    print(f"PASS: {1 + len(negative_cases)} audit cases; reports saved to {args.output}")


if __name__ == "__main__":
    main()
