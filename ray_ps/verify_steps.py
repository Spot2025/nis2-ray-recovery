"""Проверка двух критических снимков существующим последовательным эталоном."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tempfile

import torch

from .metrics import load_journal, write_verification
from .verify import verify


def verify_steps(run_dir, output, data_root=None):
    root = Path(run_dir).resolve()
    config = json.loads((root / "config.json").read_text())
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text().splitlines()]
    events, events_sha256, crash = load_journal(root / "events.jsonl")
    if crash is None or events[-1].get("outcome") != "completed":
        raise ValueError("A completed recovery run is required")
    if config["run_id"] != events[0]["run_id"] or config["crash_step"] != crash["step"]:
        raise ValueError("Configuration and journal refer to different runs or faults")
    checks = []
    for step in (crash["step"], crash["step"] + 1):
        confirmation = next(item for item in events
                            if item["event"] == "step_confirmed" and item["step"] == step)
        diagnostics = {"scope": "Independent combined-batch SGD for this prefix, plus event/state/manifest identity"}
        try:
            state_path = (root / confirmation["state_ref"]).resolve()
            if not state_path.is_relative_to(root):
                raise ValueError("Snapshot must be inside the run directory")
            state_bytes = state_path.read_bytes()
            diagnostics["state_sha256"] = hashlib.sha256(state_bytes).hexdigest()
            state = torch.load(io.BytesIO(state_bytes), map_location="cpu", weights_only=True)
            row = rows[step - 1]
            for field in ("run_id", "operation_id"):
                if state[field] != confirmation[field]:
                    raise ValueError(f"Snapshot {field} differs from confirmation")
            if state["operation_id"] != row["operation_id"]:
                raise ValueError("Snapshot operation_id differs from manifest")
            if (state["step"] != step or state["confirmation_seq"] != confirmation["seq"]
                    or row["confirmation_seq"] != confirmation["seq"]
                    or row["state_ref"] != confirmation["state_ref"]
                    or state["sources"] != confirmation["sources"]
                    or state["sources"] != row["sources"]):
                raise ValueError("Snapshot, event and manifest do not identify the same completed step")
            with tempfile.TemporaryDirectory() as directory:
                prefix = Path(directory)
                (prefix / "config.json").write_text(json.dumps({**config, "steps": step}))
                (prefix / "steps.jsonl").write_text("\n".join(json.dumps(item) for item in rows[:step]) + "\n")
                (prefix / "final-state.pt").write_bytes(state_bytes)
                diagnostics["reference_result"] = verify(prefix, data_root=data_root)
            passed = diagnostics["reference_result"]["status"] == "passed"
        except Exception as error:
            passed = False
            diagnostics.update(error_type=type(error).__name__, error=str(error))
        checks.append({"confirmation_seq": confirmation["seq"],
                       "state_ref": confirmation["state_ref"], "passed": passed,
                       "diagnostics": diagnostics})
    if load_journal(root / "events.jsonl")[1] != events_sha256:
        raise ValueError("Journal changed during verification")
    code = Path(__file__).read_bytes() + Path(__file__).with_name("verify.py").read_bytes()
    return write_verification(
        root / "events.jsonl", output,
        checker=f"ray_ps.verify_steps/v1+verify;code_sha256={hashlib.sha256(code).hexdigest()}",
        checks=checks,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New report; existing files are preserved")
    parser.add_argument("--data-root", type=Path, help="Override the dataset path recorded on another machine")
    args = parser.parse_args()
    report = verify_steps(args.run_dir, args.output, args.data_root)
    for check in report["checks"]:
        status = "PASS" if check["passed"] else "FAIL"
        print(f"{status}: {check['state_ref']} (confirmation_seq={check['confirmation_seq']})")
        if not check["passed"]:
            print(check["diagnostics"])
    print(f"Verification saved: {args.output}")
    return 0 if all(check["passed"] for check in report["checks"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
