"""Recovery-time calculation from coordinator events and independent checks."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from .event_log import EventFormatError, require_int, require_text, validate_event


def validate_journal(rows):
    if not rows or rows[0].get("event") != "run_started":
        raise EventFormatError("Journal must begin with run_started")
    fault, attempts, confirmed, operations, state_refs = None, {}, {}, {}, set()
    step_operations = {}
    previous_ts = 0
    for seq, row in enumerate(rows):
        validate_event(row)
        if row["seq"] != seq:
            raise EventFormatError("Duplicate/missing/reordered seq")
        if any(row[key] != rows[0][key] for key in ("run_id", "clock_id")):
            raise EventFormatError("Mixed runs or coordinator clocks")
        if row["ts_ns"] < previous_ts:
            raise EventFormatError("Timestamps moved backwards")
        previous_ts = row["ts_ns"]
        event = row["event"]
        if event == "run_started" and seq != 0:
            raise EventFormatError("Multiple run_started events")
        if event == "run_finished" and seq != len(rows) - 1:
            raise EventFormatError("run_finished must be the last event")
        if event == "crash_requested":
            if fault is not None:
                raise EventFormatError("Version 1 supports exactly one fault per run")
            fault = row
        elif "fault_id" in row:
            if fault is None or row["fault_id"] != fault["fault_id"]:
                raise EventFormatError("Unknown fault_id or event preceding the fault")
            if event == "actor_ready" and row["target"] != fault["target"]:
                raise EventFormatError("actor_ready belongs to another target")
        if event in ("update_attempt", "update_deduplicated", "step_confirmed"):
            operation = row["operation_id"]
            if operation in operations and operations[operation] != row["step"]:
                raise EventFormatError("One operation_id used for different steps")
            if row["step"] in step_operations and step_operations[row["step"]] != operation:
                raise EventFormatError("Retries must preserve the step's operation_id")
            operations[operation] = row["step"]
            step_operations[row["step"]] = operation
            if event == "update_attempt":
                if row["attempt"] != attempts.get(operation, 0) + 1:
                    raise EventFormatError("Missing/duplicate update attempt")
                attempts[operation] = row["attempt"]
            elif event == "update_deduplicated":
                if row["attempt"] < 2 or attempts.get(operation) != row["attempt"]:
                    raise EventFormatError("Deduplication must refer to a recorded retry")
        if event == "step_confirmed":
            if row["operation_id"] not in attempts:
                raise EventFormatError("Confirmation has no recorded update attempt")
            if row["step"] in confirmed or (confirmed and row["step"] <= max(confirmed)):
                raise EventFormatError("Logical completion was duplicated or reordered")
            if row["model_version"] != row["step"]:
                raise EventFormatError("Confirmed model version differs from step")
            sources = row["sources"]
            if sorted(source["shard"] for source in sources) != sorted(rows[0]["source_ids"]):
                raise EventFormatError("Completion requires replies from all sources exactly once")
            if any(source["committed_step"] != row["step"] for source in sources):
                raise EventFormatError("Sources have not confirmed the model step")
            if row["state_ref"] in state_refs:
                raise EventFormatError("Use a separate state_ref for each confirmed step")
            state_refs.add(row["state_ref"])
            confirmed[row["step"]] = row
    return fault


def read_checks(verification, rows, events_sha256):
    if verification is None:
        return {}
    if not isinstance(verification, dict):
        raise EventFormatError("Verification must be an object")
    if type(verification.get("schema_version")) is not int or verification["schema_version"] != 1:
        raise EventFormatError("Unsupported verification schema_version")
    if verification.get("run_id") != rows[0]["run_id"]:
        raise EventFormatError("Verification belongs to another run")
    if verification.get("events_sha256") != events_sha256:
        raise EventFormatError("Verification refers to another or modified journal")
    require_text(verification.get("checker"), "checker")
    checks = verification.get("checks")
    if not isinstance(checks, list):
        raise EventFormatError("Verification requires a checks list")
    by_seq = {}
    for check in checks:
        if not isinstance(check, dict):
            raise EventFormatError("Check must be an object")
        seq = check.get("confirmation_seq")
        require_int(seq, "confirmation_seq")
        if seq in by_seq or seq >= len(rows) or rows[seq]["event"] != "step_confirmed":
            raise EventFormatError("Invalid or duplicated confirmation_seq")
        if check.get("state_ref") != rows[seq]["state_ref"]:
            raise EventFormatError("Verification checked another state_ref")
        if type(check.get("passed")) is not bool:
            raise EventFormatError("Check passed must be a boolean")
        by_seq[seq] = check["passed"]
    return by_seq


def load_journal(events_path):
    raw = Path(events_path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
        if any(not isinstance(row, dict) for row in rows):
            raise EventFormatError("Each event must be an object")
        fault = validate_journal(rows)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise EventFormatError(f"Invalid JSON/UTF-8: {error}") from error
    return rows, digest, fault


def write_verification(events_path, output_path, *, checker, checks):
    """Package actual checker results; this function does not check model state."""
    rows, digest, _ = load_journal(events_path)
    if rows[-1]["event"] != "run_finished":
        raise EventFormatError("Finish the event journal before binding verification")
    report = {"schema_version": 1, "run_id": rows[0]["run_id"],
              "events_sha256": digest, "checker": checker, "checks": list(checks)}
    read_checks(report, rows, digest)
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as output:
        output.write(encoded)
    return report


def analyze(events_path, verification_path=None):
    rows, digest, fault = load_journal(events_path)
    try:
        verification = (json.loads(Path(verification_path).read_text(encoding="utf-8"))
                        if verification_path else None)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise EventFormatError(f"Invalid JSON/UTF-8: {error}") from error
    checks = read_checks(verification, rows, digest)
    counts = Counter(row["event"] for row in rows)
    attempts = Counter(row["operation_id"] for row in rows if row["event"] == "update_attempt")
    result = {
        "schema_version": 1, "run_id": rows[0]["run_id"],
        "data_kind": rows[0]["data_kind"], "events_sha256": digest,
        "status": "incomplete", "reason": None,
        "recovery_ms": None, "actor_ready_ms": None,
        "next_new_step_ms": None, "confirmed_step": None,
        "confirmation_seq": None, "fault_step": fault["step"] if fault else None,
        "observed_update_attempts": sum(attempts.values()),
        "observed_repeated_update_attempts": sum(count - 1 for count in attempts.values()),
        "observed_deduplicated_requests": counts["update_deduplicated"],
        "observed_replayed_updates": counts["update_replayed"],
        "verified_confirmations": sum(checks.values()),
        "unverified_confirmations": counts["step_confirmed"] - len(checks),
        "scope": "Recovery timing only; measured is not a verdict on the full experiment",
    }
    after = rows[fault["seq"] + 1:] if fault else []
    ready = next((row for row in after if row["event"] == "actor_ready"), None)
    if ready:
        result["actor_ready_ms"] = (ready["ts_ns"] - fault["ts_ns"]) / 1_000_000
    if rows[-1]["event"] != "run_finished":
        result["reason"] = "missing_run_finished"
        return result
    if rows[-1]["outcome"] != "completed":
        result.update(status="run_failed", reason=rows[-1]["outcome"])
        return result
    if any(passed is False for passed in checks.values()):
        result.update(status="verification_failed", reason="independent_check_failed")
        return result
    if fault is None:
        result["reason"] = "no_crash_requested"
        return result
    candidates = [row for row in after if row["event"] == "step_confirmed"]
    if not candidates:
        result["reason"] = "no_step_after_fault"
        return result
    prior_steps = {row["step"] for row in rows[:fault["seq"]] if row["event"] == "step_confirmed"}
    expected_first = fault["step"] + (1 if fault["step"] in prior_steps else 0)
    first = candidates[0]
    if first["step"] != expected_first:
        result["reason"] = "missing_confirmation_for_interrupted_step"
        return result
    if ready is None or ready["seq"] > first["seq"] or ready["pid"] == fault["pid"]:
        result["reason"] = "restart_not_confirmed_before_step"
        return result
    if checks.get(first["seq"]) is not True:
        result.update(status="unverified", reason="first_post_fault_step_not_verified")
        return result
    result.update(status="measured", reason=None, confirmed_step=first["step"],
                  confirmation_seq=first["seq"],
                  recovery_ms=(first["ts_ns"] - fault["ts_ns"]) / 1_000_000)
    new_step = next((row for row in candidates if row["step"] == fault["step"] + 1), None)
    if new_step and checks.get(new_step["seq"]) is True:
        result["next_new_step_ms"] = (new_step["ts_ns"] - fault["ts_ns"]) / 1_000_000
    return result


def markdown_table(result):
    def value(key):
        number = result[key]
        return "—" if number is None else f"{number:.3f}"
    run_id = " ".join(result["run_id"].replace("|", "/").splitlines())
    return (
        "| Run | Data | Status | Recovery, ms | Actor ready, ms | Next new step, ms |\n"
        "| --- | --- | --- | ---: | ---: | ---: |\n"
        f"| {run_id} | {result['data_kind']} | {result['status']} | "
        f"{value('recovery_ms')} | {value('actor_ready_ms')} | {value('next_new_step_ms')} |\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--verification", type=Path)
    parser.add_argument("--output", type=Path, help="New JSON report; existing reports are not overwritten")
    args = parser.parse_args()
    try:
        result = analyze(args.events, args.verification)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as output:
                output.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(markdown_table(result), end="")
        if result["reason"]:
            print(f"Reason: {result['reason']}")
    except (OSError, EventFormatError) as error:
        print(f"metrics: {error}", file=sys.stderr)
        return 2
    return 0 if result["status"] == "measured" else 1


if __name__ == "__main__":
    raise SystemExit(main())
