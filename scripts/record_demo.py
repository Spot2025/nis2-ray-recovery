"""Record real command output and timestamps for a reproducible terminal demo."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for terminal recording")
    parser.add_argument("--data-root", type=Path, default=Path("runs/data"))
    args = parser.parse_args()
    if args.run_dir.exists():
        parser.error("run-dir must not exist")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    with (args.output / "terminal.jsonl").open("x") as journal, (args.output / "terminal.txt").open("x") as transcript:
        def emit(kind, text, **fields):
            journal.write(json.dumps({"t": time.perf_counter() - started,
                                      "kind": kind, "text": text, **fields}, ensure_ascii=False) + "\n")
            journal.flush()
            transcript.write(text)
            transcript.flush()
            print(text, end="", flush=True)

        def command(title, arguments):
            emit("command", "$ " + shlex.join(["python", *arguments]) + "\n", title=title)
            environment = {**os.environ, "PYTHONUNBUFFERED": "1"}
            process = subprocess.Popen([sys.executable, *arguments], stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, env=environment)
            for line in process.stdout:
                emit("output", line)
            code = process.wait()
            emit("exit", f"[exit {code}]\n")
            if code:
                raise SystemExit(code)
            time.sleep(2)

        emit("start", "NIS-2 / Team 10 / real recovery demonstration\n",
             started_at=datetime.now(timezone.utc).isoformat())
        command("Проверка среды", ["-c", "import ray; print('Ray', ray.__version__); print('commit', ray.__commit__); "
                                   "assert ray.__commit__ == '2ff4d94078ee94b3c9e6e4552ad84f78bad7f75f'"])
        command("Обучение, падение и восстановление", [
            "-m", "ray_ps.pilot", "--steps", "11", "--workers", "2", "--batch-size", "32",
            "--checkpoint-interval", "4", "--crash-step", "10", "--data-root", str(args.data_root),
            "--output", str(args.run_dir),
        ])
        command("Независимая проверка шагов 10 и 11", [
            "-m", "ray_ps.verify_steps", "--run-dir", str(args.run_dir),
            "--output", str(args.run_dir / "step-verification.json"),
        ])
        command("Расчёт времени восстановления", [
            "-m", "ray_ps.metrics", "--events", str(args.run_dir / "events.jsonl"),
            "--verification", str(args.run_dir / "step-verification.json"),
            "--output", str(args.run_dir / "metrics.json"),
        ])
        summary = json.loads((args.run_dir / "summary.json").read_text())
        metrics = json.loads((args.run_dir / "metrics.json").read_text())
        restored = summary["recovery"]["after_restart"]
        emit("summary", (
            f"Run: {summary['run_id']}\n"
            f"Server PID: {summary['parameter_server_initial_pid']} -> {summary['parameter_server_final_pid']}\n"
            f"Loaded checkpoint: {restored['loaded_checkpoint_step']}\n"
            f"Replayed steps: {[row['step'] for row in restored['replayed_updates']]}\n"
            f"Verified states: 10, 11\n"
            f"Recovery: {metrics['recovery_ms']:.3f} ms\n"
            f"Actor ready: {metrics['actor_ready_ms']:.3f} ms\n"
            f"Next new step: {metrics['next_new_step_ms']:.3f} ms\n"
            "One observed run; not a performance comparison.\n"
        ), title="Результат записанного запуска")
        time.sleep(7)
        emit("end", "Demonstration complete.\n")


if __name__ == "__main__":
    main()
