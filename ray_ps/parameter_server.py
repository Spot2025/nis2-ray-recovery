"""Состояние сервера, распознавание повторов и checkpoint/replay на локальном диске."""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import uuid

import torch

from .model import ConvNet, configure_torch, copy_weights, momentum_buffers, tensor_digest
from .recovery_store import load_record, save_record


class ParameterServerState:
    """Synchronous coordinator: only the latest step can need a repeated reply.

    With recovery_dir, model, optimizer and operation identities survive reload.
    Older replies are not cached; asking for one fails instead of returning the
    current weights under an old step number.
    """

    def __init__(self, seed, learning_rate, momentum, workers, recovery_dir=None,
                 checkpoint_interval=4):
        if type(checkpoint_interval) is not int or checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be a positive integer")
        configure_torch(seed)
        self.model = ConvNet()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=learning_rate, momentum=momentum)
        self.step, self.workers = 0, workers
        self.applied_operations = {}
        self.recovery_dir = Path(recovery_dir).resolve() if recovery_dir is not None else None
        self.config = {"seed": seed, "learning_rate": learning_rate, "momentum": momentum,
                       "workers": workers, "checkpoint_interval": checkpoint_interval,
                       "model": "ConvNet-v1", "torch": str(torch.__version__)}
        self.store_id = None
        self.loaded_checkpoint_step = None
        self.replayed_updates = []
        self.needs_restore = False
        if self.recovery_dir is not None:
            self._restore_or_initialize()

    def apply(self, operation_id, step, results):
        if self.needs_restore:
            raise RuntimeError("Previous update failed; recreate server from recovery directory")
        if not isinstance(operation_id, str) or not operation_id.strip():
            raise ValueError("operation_id must be a nonempty string")
        if type(step) is not int or step < 1 or len(results) != self.workers:
            raise ValueError("Unexpected step or number of gradients")
        results = sorted(results, key=lambda result: result["batch"]["shard"])
        if [result["batch"]["shard"] for result in results] != list(range(self.workers)):
            raise ValueError("Missing or duplicate shard")
        # Compare against the request's base version: a valid retry arrives when
        # self.step already equals step, while its gradients still refer to step-1.
        if any(result["step"] != step or result["base_version"] != step - 1
               or result["batch"]["step"] != step for result in results):
            raise ValueError("Stale gradient or mismatched batch step")
        request = {
            "step": step, "base_version": step - 1,
            "shards": [{"batch": result["batch"],
                        "gradients_sha256": tensor_digest(result["gradients"])}
                       for result in results],
        }
        # PID, attempt, loss and timings are diagnostics, not update identity.
        fingerprint = hashlib.sha256(
            json.dumps(request, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        if operation_id in self.applied_operations:
            if self.applied_operations[operation_id] != fingerprint:
                raise ValueError("operation_id was already used for a different update")
            if step != self.step:
                raise ValueError("Only the latest step can be retried")
            return self._reply(operation_id, deduplicated=True)
        if step != self.step + 1:
            raise ValueError("Unexpected step")

        gradients = {name: torch.stack([result["gradients"][name] for result in results]).mean(0)
                     for name, _ in self.model.named_parameters()}
        self._validate_tensors(gradients, dict(self.model.named_parameters()))
        record = {"kind": "update", "store_id": self.store_id,
                  "operation_id": operation_id, "fingerprint": fingerprint,
                  "step": step, "base_version": step - 1,
                  "batches": deepcopy([result["batch"] for result in results]),
                  "gradients": gradients}
        record_name = Path(f"step-{step:06d}.pt")
        self._validate_record(record, step, record_name)
        try:
            if self.recovery_dir is not None:
                # A published record must be replayed even if we die before SGD.
                save_record(self.recovery_dir / "updates" / f"step-{step:06d}.pt",
                            record, replace=False)
            self._apply_record(record)
            if self.recovery_dir is not None and step % self.config["checkpoint_interval"] == 0:
                self._save_checkpoint()
        except BaseException:
            # A write may have been published; SGD may have partially executed.
            # Only loading the durable prefix again resolves that uncertainty.
            self.needs_restore = True
            raise
        return self._reply(operation_id, deduplicated=False)

    def _apply_record(self, record):
        self.optimizer.zero_grad(set_to_none=True)
        for name, parameter in self.model.named_parameters():
            parameter.grad = record["gradients"][name].clone()
        self.optimizer.step()
        self.step = record["step"]
        self.applied_operations[record["operation_id"]] = record["fingerprint"]

    @staticmethod
    def _validate_tensors(tensors, expected):
        if not isinstance(tensors, dict) or set(tensors) != set(expected):
            raise ValueError("Recovery tensor names differ")
        for name, tensor in tensors.items():
            if (not isinstance(tensor, torch.Tensor) or tensor.shape != expected[name].shape
                    or tensor.dtype != expected[name].dtype or not torch.isfinite(tensor).all()):
                raise ValueError(f"Invalid recovery tensor: {name}")

    def _save_checkpoint(self):
        save_record(self.recovery_dir / "checkpoint.pt", {
            "kind": "checkpoint", "store_id": self.store_id, "config": self.config,
            "step": self.step, "weights": copy_weights(self.model),
            "optimizer": self.optimizer.state_dict(),
            "applied_operations": dict(self.applied_operations),
        })

    def _restore_or_initialize(self):
        self.recovery_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = self.recovery_dir / "checkpoint.pt"
        paths = sorted((self.recovery_dir / "updates").glob("*.pt"),
                       key=lambda path: int(path.stem.removeprefix("step-")))
        if not checkpoint_path.exists():
            if paths:
                raise ValueError("Journal exists without an initial checkpoint")
            self.store_id = uuid.uuid4().hex
            self._save_checkpoint()  # Version 0 covers failures before the first periodic checkpoint.
            self.loaded_checkpoint_step = 0
            return

        checkpoint = load_record(checkpoint_path)
        if checkpoint.get("kind") != "checkpoint" or checkpoint.get("config") != self.config:
            raise ValueError("Checkpoint configuration differs")
        self.store_id = checkpoint.get("store_id")
        if not isinstance(self.store_id, str) or not self.store_id:
            raise ValueError("Missing checkpoint store ID")
        step = checkpoint.get("step")
        if type(step) is not int or step < 0 or step > len(paths):
            raise ValueError("Checkpoint version is outside the retained journal")
        operations = checkpoint.get("applied_operations")
        if not isinstance(operations, dict) or len(operations) != step:
            raise ValueError("Checkpoint operation table does not match its version")

        # Keep the entire journal for this pilot. Validate the checkpoint's prefix
        # as well as the suffix, but execute SGD only for the suffix.
        seen, replay = {}, []
        for expected_step, path in enumerate(paths, start=1):
            record = load_record(path)
            self._validate_record(record, expected_step, path)
            operation_id = record["operation_id"]
            if operation_id in seen:
                raise ValueError("Duplicate operation ID in recovery journal")
            seen[operation_id] = record["fingerprint"]
            if expected_step <= step:
                if operations.get(operation_id) != record["fingerprint"]:
                    raise ValueError("Checkpoint operation table differs from journal")
            else:
                replay.append(record)

        self._validate_tensors(checkpoint.get("weights"), self.model.state_dict())
        self.model.load_state_dict(checkpoint["weights"])
        optimizer = checkpoint.get("optimizer")
        if (not isinstance(optimizer, dict)
                or optimizer.get("param_groups") != self.optimizer.state_dict()["param_groups"]):
            raise ValueError("Checkpoint optimizer configuration differs")
        self.optimizer.load_state_dict(optimizer)
        buffers = momentum_buffers(self.model, self.optimizer)
        expected_buffers = dict(self.model.named_parameters()) if step and self.config["momentum"] else {}
        self._validate_tensors(buffers, expected_buffers)
        self.step, self.applied_operations = step, dict(operations)
        self.loaded_checkpoint_step = step
        for record in replay:
            self._apply_record(record)
            self.replayed_updates.append({"step": record["step"],
                                          "operation_id": record["operation_id"]})

    def _validate_record(self, record, step, path):
        if (record.get("kind") != "update" or record.get("store_id") != self.store_id
                or type(record.get("step")) is not int or record["step"] != step
                or type(record.get("base_version")) is not int or record["base_version"] != step - 1
                or path.name != f"step-{step:06d}.pt"):
            raise ValueError("Recovery journal has a gap, wrong version or foreign record")
        operation_id, fingerprint = record.get("operation_id"), record.get("fingerprint")
        if not isinstance(operation_id, str) or not operation_id.strip():
            raise ValueError("Invalid recovery operation ID")
        if (not isinstance(fingerprint, str) or len(fingerprint) != 64
                or any(char not in "0123456789abcdef" for char in fingerprint)):
            raise ValueError("Invalid recovery request fingerprint")
        batches = record.get("batches")
        if (not isinstance(batches, list) or len(batches) != self.workers
                or any(not isinstance(batch, dict) or batch.get("shard") != shard
                       or batch.get("step") != step or not isinstance(batch.get("batch_id"), str)
                       or not batch["batch_id"] for shard, batch in enumerate(batches))):
            raise ValueError("Invalid recovery batch identities")
        if len({batch["batch_id"] for batch in batches}) != self.workers:
            raise ValueError("Duplicate recovery batch ID")
        self._validate_tensors(record.get("gradients"), dict(self.model.named_parameters()))

    def recovery_status(self):
        return {"enabled": self.recovery_dir is not None, "pid": os.getpid(), "step": self.step,
                "loaded_checkpoint_step": self.loaded_checkpoint_step,
                "replayed_updates": deepcopy(self.replayed_updates), "needs_restore": self.needs_restore}

    def _reply(self, operation_id, *, deduplicated):
        return {"step": self.step, "weights": copy_weights(self.model),
                "operation_id": operation_id, "deduplicated": deduplicated}

    def snapshot(self):
        return {"step": self.step, "weights": copy_weights(self.model),
                "momentum": momentum_buffers(self.model, self.optimizer), "pid": os.getpid()}
