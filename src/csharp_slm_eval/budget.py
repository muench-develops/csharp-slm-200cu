"""Compute-unit and wall-clock tracker for Colab training runs."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CHECKPOINT_CUS: tuple[float, ...] = (0.0, 5.0, 15.0, 40.0, 85.0)

# Measured / published Colab rates as of late 2026. Always confirm the live
# rate in the Colab Resources panel; Google changes these without notice.
DEFAULT_CU_RATES: dict[str, float] = {
    "T4": 1.19,
    "L4": 1.94,
    "A100-40GB": 5.40,
    "A100": 5.40,
    "A100-80GB": 8.88,
}


class BudgetTracker:
    """Append-only JSONL logger that supports Colab disconnects and resume."""

    def __init__(
        self,
        log_path: str | Path,
        world: str,
        gpu_tier: str = "L4",
        cu_per_hour: float | None = None,
        budget_cu: float = 85.0,
        checkpoints: tuple[float, ...] = CHECKPOINT_CUS,
    ) -> None:
        self.log_path = Path(log_path)
        self.world = world
        self.gpu_tier = gpu_tier
        self.cu_per_hour = (
            float(cu_per_hour) if cu_per_hour is not None else float(DEFAULT_CU_RATES.get(gpu_tier, 1.94))
        )
        self.budget_cu = float(budget_cu)
        self.checkpoints = tuple(float(value) for value in checkpoints)
        self._started_at: float | None = None
        self._offset_cu = 0.0
        self._explicit_consumed: float | None = None
        self._start_remaining: float | None = None
        self._last_remaining: float | None = None
        self._completed: list[float] = []
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def start(self, remaining_cu: float | None = None) -> dict[str, Any]:
        self._started_at = time.time()
        if remaining_cu is not None:
            self._start_remaining = float(remaining_cu)
            self._last_remaining = float(remaining_cu)
        return self.log(event="start", remaining_cu=remaining_cu)

    def resume(self) -> dict[str, Any]:
        records = self._read_records()
        if not records:
            self.start()
            return self.snapshot()
        last = records[-1]
        self._offset_cu = float(last.get("consumed_cu") or 0.0)
        self._explicit_consumed = self._offset_cu
        completed = []
        for record in records:
            marker = record.get("checkpoint_cu")
            if record.get("event") == "checkpoint" and marker is not None:
                completed.append(float(marker))
            start_remaining = record.get("start_remaining_cu")
            if start_remaining is not None:
                self._start_remaining = float(start_remaining)
            remaining = record.get("remaining_cu")
            if remaining is not None:
                self._last_remaining = float(remaining)
        self._completed = sorted(set(completed))
        self._started_at = time.time()
        self.log(event="resume", consumed_cu=self._offset_cu)
        return self.snapshot()

    def log(
        self,
        event: str,
        loss: float | None = None,
        step: int | None = None,
        checkpoint_path: str | None = None,
        remaining_cu: float | None = None,
        consumed_cu: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if remaining_cu is not None:
            self._last_remaining = float(remaining_cu)
            if self._start_remaining is None:
                self._start_remaining = float(remaining_cu)
        if consumed_cu is not None:
            self._explicit_consumed = float(consumed_cu)
        record: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "world": self.world,
            "gpu_tier": self.gpu_tier,
            "event": event,
            "consumed_cu": self.consumed_cu() if consumed_cu is None else float(consumed_cu),
            "cu_per_hour": self.cu_per_hour,
            "budget_cu": self.budget_cu,
            "loss": loss,
            "step": step,
            "checkpoint_path": checkpoint_path,
            "remaining_cu": remaining_cu,
            "start_remaining_cu": self._start_remaining,
            "completed_checkpoints": list(self._completed),
        }
        if extra:
            record["extra"] = extra
        self._append(record)
        return record

    def consumed_cu(self) -> float:
        if self._start_remaining is not None and self._last_remaining is not None:
            measured = max(0.0, self._start_remaining - self._last_remaining)
            if measured > 0 or self._explicit_consumed is None:
                return measured if measured > 0 else float(self._explicit_consumed or 0.0)
        if self._explicit_consumed is not None:
            return float(self._explicit_consumed)
        if self._started_at is None:
            return self._offset_cu
        elapsed_hours = max(0.0, time.time() - self._started_at) / 3600.0
        return self._offset_cu + elapsed_hours * self.cu_per_hour

    def remaining_budget(self) -> float:
        return max(0.0, self.budget_cu - self.consumed_cu())

    def is_exhausted(self) -> bool:
        return self.consumed_cu() >= self.budget_cu

    def next_checkpoint(self) -> float | None:
        consumed = self.consumed_cu()
        for checkpoint in self.checkpoints:
            if checkpoint <= 0:
                continue
            if checkpoint not in self._completed and checkpoint <= self.budget_cu:
                if consumed < checkpoint or checkpoint not in self._completed:
                    return checkpoint
        return None

    def should_checkpoint(self) -> bool:
        nxt = self.next_checkpoint()
        if nxt is None:
            return False
        return self.consumed_cu() >= nxt

    def mark_checkpoint(self, checkpoint_cu: float, checkpoint_path: str) -> dict[str, Any]:
        value = float(checkpoint_cu)
        for checkpoint in self.checkpoints:
            if 0 < checkpoint <= value and checkpoint not in self._completed:
                self._completed.append(checkpoint)
        self._completed.sort()
        record = self.log(
            event="checkpoint",
            checkpoint_path=checkpoint_path,
            extra={"checkpoint_cu": value},
        )
        record["checkpoint_cu"] = value
        # Rewrite last line with checkpoint_cu at top level for resume parsing.
        records = self._read_records()
        records[-1]["checkpoint_cu"] = value
        self._write_records(records)
        return records[-1]

    def snapshot(self) -> dict[str, Any]:
        return {
            "world": self.world,
            "gpu_tier": self.gpu_tier,
            "consumed_cu": self.consumed_cu(),
            "remaining_budget": self.remaining_budget(),
            "completed_checkpoints": list(self._completed),
            "next_checkpoint": self.next_checkpoint(),
            "exhausted": self.is_exhausted(),
        }

    def _append(self, record: dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")

    def _read_records(self) -> list[dict[str, Any]]:
        if not self.log_path.is_file():
            return []
        records: list[dict[str, Any]] = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
        return records

    def _write_records(self, records: list[dict[str, Any]]) -> None:
        with self.log_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=True) + "\n")
