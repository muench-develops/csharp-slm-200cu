import json
from pathlib import Path

from csharp_slm_eval.budget import (
    CHECKPOINT_CUS,
    DEFAULT_CU_RATES,
    BudgetTracker,
)


def test_default_checkpoints_match_protocol() -> None:
    assert CHECKPOINT_CUS == (0.0, 5.0, 15.0, 40.0, 85.0)


def test_l4_and_a100_rates_are_defined() -> None:
    assert "L4" in DEFAULT_CU_RATES
    assert "A100-40GB" in DEFAULT_CU_RATES
    assert DEFAULT_CU_RATES["L4"] > 0
    assert DEFAULT_CU_RATES["A100-40GB"] > DEFAULT_CU_RATES["L4"]


def test_logs_jsonl_events_with_required_fields(tmp_path: Path) -> None:
    log_path = tmp_path / "budget.jsonl"
    tracker = BudgetTracker(
        log_path=log_path,
        world="world_a",
        gpu_tier="L4",
        cu_per_hour=2.0,
    )
    tracker.start()
    tracker.log(event="step", loss=1.25, step=10, consumed_cu=1.5)

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 2
    record = json.loads(lines[-1])
    assert record["world"] == "world_a"
    assert record["gpu_tier"] == "L4"
    assert record["event"] == "step"
    assert record["loss"] == 1.25
    assert record["step"] == 10
    assert record["consumed_cu"] == 1.5
    assert "timestamp" in record


def test_estimates_cu_from_wall_clock(tmp_path: Path, monkeypatch) -> None:
    clock = {"now": 1000.0}
    monkeypatch.setattr("csharp_slm_eval.budget.time.time", lambda: clock["now"])
    tracker = BudgetTracker(
        log_path=tmp_path / "budget.jsonl",
        world="world_b",
        gpu_tier="L4",
        cu_per_hour=2.0,
    )
    tracker.start()
    clock["now"] = 4600.0
    consumed = tracker.consumed_cu()
    assert abs(consumed - 2.0) < 1e-6


def test_explicit_remaining_cu_overrides_estimate(tmp_path: Path) -> None:
    tracker = BudgetTracker(
        log_path=tmp_path / "budget.jsonl",
        world="world_a",
        gpu_tier="L4",
        cu_per_hour=2.0,
    )
    tracker.start(remaining_cu=200.0)
    tracker.log(event="reading", remaining_cu=193.5)
    assert abs(tracker.consumed_cu() - 6.5) < 1e-6


def test_next_checkpoint_and_stop_decision(tmp_path: Path) -> None:
    tracker = BudgetTracker(
        log_path=tmp_path / "budget.jsonl",
        world="world_a",
        gpu_tier="L4",
        cu_per_hour=2.0,
        budget_cu=85.0,
    )
    tracker.start()
    tracker.log(event="progress", consumed_cu=4.9)
    assert tracker.next_checkpoint() == 5.0
    assert tracker.should_checkpoint() is False

    tracker.log(event="progress", consumed_cu=5.0)
    assert tracker.should_checkpoint() is True
    tracker.mark_checkpoint(5.0, checkpoint_path="/tmp/ckpt-5")
    assert tracker.next_checkpoint() == 15.0
    assert tracker.should_checkpoint() is False


def test_resume_restores_consumed_cu_and_checkpoints(tmp_path: Path) -> None:
    log_path = tmp_path / "budget.jsonl"
    first = BudgetTracker(log_path=log_path, world="world_a", gpu_tier="L4", cu_per_hour=2.0)
    first.start()
    first.log(event="progress", consumed_cu=5.0, loss=1.1)
    first.mark_checkpoint(5.0, checkpoint_path="/drive/ckpt-5")
    first.log(event="progress", consumed_cu=15.2, loss=0.8)
    first.mark_checkpoint(15.0, checkpoint_path="/drive/ckpt-15")

    resumed = BudgetTracker(log_path=log_path, world="world_a", gpu_tier="L4", cu_per_hour=2.0)
    state = resumed.resume()
    assert state["consumed_cu"] >= 15.2
    assert 15.0 in state["completed_checkpoints"]
    assert resumed.next_checkpoint() == 40.0


def test_budget_exhausted_at_world_limit(tmp_path: Path) -> None:
    tracker = BudgetTracker(
        log_path=tmp_path / "budget.jsonl",
        world="world_b",
        gpu_tier="L4",
        budget_cu=85.0,
    )
    tracker.start()
    tracker.log(event="progress", consumed_cu=85.0)
    assert tracker.is_exhausted() is True
    assert tracker.remaining_budget() == 0.0
