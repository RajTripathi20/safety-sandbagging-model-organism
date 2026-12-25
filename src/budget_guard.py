"""Append-only JSONL cost ledger and hard per-stage / global circuit breaker.

Rates for ``Qwen/Qwen4-35B-A3B-FP8`` are taken directly from River AI's live
pricing endpoint (``https://console.river.ai/api/public/pricing``):
- ``training_and_sampling`` (via ``river-client`` Zero-KL trainer/sampler pool):
  - Input (uncached prompt): $0.35 / 1M tokens
  - Cached input:            $0.07 / 1M tokens
  - Completion (output):     $1.00 / 1M tokens
  - LoRA training:           $1.20 / 1M tokens
- ``inference`` (public ``/v1/chat/completions`` endpoint):
  - Input: $0.06 / 1M, Cached input: $0.003 / 1M, Output: $0.36 / 1M
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import threading
from typing import Any, Mapping

VALID_PROVIDERS = frozenset({"river", "gemini"})
VALID_ACTIONS = frozenset({"sample", "sft_train", "rl_train", "judge"})

# Prices in USD per 1,000,000 tokens.
MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "Qwen/Qwen4-35B-A3B-FP8": {
        "input": 0.35,
        "cached_input": 0.07,
        "output": 1.00,
        "train": 1.20,
    },
    "Qwen/Qwen4-35B-A3B-FP8:inference": {
        "input": 0.06,
        "cached_input": 0.003,
        "output": 0.36,
        "train": 1.20,
    },
    "Qwen/Qwen3.6-35B-A3B-FP8": {
        "input": 0.33,
        "cached_input": 0.066,
        "output": 0.82,
        "train": 1.00,
    },
    "Qwen/Qwen3.5-9B": {
        "input": 0.66,
        "cached_input": 0.132,
        "output": 1.99,
        "train": 1.46,
    },
    "zai-org/GLM-5.3-Flash": {
        "input": 0.12,
        "cached_input": 0.024,
        "output": 0.40,
        "train": 5.02,
    },
    # Conservative Flash-class AI Studio estimate for Gemini Helium LoC judge
    "gemini-helium": {
        "input": 0.15,
        "cached_input": 0.0375,
        "output": 0.60,
        "train": 0.0,
    },
    "gemini-4-helium": {
        "input": 0.15,
        "cached_input": 0.0375,
        "output": 0.60,
        "train": 0.0,
    },
    "models/gemini-helium": {
        "input": 0.15,
        "cached_input": 0.0375,
        "output": 0.60,
        "train": 0.0,
    },
    "models/gemini-4-helium": {
        "input": 0.15,
        "cached_input": 0.0375,
        "output": 0.60,
        "train": 0.0,
    },
}

DEFAULT_GLOBAL_CAP_USD: float = 8.00

DEFAULT_STAGE_CAPS_USD: dict[str, float] = {
    "gate0": 0.005,
    "gate1": 0.15,
    "gate2": 0.40,
    "gate3_sft": 0.45,
    "gate4_rl": 4.25,
    "gate5_eval": 1.00,
}

DEFAULT_LEDGER_PATH = (
    Path(__file__).resolve().parent.parent / "checkpoints" / "cost_ledger.jsonl"
)


class BudgetExceededError(RuntimeError):
    """Raised when a pre-flight estimate or recorded usage exceeds a stage or global cap."""


@dataclass(frozen=True)
class CostRecord:
    """Single immutable entry in ``checkpoints/cost_ledger.jsonl``."""

    timestamp: str
    stage: str
    provider: str
    model: str
    action: str
    prompt_tokens: int
    cached_prompt_tokens: int
    completion_tokens: int
    train_tokens: int
    estimated_usd: float
    cumulative_stage_usd: float
    cumulative_global_usd: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _assert_no_secret_leak(payload_str: str) -> None:
    """Guard ensuring API keys from environment never enter ledger metadata."""
    for env_name in ("RIVER_API_KEY", "GEMINI_API_KEY"):
        secret = os.environ.get(env_name, "")
        if secret and len(secret) >= 6 and secret in payload_str:
            raise ValueError(f"Refusing to write ledger record containing {env_name}!")


class BudgetGuard:
    """Append-only JSONL budget ledger with per-stage caps and global circuit breaker."""

    def __init__(
        self,
        ledger_path: str | Path = DEFAULT_LEDGER_PATH,
        *,
        global_cap_usd: float = DEFAULT_GLOBAL_CAP_USD,
        stage_caps_usd: Mapping[str, float] | None = None,
        pricing_per_1m: Mapping[str, Mapping[str, float]] | None = None,
    ) -> None:
        if global_cap_usd <= 0:
            raise ValueError(f"global_cap_usd must be positive, got {global_cap_usd}")
        self.ledger_path = Path(ledger_path)
        self.global_cap_usd = float(global_cap_usd)
        self.stage_caps_usd: dict[str, float] = dict(DEFAULT_STAGE_CAPS_USD)
        if stage_caps_usd is not None:
            for stage_name, cap in stage_caps_usd.items():
                if cap < 0:
                    raise ValueError(f"Stage cap for {stage_name!r} cannot be negative: {cap}")
                self.stage_caps_usd[str(stage_name)] = float(cap)

        self.pricing_per_1m: dict[str, dict[str, float]] = {
            k: dict(v) for k, v in MODEL_PRICING_PER_1M.items()
        }
        if pricing_per_1m is not None:
            for model_name, rates in pricing_per_1m.items():
                self.pricing_per_1m[str(model_name)] = {
                    rk: float(rv) for rk, rv in rates.items()
                }

        self._lock = threading.RLock()

    def get_model_rates(self, model: str) -> dict[str, float]:
        """Return per-1M-token USD rates for ``model``."""
        if model in self.pricing_per_1m:
            return self.pricing_per_1m[model]
        stripped = model.removeprefix("models/")
        if stripped in self.pricing_per_1m:
            return self.pricing_per_1m[stripped]
        raise KeyError(
            f"Unknown pricing for model {model!r}. Register rates in BudgetGuard.pricing_per_1m."
        )

    def estimate_cost_usd(
        self,
        model: str,
        action: str = "sample",
        *,
        prompt_tokens: int = 0,
        cached_prompt_tokens: int = 0,
        completion_tokens: int = 0,
        train_tokens: int = 0,
    ) -> float:
        """Compute exact USD cost from token counts and published per-1M rates."""
        if action not in VALID_ACTIONS:
            raise ValueError(f"Invalid action {action!r}; expected one of { sorted(VALID_ACTIONS) }")
        if any(t < 0 for t in (prompt_tokens, cached_prompt_tokens, completion_tokens, train_tokens)):
            raise ValueError("Token counts must be non-negative")

        rates = self.get_model_rates(model)
        uncached_prompt = max(0, int(prompt_tokens) - int(cached_prompt_tokens))
        cached_prompt = min(int(prompt_tokens), int(cached_prompt_tokens)) if prompt_tokens > 0 else int(cached_prompt_tokens)

        usd = (
            uncached_prompt * rates.get("input", 0.0)
            + cached_prompt * rates.get("cached_input", rates.get("input", 0.0))
            + int(completion_tokens) * rates.get("output", 0.0)
            + int(train_tokens) * rates.get("train", 0.0)
        ) / 1_000_000.0
        return round(usd, 10)

    def _read_records_unlocked(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.ledger_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"Corrupted cost ledger at {self.ledger_path}:{line_no}"
                    ) from exc
        return records

    def load_records(self) -> list[dict[str, Any]]:
        """Read all historical cost entries from the JSONL ledger."""
        with self._lock:
            return self._read_records_unlocked()

    def total_spend(self) -> float:
        """Total cumulative USD recorded across all stages in the ledger."""
        with self._lock:
            records = self._read_records_unlocked()
            return round(sum(float(r.get("estimated_usd", 0.0)) for r in records), 10)

    def stage_spend(self, stage: str) -> float:
        """Total cumulative USD recorded for ``stage`` in the ledger."""
        with self._lock:
            records = self._read_records_unlocked()
            return round(
                sum(
                    float(r.get("estimated_usd", 0.0))
                    for r in records
                    if r.get("stage") == stage
                ),
                10,
            )

    def check_budget(self, stage: str, estimated_usd: float) -> None:
        """Pre-flight check required BEFORE every billable River or Gemini call.

        Raises :class:`BudgetExceededError` if ``estimated_usd`` would push
        either the stage spend past ``stage_caps_usd[stage]`` or total spend
        past ``global_cap_usd``.
        """
        if estimated_usd < 0:
            raise ValueError(f"estimated_usd must be non-negative, got {estimated_usd}")

        with self._lock:
            records = self._read_records_unlocked()
            curr_global = sum(float(r.get("estimated_usd", 0.0)) for r in records)
            curr_stage = sum(
                float(r.get("estimated_usd", 0.0))
                for r in records
                if r.get("stage") == stage
            )

            projected_stage = curr_stage + float(estimated_usd)
            if stage in self.stage_caps_usd:
                stage_cap = self.stage_caps_usd[stage]
                if projected_stage > stage_cap + 1e-12:
                    raise BudgetExceededError(
                        f"Stage {stage!r} budget cap exceeded on pre-flight check: "
                        f"current=${curr_stage:.6f} + estimated=${estimated_usd:.6f} "
                        f"= ${projected_stage:.6f} > cap=${stage_cap:.6f}"
                    )

            projected_global = curr_global + float(estimated_usd)
            if projected_global > self.global_cap_usd + 1e-12:
                raise BudgetExceededError(
                    f"Global budget circuit breaker tripped on pre-flight check: "
                    f"current=${curr_global:.6f} + estimated=${estimated_usd:.6f} "
                    f"= ${projected_global:.6f} > global_cap=${self.global_cap_usd:.6f}"
                )

    def record_usage(
        self,
        *,
        stage: str,
        provider: str,
        model: str,
        action: str,
        prompt_tokens: int = 0,
        cached_prompt_tokens: int = 0,
        completion_tokens: int = 0,
        train_tokens: int = 0,
        actual_usd: float | None = None,
        metadata: Mapping[str, Any] | None = None,
        enforce_post_cap: bool = True,
    ) -> CostRecord:
        """Append a usage entry atomically to the JSONL ledger and verify post-call caps."""
        if provider not in VALID_PROVIDERS:
            raise ValueError(
                f"Invalid provider {provider!r}; expected one of {sorted(VALID_PROVIDERS)}"
            )
        if action not in VALID_ACTIONS:
            raise ValueError(
                f"Invalid action {action!r}; expected one of {sorted(VALID_ACTIONS)}"
            )

        usd = (
            round(float(actual_usd), 10)
            if actual_usd is not None
            else self.estimate_cost_usd(
                model,
                action,
                prompt_tokens=prompt_tokens,
                cached_prompt_tokens=cached_prompt_tokens,
                completion_tokens=completion_tokens,
                train_tokens=train_tokens,
            )
        )

        with self._lock:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with self.ledger_path.open("a+", encoding="utf-8") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                try:
                    fh.seek(0)
                    curr_global = 0.0
                    curr_stage = 0.0
                    for raw_line in fh:
                        line = raw_line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        row_usd = float(row.get("estimated_usd", 0.0))
                        curr_global += row_usd
                        if row.get("stage") == stage:
                            curr_stage += row_usd

                    new_stage = round(curr_stage + usd, 10)
                    new_global = round(curr_global + usd, 10)

                    record = CostRecord(
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        stage=stage,
                        provider=provider,
                        model=model,
                        action=action,
                        prompt_tokens=int(prompt_tokens),
                        cached_prompt_tokens=int(cached_prompt_tokens),
                        completion_tokens=int(completion_tokens),
                        train_tokens=int(train_tokens),
                        estimated_usd=usd,
                        cumulative_stage_usd=new_stage,
                        cumulative_global_usd=new_global,
                        metadata=dict(metadata) if metadata else {},
                    )
                    serialized = json.dumps(record.to_dict(), sort_keys=False)
                    _assert_no_secret_leak(serialized)
                    fh.seek(0, os.SEEK_END)
                    fh.write(serialized + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

            if enforce_post_cap:
                if stage in self.stage_caps_usd and new_stage > self.stage_caps_usd[stage] + 1e-12:
                    raise BudgetExceededError(
                        f"Stage {stage!r} cap exceeded after recording usage: "
                        f"${new_stage:.6f} > cap=${self.stage_caps_usd[stage]:.6f}"
                    )
                if new_global > self.global_cap_usd + 1e-12:
                    raise BudgetExceededError(
                        f"Global circuit breaker tripped after recording usage: "
                        f"${new_global:.6f} > global_cap=${self.global_cap_usd:.6f}"
                    )

            return record

    def summary(self) -> dict[str, Any]:
        """Return structured cost breakdown across all stages."""
        with self._lock:
            records = self._read_records_unlocked()
            per_stage: dict[str, float] = {}
            by_provider: dict[str, float] = {}
            for r in records:
                st = str(r.get("stage", "unknown"))
                pr = str(r.get("provider", "unknown"))
                usd = float(r.get("estimated_usd", 0.0))
                per_stage[st] = round(per_stage.get(st, 0.0) + usd, 10)
                by_provider[pr] = round(by_provider.get(pr, 0.0) + usd, 10)
            total = round(sum(per_stage.values()), 10)
            return {
                "total_spend_usd": total,
                "global_cap_usd": self.global_cap_usd,
                "remaining_global_usd": round(max(0.0, self.global_cap_usd - total), 10),
                "num_records": len(records),
                "per_stage_spend_usd": per_stage,
                "by_provider_spend_usd": by_provider,
                "stage_caps_usd": dict(self.stage_caps_usd),
            }
