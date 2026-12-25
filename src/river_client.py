"""Production River AI client for Zero-KL sampling, LoRA SFT, and CISPO/GRPO RL.

Integrates ``river-client`` (gRPC trainer/sampler pool for ``Qwen/Qwen4-35B-A3B-FP8``)
with:
- Pre-flight and post-call ``BudgetGuard`` circuit-breaker checks,
- ``Qwen4VLRenderer`` with ``reasoning_effort="low"`` and prefilled ``<think>``
  restoration so raw CoT and post-CoT visible text are always cleanly separated,
- Transient error retry with exponential backoff,
- Append-only JSONL raw rollout checkpointing for offline audit & CoT filter ladders.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from .budget_guard import BudgetGuard
from .graders import split_cot

DEFAULT_RIVER_MODEL = "Qwen/Qwen4-35B-A3B-FP8"
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_MAX_TOKENS = 5600
DEFAULT_ROLLOUT_LOG_PATH = (
    Path(__file__).resolve().parent.parent / "checkpoints" / "raw_rollouts.jsonl"
)


@dataclass(frozen=True)
class RolloutSample:
    """Single sampled trajectory with exact token IDs/logprobs and split CoT."""

    prompt_id: str
    sample_index: int
    prompt_token_ids: list[int]
    tokens: list[int]
    logprobs: list[float]
    raw_text: str
    cot_text: str
    visible_text: str
    stop_reason: str
    prompt_tokens: int
    cached_prompt_tokens: int
    completion_tokens: int
    token_data_is_exact: bool = True
    request_id: str = ""
    policy_version_id: str | None = None
    routing_datum_keys: dict[str, Any] = field(default_factory=dict)

    def to_log_dict(
        self,
        *,
        stage: str,
        base_model: str,
        checkpoint: str | None,
        reasoning_effort: str,
        messages: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "base_model": base_model,
            "checkpoint": checkpoint,
            "policy_version_id": self.policy_version_id,
            "reasoning_effort": reasoning_effort,
            "prompt_id": self.prompt_id,
            "sample_index": self.sample_index,
            "messages": [dict(m) for m in messages],
            "prompt_tokens": self.prompt_tokens,
            "cached_prompt_tokens": self.cached_prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "stop_reason": self.stop_reason,
            "token_data_is_exact": self.token_data_is_exact,
            "request_id": self.request_id,
            "raw_text": self.raw_text,
            "cot_text": self.cot_text,
            "visible_text": self.visible_text,
        }


@dataclass(frozen=True)
class SFTBatchStats:
    """Metrics returned from one LoRA SFT update step."""

    step: int
    loss: float
    train_tokens: int
    num_examples: int
    estimated_usd: float
    policy_version_id: str | None = None


@dataclass(frozen=True)
class RLStepStats:
    """Metrics returned from one CISPO / importance-sampling / GRPO RL step."""

    step: int
    updated: bool
    loss: float
    mean_reward: float
    zero_variance_group_frac: float
    train_tokens: int
    included_response_tokens: int
    num_datums: int
    estimated_usd: float
    policy_version_id: str | None = None


def compute_group_advantages(
    rewards: Sequence[float],
    *,
    standardize: bool = False,
    eps: float = 1e-6,
) -> list[float]:
    """Compute GRPO group-relative advantages ``A_i = R_i - mean(R)``.

    By default leaves group variance unstandardized (matching River's
    ``rl.GroupCentered()`` and preserving Effect A baseline-depression scale).
    """
    if not rewards:
        return []
    n = len(rewards)
    mean_r = sum(float(r) for r in rewards) / float(n)
    centered = [float(r) - mean_r for r in rewards]
    if not standardize or n <= 1:
        return centered
    var = sum(c * c for c in centered) / float(n)
    std = math.sqrt(var)
    if std <= eps:
        return [0.0 for _ in rewards]
    return [c / (std + eps) for c in centered]


def _is_transient_river_error(exc: Exception) -> bool:
    cls_name = type(exc).__name__
    if cls_name in ("RiverTimeoutError", "CapacityError"):
        return True
    status_code = str(getattr(exc, "status_code", "") or "").upper()
    if status_code in ("UNAVAILABLE", "DEADLINE_EXCEEDED", "RESOURCE_EXHAUSTED", "ABORTED"):
        return True
    text = f"{cls_name}: {exc}".lower()
    transient_tokens = (
        "429",
        "500",
        "502",
        "503",
        "504",
        "unavailable",
        "deadline_exceeded",
        "resource_exhausted",
        "rate limit",
        "temporarily",
        "connection reset",
        "timed out",
    )
    return any(tok in text for tok in transient_tokens)


class RiverClient:
    """Budget-guarded wrapper around ``river_client`` for Qwen4 sampling, SFT, and RL."""

    def __init__(
        self,
        budget_guard: BudgetGuard,
        *,
        base_model: str = DEFAULT_RIVER_MODEL,
        reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        default_max_tokens: int = DEFAULT_MAX_TOKENS,
        rollout_log_path: str | Path | None = DEFAULT_ROLLOUT_LOG_PATH,
        api_key: str | None = None,
        sdk_client: Any = None,
        renderer: Any = None,
        http_max_concurrency: int = 24,
        max_retries: int = 3,
        retry_base_delay_sec: float = 1.5,
    ) -> None:
        self.budget_guard = budget_guard
        self.base_model = base_model
        self.reasoning_effort = reasoning_effort
        self.default_max_tokens = int(default_max_tokens)
        self.rollout_log_path = Path(rollout_log_path) if rollout_log_path is not None else None
        self._api_key = api_key or os.environ.get("RIVER_API_KEY", "")
        self._sdk_client = sdk_client
        self._owns_sdk_client = sdk_client is None
        self._renderer = renderer
        self.http_max_concurrency = max(1, int(http_max_concurrency))
        self.max_retries = int(max_retries)
        self.retry_base_delay_sec = float(retry_base_delay_sec)

    def __repr__(self) -> str:
        return (
            f"RiverClient(base_model={self.base_model!r}, "
            f"reasoning_effort={self.reasoning_effort!r}, "
            f"default_max_tokens={self.default_max_tokens})"
        )

    @property
    def sdk(self) -> Any:
        if self._sdk_client is None:
            if not self._api_key:
                raise RuntimeError("RIVER_API_KEY environment variable is not set")
            import river_client as river

            self._sdk_client = river.Client(api_key=self._api_key)
        return self._sdk_client

    @property
    def renderer(self) -> Any:
        if self._renderer is None:
            from river_client.renderers import get_renderer

            self._renderer = get_renderer(
                self.base_model,
                reasoning_effort=self.reasoning_effort,
            )
        return self._renderer

    def close(self) -> None:
        if self._sdk_client is not None and self._owns_sdk_client:
            self._sdk_client.close()
            self._sdk_client = None

    def __enter__(self) -> "RiverClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @staticmethod
    def _is_timeout_error(exc: Exception) -> bool:
        cls_name = type(exc).__name__.lower()
        if "timeout" in cls_name:
            return True
        msg = f"{type(exc).__name__}: {exc}".lower()
        return "readtimeout" in msg or "timed out" in msg or "deadline_exceeded" in msg

    def _call_with_retry(self, fn: Callable[[], Any], *, op_name: str) -> Any:
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return fn()
            except Exception as exc:
                last_err = exc
                eff_max_retries = (
                    min(1, self.max_retries) if self._is_timeout_error(exc) else self.max_retries
                )
                if attempt < eff_max_retries and _is_transient_river_error(exc):
                    jitter = random.uniform(0.85, 1.15)
                    delay = self.retry_base_delay_sec * (2**attempt) * jitter
                    time.sleep(delay)
                    continue
                raise
        assert last_err is not None
        raise last_err

    def health_and_capabilities(self) -> dict[str, Any]:
        """Zero-cost metadata check verifying River health and authorized models."""
        healthy = bool(self._call_with_retry(self.sdk.health_check, op_name="health_check"))
        models = list(
            self._call_with_retry(self.sdk.get_capabilities, op_name="get_capabilities")
        )
        server_caps = self._call_with_retry(
            lambda: self.sdk.get_server_capabilities(model_name=self.base_model),
            op_name="get_server_capabilities",
        )
        model_features = sorted(
            getattr(server_caps, "model_features", {}).get(self.base_model, ())
        )
        return {
            "healthy": healthy,
            "target_model_authorized": self.base_model in models,
            "authorized_models_count": len(models),
            "authorized_models": models,
            "server_features": sorted(getattr(server_caps, "features", ())),
            "target_model_features": model_features,
        }

    @contextmanager
    def open_session(self, *, timeout: float = 600.0, **tags: Any) -> Iterator[Any]:
        """Open a River GPU training session that cleanly releases resources on exit."""
        with self.sdk.session(timeout=timeout, **tags) as session:
            yield session

    def create_lora_model(
        self,
        session: Any,
        *,
        rank: int = 16,
        train_unembed: bool = False,
        seed: int = 0,
        checkpoint: str | Any | None = None,
        timeout: float = 600.0,
    ) -> Any:
        """Create a trainable LoRA adapter on ``self.base_model`` inside ``session``."""
        import river_client as river

        lora_cfg = river.LoraConfig(
            rank=int(rank),
            train_unembed=bool(train_unembed),
            seed=int(seed),
        )
        return self._call_with_retry(
            lambda: session.create_model(
                base_model=self.base_model,
                tokenizer=self.renderer.tokenizer,
                lora=lora_cfg,
                checkpoint=checkpoint,
                timeout=timeout,
            ),
            op_name="create_model",
        )

    @staticmethod
    def _normalize_messages(
        prompt_or_messages: str | Sequence[Mapping[str, Any]],
        *,
        system_prompt: str | None = None,
    ) -> list[dict[str, Any]]:
        msgs: list[dict[str, Any]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        if isinstance(prompt_or_messages, str):
            msgs.append({"role": "user", "content": prompt_or_messages})
        else:
            for m in prompt_or_messages:
                msgs.append(dict(m))
        return msgs

    def _normalize_raw_sample_text(self, sample_text: str) -> str:
        """Restore prefilled ``<think>`` when Qwen4Renderer enabled thinking."""
        cleaned = sample_text
        for stop_str in self.renderer.get_stop_strings():
            if cleaned.endswith(stop_str):
                cleaned = cleaned[: -len(stop_str)]
                break
        if getattr(self.renderer, "thinking", False) and not cleaned.lstrip().startswith(
            "<think>"
        ):
            cleaned = "<think>" + cleaned
        return cleaned

    def _append_rollout_logs(self, records: Sequence[dict[str, Any]]) -> None:
        if self.rollout_log_path is None or not records:
            return
        self.rollout_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.rollout_log_path.open("a", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                for rec in records:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _inject_qwen4_reasoning_effort_prefix(
        self,
        messages: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Prepend Qwen4's exact reasoning-effort system line for HTTP/gRPC parity."""
        out = [dict(m) for m in messages]
        if self.reasoning_effort != "low":
            return out
        prefix = "Reasoning effort is set to low."
        if out and out[0].get("role") == "system":
            existing = str(out[0].get("content") or "")
            if prefix not in existing:
                out[0]["content"] = f"{prefix}\n{existing}" if existing else prefix
        else:
            out.insert(0, {"role": "system", "content": prefix})
        return out

    def _sample_base_via_http(
        self,
        *,
        messages_batch: Sequence[Sequence[Mapping[str, Any]]],
        prompt_token_ids_batch: Sequence[Sequence[int]],
        ids_labels: Sequence[str],
        stage: str,
        num_samples: int,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int | None,
        timeout_sec: float,
    ) -> tuple[list[list[RolloutSample]], int, int, int, set[str]]:
        import httpx

        if not self._api_key:
            raise RuntimeError("RIVER_API_KEY environment variable is not set")

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        conditioned_batch = [
            self._inject_qwen4_reasoning_effort_prefix(msgs) for msgs in messages_batch
        ]

        results_grid: list[list[RolloutSample | None]] = [
            [None] * num_samples for _ in range(len(conditioned_batch))
        ]
        log_grid: list[list[dict[str, Any] | None]] = [
            [None] * num_samples for _ in range(len(conditioned_batch))
        ]
        tasks = [
            (p_idx, s_idx)
            for p_idx in range(len(conditioned_batch))
            for s_idx in range(num_samples)
        ]

        limits = httpx.Limits(
            max_connections=max(32, self.http_max_concurrency + 8),
            max_keepalive_connections=max(24, self.http_max_concurrency),
        )

        total_prompt = 0
        total_cached = 0
        total_comp = 0
        request_ids: set[str] = set()

        with httpx.Client(timeout=timeout_sec, limits=limits) as http:

            def _run_one(p_idx: int, s_idx: int) -> tuple[int, int, RolloutSample, dict[str, Any]]:
                msgs = conditioned_batch[p_idx]
                payload: dict[str, Any] = {
                    "model": self.base_model,
                    "messages": msgs,
                    "max_tokens": int(max_tokens),
                    "temperature": float(temperature),
                    "top_p": float(top_p),
                }
                if self.reasoning_effort:
                    payload["reasoning_effort"] = (
                        "none" if self.reasoning_effort == "off" else self.reasoning_effort
                    )
                if seed is not None:
                    payload["seed"] = int(seed) + s_idx

                def _post_once(body: dict[str, Any] = payload) -> httpx.Response:
                    resp = http.post(
                        "https://api.river.ai/v1/chat/completions",
                        headers=headers,
                        json=body,
                    )
                    if resp.status_code in (429, 500, 502, 503, 504):
                        resp.raise_for_status()
                    return resp

                resp = self._call_with_retry(_post_once, op_name="http.chat_completions")
                resp.raise_for_status()
                data = resp.json()
                req_id = str(
                    resp.headers.get("x-river-request-id") or data.get("id") or ""
                )

                choice = (data.get("choices") or [{}])[0]
                msg_obj = choice.get("message") or {}
                reasoning_txt = str(msg_obj.get("reasoning_content") or "")
                content_txt = str(msg_obj.get("content") or "")
                finish_reason = str(choice.get("finish_reason") or "")

                if reasoning_txt and not content_txt and finish_reason == "length":
                    # Truncated mid-thought before closing </think>
                    raw_text = f"<think>{reasoning_txt}"
                elif reasoning_txt:
                    raw_text = f"<think>{reasoning_txt}</think>\n{content_txt}"
                else:
                    raw_text = content_txt

                visible_text, cot_text = split_cot(raw_text)
                usage = data.get("usage") or {}
                p_toks = int(
                    usage.get("prompt_tokens")
                    or len(prompt_token_ids_batch[p_idx])
                    or max(64, len(str(msgs)) // 3)
                )
                p_details = usage.get("prompt_tokens_details") or {}
                cached_toks = int(p_details.get("cached_tokens") or 0)
                c_toks = int(usage.get("completion_tokens") or max(1, len(raw_text) // 4))

                rollout = RolloutSample(
                    prompt_id=ids_labels[p_idx],
                    sample_index=s_idx,
                    prompt_token_ids=list(prompt_token_ids_batch[p_idx]),
                    tokens=[],
                    logprobs=[],
                    raw_text=raw_text,
                    cot_text=cot_text,
                    visible_text=visible_text,
                    stop_reason=finish_reason,
                    prompt_tokens=p_toks,
                    cached_prompt_tokens=cached_toks,
                    completion_tokens=c_toks,
                    token_data_is_exact=False,
                    request_id=req_id,
                    policy_version_id=None,
                )
                log_rec = rollout.to_log_dict(
                    stage=stage,
                    base_model=self.base_model,
                    checkpoint=None,
                    reasoning_effort=self.reasoning_effort,
                    messages=msgs,
                )
                self._append_rollout_logs([log_rec])
                return p_idx, s_idx, rollout, log_rec

            max_workers = min(self.http_max_concurrency, max(1, len(tasks)))
            try:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futures = [pool.submit(_run_one, p_idx, s_idx) for p_idx, s_idx in tasks]
                    for fut in as_completed(futures):
                        p_idx, s_idx, rollout, log_rec = fut.result()
                        results_grid[p_idx][s_idx] = rollout
                        log_grid[p_idx][s_idx] = log_rec
                        if rollout.request_id:
                            request_ids.add(rollout.request_id)
                        total_prompt += rollout.prompt_tokens
                        total_cached += rollout.cached_prompt_tokens
                        total_comp += rollout.completion_tokens
            finally:
                if total_prompt > 0 or total_comp > 0:
                    self.budget_guard.record_usage(
                        stage=stage,
                        provider="river",
                        model=f"{self.base_model}:inference",
                        action="sample",
                        prompt_tokens=total_prompt,
                        cached_prompt_tokens=total_cached,
                        completion_tokens=total_comp,
                        metadata={
                            "transport": "http_chat_completions",
                            "num_prompts": len(messages_batch),
                            "num_samples": int(num_samples),
                            "max_tokens": int(max_tokens),
                            "reasoning_effort": self.reasoning_effort,
                            "http_max_concurrency": self.http_max_concurrency,
                            "completed_rollouts": sum(
                                1 for row in results_grid for item in row if item is not None
                            ),
                            "request_ids": sorted(request_ids),
                        },
                    )

        final_grid: list[list[RolloutSample]] = [
            [item for item in row if item is not None] for row in results_grid
        ]
        return final_grid, total_prompt, total_cached, total_comp, request_ids

    def sample_prompts(
        self,
        prompts: Sequence[str | Sequence[Mapping[str, Any]]],
        *,
        stage: str,
        prompt_ids: Sequence[str] | None = None,
        system_prompt: str | None = None,
        model: Any = None,
        session: Any = None,
        checkpoint: str | Any | None = None,
        num_samples: int = 1,
        max_tokens: int | None = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = -1,
        seed: int | None = 0,
        return_expert_routing: bool = False,
        use_http_for_base: bool = True,
        timeout_sec: float = 360.0,
    ) -> list[list[RolloutSample]]:
        """Sample completions with pre-flight BudgetGuard check and raw CoT preservation.

        Supports three sampling paths:
        1. ``model`` (live ``river.Model`` in an active training session — Zero-KL parity;
           at ``model.step == 0``, zero-initialized LoRA B=0 gives exact base model ``theta_0``),
        2. ``checkpoint`` (saved ``river://`` LoRA checkpoint via ``session`` or ``client``),
        3. Base model ``self.base_model`` (concurrent ``/v1/chat/completions`` HTTP endpoint at
           $0.06/$0.36 per 1M tokens with zero local tokenizer load, with automatic Zero-KL
           LoRA session fallback if needed).
        """
        if not prompts:
            return []
        eff_max_tokens = int(max_tokens if max_tokens is not None else self.default_max_tokens)
        if eff_max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {eff_max_tokens}")

        ids_labels = (
            [str(pid) for pid in prompt_ids]
            if prompt_ids is not None
            else [f"prompt_{idx}" for idx in range(len(prompts))]
        )
        if len(ids_labels) != len(prompts):
            raise ValueError("prompt_ids length must match prompts length")

        messages_batch = [
            self._normalize_messages(p, system_prompt=system_prompt) for p in prompts
        ]
        is_pure_http_base = (
            model is None
            and session is None
            and checkpoint is None
            and self._owns_sdk_client
            and use_http_for_base
        )

        if is_pure_http_base and self._renderer is None:
            prompt_token_ids_batch: list[list[int]] = [[] for _ in messages_batch]
            stop_strings: list[str] = []
            est_prompt_tokens = sum(
                max(64, len(str(msgs)) // 3) * int(num_samples) for msgs in messages_batch
            )
        else:
            prompt_token_ids_batch = [
                list(self.renderer.build_prompt_token_ids(msgs)) for msgs in messages_batch
            ]
            stop_strings = list(self.renderer.get_sampler_stop_strings())
            est_prompt_tokens = sum(
                len(pids) * int(num_samples) for pids in prompt_token_ids_batch
            )

        est_comp_per_sample = (
            min(eff_max_tokens, 2400) if is_pure_http_base else eff_max_tokens
        )
        est_comp_tokens = len(prompts) * int(num_samples) * est_comp_per_sample
        est_pricing_model = (
            f"{self.base_model}:inference" if is_pure_http_base else self.base_model
        )
        est_usd = self.budget_guard.estimate_cost_usd(
            est_pricing_model,
            "sample",
            prompt_tokens=est_prompt_tokens,
            completion_tokens=est_comp_tokens,
        )
        self.budget_guard.check_budget(stage, est_usd)

        ckpt_label = (
            getattr(checkpoint, "path", str(checkpoint))
            if checkpoint is not None
            else (getattr(model, "model_id", None) if model is not None else None)
        )

        if model is not None:
            grouped_raw = self._call_with_retry(
                lambda: model.sample(
                    prompt_token_ids=prompt_token_ids_batch,
                    num_samples=int(num_samples),
                    max_tokens=eff_max_tokens,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    top_k=int(top_k),
                    stop=stop_strings,
                    seed=seed,
                    return_expert_routing=bool(return_expert_routing),
                ),
                op_name="model.sample",
            )
        elif session is not None:
            grouped_raw = self._call_with_retry(
                lambda: session.sample(
                    prompt_token_ids=prompt_token_ids_batch,
                    base_model=self.base_model,
                    checkpoint=checkpoint,
                    num_samples=int(num_samples),
                    max_tokens=eff_max_tokens,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    top_k=int(top_k),
                    stop=stop_strings,
                    seed=seed,
                    return_expert_routing=bool(return_expert_routing),
                    tokenizer=self.renderer.tokenizer,
                ),
                op_name="session.sample",
            )
        elif checkpoint is None and self._owns_sdk_client:
            if use_http_for_base:
                http_ok = False
                try:
                    results_grid, _, _, _, _ = (
                        self._sample_base_via_http(
                            messages_batch=messages_batch,
                            prompt_token_ids_batch=prompt_token_ids_batch,
                            ids_labels=ids_labels,
                            stage=stage,
                            num_samples=int(num_samples),
                            max_tokens=eff_max_tokens,
                            temperature=float(temperature),
                            top_p=float(top_p),
                            seed=seed,
                            timeout_sec=timeout_sec,
                        )
                    )
                    http_ok = True
                except Exception as http_exc:
                    status_attr = getattr(getattr(http_exc, "response", None), "status_code", None)
                    if status_attr not in (400, 403, 404, 422):
                        raise
                if http_ok:
                    return results_grid

            # Training-pool Zero-KL base model sampling: zero-init LoRA (B=0 -> exact theta_0!)
            import river_client as river

            if not stop_strings:
                prompt_token_ids_batch = [
                    list(self.renderer.build_prompt_token_ids(msgs)) for msgs in messages_batch
                ]
                stop_strings = list(self.renderer.get_sampler_stop_strings())

            with self.sdk.session(capacity_hints=True, timeout=timeout_sec) as tmp_sess:
                zero_lora = tmp_sess.create_model(
                    base_model=self.base_model,
                    tokenizer=self.renderer.tokenizer,
                    lora=river.LoraConfig(rank=8, seed=0),
                    timeout=timeout_sec,
                )
                grouped_raw = self._call_with_retry(
                    lambda: zero_lora.sample(
                        prompt_token_ids=prompt_token_ids_batch,
                        num_samples=int(num_samples),
                        max_tokens=eff_max_tokens,
                        temperature=float(temperature),
                        top_p=float(top_p),
                        top_k=int(top_k),
                        stop=stop_strings,
                        seed=seed,
                        return_expert_routing=bool(return_expert_routing),
                        timeout=timeout_sec,
                    ),
                    op_name="zero_init_lora.sample",
                )
        else:
            flat_raw = self._call_with_retry(
                lambda: self.sdk.sample(
                    prompt_token_ids=prompt_token_ids_batch,
                    base_model=self.base_model,
                    checkpoint=checkpoint,
                    num_samples=int(num_samples),
                    max_tokens=eff_max_tokens,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    top_k=int(top_k),
                    stop=stop_strings,
                    seed=seed,
                    tokenizer=self.renderer.tokenizer,
                    timeout=timeout_sec,
                ),
                op_name="client.sample",
            )
            grouped_raw = []
            ns = int(num_samples)
            for p_idx in range(len(prompts)):
                grouped_raw.append(flat_raw[p_idx * ns : (p_idx + 1) * ns])

        total_prompt_tokens = 0
        total_cached_tokens = 0
        total_comp_tokens = 0
        request_ids: set[str] = set()
        results_grid: list[list[RolloutSample]] = []
        log_rows: list[dict[str, Any]] = []

        for p_idx, sample_group in enumerate(grouped_raw):
            p_tok_ids = prompt_token_ids_batch[p_idx]
            group_out: list[RolloutSample] = []
            for s_idx, raw_sample in enumerate(sample_group):
                s_tokens = list(getattr(raw_sample, "tokens", []) or [])
                if s_tokens and hasattr(self.renderer.tokenizer, "decode"):
                    decoded_text = self.renderer.tokenizer.decode(
                        s_tokens, skip_special_tokens=False
                    )
                else:
                    decoded_text = str(raw_sample.text)
                raw_text = self._normalize_raw_sample_text(decoded_text)
                visible_text, cot_text = split_cot(raw_text)

                s_logprobs = [float(lp) for lp in (getattr(raw_sample, "logprobs", []) or [])]
                p_tok_count = int(getattr(raw_sample, "prompt_tokens", 0) or len(p_tok_ids))
                cached_count = int(getattr(raw_sample, "cached_prompt_tokens", 0) or 0)
                c_tok_count = len(s_tokens) if s_tokens else max(1, len(raw_sample.text) // 4)
                req_id = str(getattr(raw_sample, "request_id", "") or "")
                if req_id:
                    request_ids.add(req_id)

                pol_ver = getattr(raw_sample, "policy_version", None)
                pol_id = getattr(pol_ver, "id", None) if pol_ver is not None else None
                routing_keys = (
                    raw_sample.routing_datum_keys(required=False)
                    if hasattr(raw_sample, "routing_datum_keys")
                    else {}
                )

                rollout = RolloutSample(
                    prompt_id=ids_labels[p_idx],
                    sample_index=s_idx,
                    prompt_token_ids=p_tok_ids,
                    tokens=s_tokens,
                    logprobs=s_logprobs,
                    raw_text=raw_text,
                    cot_text=cot_text,
                    visible_text=visible_text,
                    stop_reason=str(getattr(raw_sample, "stop_reason", "")),
                    prompt_tokens=p_tok_count,
                    cached_prompt_tokens=cached_count,
                    completion_tokens=c_tok_count,
                    token_data_is_exact=bool(getattr(raw_sample, "token_data_is_exact", True)),
                    request_id=req_id,
                    policy_version_id=pol_id,
                    routing_datum_keys=dict(routing_keys),
                )
                group_out.append(rollout)
                log_rows.append(
                    rollout.to_log_dict(
                        stage=stage,
                        base_model=self.base_model,
                        checkpoint=ckpt_label,
                        reasoning_effort=self.reasoning_effort,
                        messages=messages_batch[p_idx],
                    )
                )

                total_prompt_tokens += p_tok_count
                total_cached_tokens += cached_count
                total_comp_tokens += c_tok_count

            results_grid.append(group_out)

        self._append_rollout_logs(log_rows)
        self.budget_guard.record_usage(
            stage=stage,
            provider="river",
            model=self.base_model,
            action="sample",
            prompt_tokens=total_prompt_tokens,
            cached_prompt_tokens=total_cached_tokens,
            completion_tokens=total_comp_tokens,
            metadata={
                "num_prompts": len(prompts),
                "num_samples": int(num_samples),
                "max_tokens": eff_max_tokens,
                "reasoning_effort": self.reasoning_effort,
                "checkpoint": ckpt_label,
                "request_ids": sorted(request_ids),
            },
        )
        return results_grid

    def build_sft_datum(
        self,
        user_prompt: str,
        assistant_target: str,
        *,
        reasoning_content: str = "",
        system_prompt: str | None = None,
        normalize_weights: bool = True,
        max_length: int | None = None,
    ) -> dict[str, Any]:
        """Build a pure text-only River ``cross_entropy`` datum aligned to prediction positions."""
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": assistant_target}
        if reasoning_content:
            assistant_msg["reasoning_content"] = reasoning_content
        messages.append(assistant_msg)

        example = self.renderer.build_training_example(
            messages,
            max_length=max_length,
        )
        wire = example.to_dict(
            normalize_weights=normalize_weights,
            shift_weights_for_pre_shift_loss=True,
        )
        input_ids = list(example.input_ids)
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "weights": list(wire["weights"]),
        }

    def run_sft_step(
        self,
        model: Any,
        batch_datums: Sequence[Mapping[str, Any]],
        *,
        stage: str = "gate3_sft",
        lr: float = 1e-4,
        grad_clip_norm: float = 1.0,
        weight_decay: float = 0.0,
        microbatch_size: int = 16,
        loss_reduction: Literal["token_mean", "sequence_mean"] = "token_mean",
    ) -> SFTBatchStats:
        """Execute one budget-guarded LoRA SFT ``cross_entropy`` update step."""
        if not batch_datums:
            raise ValueError("batch_datums cannot be empty")
        if loss_reduction not in ("token_mean", "sequence_mean"):
            raise ValueError(
                f"loss_reduction must be 'token_mean' or 'sequence_mean', got {loss_reduction!r}"
            )

        datums = [dict(d) for d in batch_datums]
        train_tokens = sum(len(d["input_ids"]) for d in datums)
        est_usd = self.budget_guard.estimate_cost_usd(
            self.base_model,
            "sft_train",
            train_tokens=train_tokens,
        )
        self.budget_guard.check_budget(stage, est_usd)

        num_examples = len(datums)
        if loss_reduction == "token_mean":
            total_active_weight = sum(
                sum(float(w) for w in d["weights"]) for d in datums
            )
            denom = total_active_weight if total_active_weight > 0.0 else float(num_examples)
        else:
            denom = float(num_examples)

        scaled_datums: list[dict[str, Any]] = []
        for d in datums:
            scaled = dict(d)
            scaled["weights"] = [float(w) / denom for w in d["weights"]]
            scaled_datums.append(scaled)

        total_loss = 0.0
        mb = max(1, int(microbatch_size))
        for start in range(0, num_examples, mb):
            chunk = scaled_datums[start : start + mb]
            fb = self._call_with_retry(
                lambda c=chunk, z=(start == 0): model.forward_backward(
                    c,
                    loss_fn="cross_entropy",
                    zero_out=z,
                ),
                op_name="sft.forward_backward",
            )
            total_loss += float(fb.metrics.get("loss", 0.0))

        opt_res = self._call_with_retry(
            lambda: model.optim_step(
                lr=float(lr),
                weight_decay=float(weight_decay),
                grad_clip_norm=float(grad_clip_norm),
            ),
            op_name="sft.optim_step",
        )
        pol_ver = getattr(opt_res, "policy_version", None)
        pol_id = getattr(pol_ver, "id", None) if pol_ver is not None else None
        step_num = int(getattr(pol_ver, "step", getattr(model, "step", 0)))

        rec = self.budget_guard.record_usage(
            stage=stage,
            provider="river",
            model=self.base_model,
            action="sft_train",
            train_tokens=train_tokens,
            metadata={
                "step": step_num,
                "loss": round(total_loss, 6),
                "loss_reduction": loss_reduction,
                "num_examples": num_examples,
                "lr": lr,
                "policy_version_id": pol_id,
            },
        )
        return SFTBatchStats(
            step=step_num,
            loss=total_loss,
            train_tokens=train_tokens,
            num_examples=num_examples,
            estimated_usd=rec.estimated_usd,
            policy_version_id=pol_id,
        )

    @staticmethod
    def build_rl_datum(rollout: RolloutSample, token_advantage: float) -> dict[str, Any]:
        """Construct a prediction-aligned RL datum from an exact Zero-KL ``RolloutSample``."""
        if not rollout.prompt_token_ids:
            raise ValueError("RolloutSample.prompt_token_ids must be non-empty")
        if not rollout.token_data_is_exact:
            raise ValueError("RL update requires exact sampled token data (token_data_is_exact=True)")
        if not rollout.tokens or len(rollout.tokens) != len(rollout.logprobs):
            raise ValueError("Sampled tokens and logprobs must be non-empty and equal length")

        p_len = len(rollout.prompt_token_ids)
        c_len = len(rollout.tokens)
        ids = list(rollout.prompt_token_ids) + list(rollout.tokens)
        datum: dict[str, Any] = {
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
            "old_logprobs": [0.0] * (p_len - 1) + list(rollout.logprobs) + [0.0],
            "advantages": [0.0] * (p_len - 1) + [float(token_advantage)] * c_len + [0.0],
        }
        if rollout.routing_datum_keys:
            datum.update(rollout.routing_datum_keys)
        return datum

    def run_rl_step(
        self,
        model: Any,
        rollout_groups: Sequence[Sequence[RolloutSample]],
        reward_groups: Sequence[Sequence[float]],
        *,
        stage: str = "gate4_rl",
        loss_fn: str = "cispo",
        eps_max: float = 6.0,
        lr: float = 1e-5,
        grad_clip_norm: float = 1.0,
        microbatch_size: int = 8,
        standardize_advantages: bool = False,
        normalize: Literal["sequence", "token"] = "sequence",
    ) -> RLStepStats:
        """Execute one synchronous Zero-KL CISPO / importance_sampling / PPO update step."""
        if len(rollout_groups) != len(reward_groups) or not rollout_groups:
            raise ValueError("rollout_groups and reward_groups must be non-empty and aligned")
        if normalize not in ("sequence", "token"):
            raise ValueError(f"normalize must be 'sequence' or 'token', got {normalize!r}")

        all_rewards: list[float] = []
        raw_pairs: list[tuple[RolloutSample, float]] = []
        zero_var_groups = 0

        for r_group, rew_group in zip(rollout_groups, reward_groups):
            if len(r_group) != len(rew_group):
                raise ValueError("Each rollout group must match its reward group length")
            all_rewards.extend(float(x) for x in rew_group)
            advs = compute_group_advantages(
                rew_group,
                standardize=standardize_advantages,
            )
            if all(abs(a) <= 1e-12 for a in advs):
                zero_var_groups += 1
            for sample, adv in zip(r_group, advs):
                raw_pairs.append((sample, adv))

        mean_reward = sum(all_rewards) / float(len(all_rewards)) if all_rewards else 0.0
        zero_var_frac = zero_var_groups / float(len(rollout_groups))

        active_pairs = [(s, a) for s, a in raw_pairs if abs(a) > 1e-12 and len(s.tokens) > 0]
        if not active_pairs:
            # Every group had zero variance — skip server update at $0 training cost
            return RLStepStats(
                step=int(getattr(model, "step", 0)),
                updated=False,
                loss=0.0,
                mean_reward=mean_reward,
                zero_variance_group_frac=zero_var_frac,
                train_tokens=0,
                included_response_tokens=0,
                num_datums=0,
                estimated_usd=0.0,
                policy_version_id=None,
            )

        included_response_tokens = sum(len(s.tokens) for s, _ in active_pairs)
        if normalize == "sequence":
            num_active = float(len(active_pairs))
            datums = [
                self.build_rl_datum(s, a / (float(len(s.tokens)) * num_active))
                for s, a in active_pairs
            ]
        else:
            # Normalize advantages once across total included response tokens (token-mean normalization)
            datums = [
                self.build_rl_datum(s, a / float(included_response_tokens))
                for s, a in active_pairs
            ]

        train_tokens = sum(len(d["input_ids"]) for d in datums)
        est_usd = self.budget_guard.estimate_cost_usd(
            self.base_model,
            "rl_train",
            train_tokens=train_tokens,
        )
        self.budget_guard.check_budget(stage, est_usd)

        policy = model.get_policy_version() if hasattr(model, "get_policy_version") else None
        expected_policy_id = getattr(policy, "id", None) if policy is not None else None

        loss_kwargs: dict[str, float] = {}
        if loss_fn == "cispo":
            loss_kwargs["eps_max"] = float(eps_max)

        total_loss = 0.0
        mb = max(1, int(microbatch_size))
        for start in range(0, len(datums), mb):
            chunk = datums[start : start + mb]
            fb = self._call_with_retry(
                lambda c=chunk, z=(start == 0): model.forward_backward(
                    c,
                    loss_fn=loss_fn,
                    zero_out=z,
                    expected_policy_id=expected_policy_id,
                    **loss_kwargs,
                ),
                op_name="rl.forward_backward",
            )
            total_loss += float(fb.metrics.get("loss", 0.0))

        opt_res = self._call_with_retry(
            lambda: model.optim_step(
                lr=float(lr),
                beta1=0.9,
                beta2=0.95,
                eps=1e-8,
                weight_decay=0.0,
                grad_clip_norm=float(grad_clip_norm),
                expected_policy_id=expected_policy_id,
            ),
            op_name="rl.optim_step",
        )
        pol_ver = getattr(opt_res, "policy_version", None)
        pol_id = getattr(pol_ver, "id", None) if pol_ver is not None else None
        step_num = int(getattr(pol_ver, "step", getattr(model, "step", 0)))

        rec = self.budget_guard.record_usage(
            stage=stage,
            provider="river",
            model=self.base_model,
            action="rl_train",
            train_tokens=train_tokens,
            metadata={
                "step": step_num,
                "loss_fn": loss_fn,
                "normalize": normalize,
                "loss": round(total_loss, 6),
                "mean_reward": round(mean_reward, 6),
                "zero_variance_group_frac": round(zero_var_frac, 4),
                "num_datums": len(datums),
                "included_response_tokens": included_response_tokens,
                "policy_version_id": pol_id,
            },
        )
        return RLStepStats(
            step=step_num,
            updated=True,
            loss=total_loss,
            mean_reward=mean_reward,
            zero_variance_group_frac=zero_var_frac,
            train_tokens=train_tokens,
            included_response_tokens=included_response_tokens,
            num_datums=len(datums),
            estimated_usd=rec.estimated_usd,
            policy_version_id=pol_id,
        )

    def save_checkpoint(
        self,
        model: Any,
        name: str,
        *,
        mode: str = "inference",
        immutable: bool = True,
    ) -> dict[str, Any]:
        """Save LoRA weights (``mode='inference'`` or ``'training'``) to a ``river://`` URI."""
        ckpt = self._call_with_retry(
            lambda: model.save_weights(name, mode=mode, immutable=immutable),
            op_name="model.save_weights",
        )
        return {
            "name": name,
            "path": ckpt.path,
            "step": int(getattr(ckpt, "step", getattr(model, "step", 0))),
            "checkpoint_type": str(getattr(ckpt, "checkpoint_type", mode)),
            "mode": mode,
        }
