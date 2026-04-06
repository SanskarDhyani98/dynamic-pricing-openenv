"""HTTP client for the dynamic pricing environment (OpenEnv HTTPEnvClient)."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict

from dynamic_pricing_openenv.openenv_runtime.client_types import StepResult
from dynamic_pricing_openenv.openenv_runtime.http_client import HTTPEnvClient

from dynamic_pricing_openenv.models import DynamicPricingState, PricingAction, PricingObservation


class DynamicPricingEnv(HTTPEnvClient[PricingAction, PricingObservation]):
    """Sync client: reset(), step(), state() against a running OpenEnv HTTP server."""

    def _step_payload(self, action: PricingAction) -> dict:
        payload = asdict(action)
        return payload

    def _parse_result(self, payload: dict) -> StepResult[PricingObservation]:
        obs_inner = payload.get("observation", {})
        reward = payload.get("reward")
        done = bool(payload.get("done", False))
        meta = obs_inner.pop("metadata", {}) if isinstance(obs_inner, dict) else {}
        observation = PricingObservation(
            **obs_inner,
            metadata=meta if isinstance(meta, dict) else {},
        )
        return StepResult(observation=observation, reward=reward, done=done)

    def _parse_state(self, payload: dict) -> DynamicPricingState:
        return DynamicPricingState(
            episode_id=payload.get("episode_id"),
            step_count=int(payload.get("step_count", 0)),
            cumulative_profit=float(payload.get("cumulative_profit", 0.0)),
            cumulative_revenue=float(payload.get("cumulative_revenue", 0.0)),
            task_variant=str(payload.get("task_variant", "default")),
            extra=payload.get("extra") if isinstance(payload.get("extra"), dict) else {},
        )
