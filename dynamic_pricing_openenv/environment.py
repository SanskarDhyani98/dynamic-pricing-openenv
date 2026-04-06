"""Server-side environment: sequential pricing, demand, inventory, viral surges."""

from __future__ import annotations

import math
import random
import uuid
from typing import Optional

from dynamic_pricing_openenv.openenv_runtime.interfaces import Environment

from dynamic_pricing_openenv.models import (
    DynamicPricingState,
    PricingAction,
    PricingObservation,
    PricingScenarioConfig,
)


class DynamicPricingEnvironment(Environment):
    """
    E-commerce dynamic pricing with elasticity, competitor signal, inventory,
    and short viral bursts where demand spikes (surge-pricing window).
    """

    def __init__(self, config: Optional[PricingScenarioConfig] = None) -> None:
        super().__init__(transform=None)
        self._default_config = config or PricingScenarioConfig()
        self._config = PricingScenarioConfig(**vars(self._default_config))
        self._rng = random.Random()
        self._episode_id: Optional[str] = None
        self._step_index = 0
        self._inventory = 0.0
        self._competitor_mult = 1.0
        self._viral_remaining = 0
        self._cooldown_remaining = 0
        self._last_price = 0.0
        self._last_demand = 0.0
        self._last_sold = 0.0
        self._last_unmet = 0.0
        self._cumulative_profit = 0.0
        self._cumulative_revenue = 0.0

    def reset(self) -> PricingObservation:
        cfg = self._default_config
        self._config = PricingScenarioConfig(**vars(cfg))
        self._rng.seed(self._config.seed if self._config.seed is not None else None)
        self._episode_id = str(uuid.uuid4())
        self._step_index = 0
        self._inventory = float(self._config.initial_inventory)
        self._competitor_mult = 1.0
        self._viral_remaining = 0
        self._cooldown_remaining = 0
        self._last_price = float(self._config.reference_price)
        self._last_demand = 0.0
        self._last_sold = 0.0
        self._last_unmet = 0.0
        self._cumulative_profit = 0.0
        self._cumulative_revenue = 0.0

        if self._rng.random() < self._config.viral_episode_probability:
            self._viral_remaining = int(self._config.viral_duration_steps)

        return self._build_observation(done=False, reward=None)

    def step(self, action: PricingAction) -> PricingObservation:
        cfg = self._config
        ref = float(cfg.reference_price)
        low = float(cfg.min_price_multiplier)
        high = float(cfg.max_price_multiplier)
        mult = float(action.price_multiplier)
        mult = max(low, min(high, mult))
        price = ref * mult

        viral_active = self._viral_remaining > 0
        viral_mult = (
            float(cfg.viral_burst_demand_multiplier) if viral_active else 1.0
        )

        rel_price = (price - ref) / ref if ref > 0 else 0.0
        comp = ref * self._competitor_mult
        rel_comp = (comp - price) / ref if ref > 0 else 0.0

        elasticity_term = math.exp(float(cfg.elasticity) * rel_price)
        competitor_term = math.exp(float(cfg.competitor_sensitivity) * rel_comp)
        mean_demand = (
            float(cfg.base_demand)
            * viral_mult
            * elasticity_term
            * competitor_term
        )
        sigma_scale = float(cfg.demand_noise_sigma)
        sigma = max(0.0, mean_demand * sigma_scale) if sigma_scale > 0 else 0.0
        noise = self._rng.gauss(0.0, sigma) if sigma > 0 else 0.0
        demand = max(0.0, mean_demand + noise)

        available = self._inventory
        sold = min(demand, available)
        unmet = max(0.0, demand - available)

        revenue = price * sold
        variable_cost = float(cfg.unit_cost) * sold
        holding = float(cfg.holding_cost_per_unit) * max(0.0, self._inventory - sold)
        stockout_penalty = float(cfg.stockout_penalty_per_unit) * unmet

        if cfg.reward_mode == "revenue":
            step_reward = revenue - stockout_penalty - holding
        else:
            step_reward = revenue - variable_cost - stockout_penalty - holding

        self._cumulative_revenue += revenue
        self._cumulative_profit += revenue - variable_cost - holding - stockout_penalty

        self._inventory = max(0.0, self._inventory - sold)
        self._last_price = price
        self._last_demand = demand
        self._last_sold = sold
        self._last_unmet = unmet

        self._update_competitor()
        self._update_viral_timers()

        self._step_index += 1
        done = self._step_index >= int(cfg.horizon)

        return self._build_observation(done=done, reward=step_reward)

    @property
    def state(self) -> DynamicPricingState:
        return DynamicPricingState(
            episode_id=self._episode_id,
            step_count=self._step_index,
            cumulative_profit=self._cumulative_profit,
            cumulative_revenue=self._cumulative_revenue,
            task_variant=self._config.task_variant,
            extra={
                "inventory": self._inventory,
                "viral_remaining": self._viral_remaining,
                "reward_mode": self._config.reward_mode,
            },
        )

    def _update_competitor(self) -> None:
        cfg = self._config
        shock = self._rng.gauss(0.0, float(cfg.competitor_step_sigma))
        self._competitor_mult += shock
        self._competitor_mult += float(cfg.competitor_mean_reversion) * (
            1.0 - self._competitor_mult
        )
        self._competitor_mult = max(0.5, min(1.5, self._competitor_mult))

    def _update_viral_timers(self) -> None:
        cfg = self._config
        if self._viral_remaining > 0:
            self._viral_remaining -= 1
            if self._viral_remaining == 0:
                self._cooldown_remaining = int(cfg.viral_cooldown_steps)
            return
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return
        if self._rng.random() < 0.08:
            self._viral_remaining = int(cfg.viral_duration_steps)

    def _build_observation(
        self,
        *,
        done: bool,
        reward: float | None,
    ) -> PricingObservation:
        cfg = self._config
        viral_active = self._viral_remaining > 0
        return PricingObservation(
            done=done,
            reward=reward,
            step_index=self._step_index,
            horizon=int(cfg.horizon),
            inventory=self._inventory,
            competitor_price_multiplier=self._competitor_mult,
            elasticity=float(cfg.elasticity),
            viral_active=viral_active,
            viral_steps_remaining=int(self._viral_remaining),
            reference_price=float(cfg.reference_price),
            unit_cost=float(cfg.unit_cost),
            last_price=float(self._last_price),
            last_demand=float(self._last_demand),
            last_units_sold=float(self._last_sold),
            unmet_demand_last_step=float(self._last_unmet),
        )
