"""Typed Action, Observation, and State for the dynamic pricing environment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Literal

from dynamic_pricing_openenv.openenv_runtime.types import Action, Observation, State

RewardMode = Literal["profit", "revenue"]


@dataclass
class PricingScenarioConfig:
    """Episode configuration for reproducible scenarios and curriculum tasks."""

    horizon: int = 30
    reference_price: float = 100.0
    unit_cost: float = 45.0
    initial_inventory: float = 500.0
    base_demand: float = 80.0
    elasticity: float = -1.8
    competitor_sensitivity: float = 0.9
    min_price_multiplier: float = 0.55
    max_price_multiplier: float = 1.65
    viral_burst_demand_multiplier: float = 2.4
    viral_episode_probability: float = 0.35
    viral_duration_steps: int = 4
    viral_cooldown_steps: int = 6
    competitor_step_sigma: float = 0.04
    competitor_mean_reversion: float = 0.12
    stockout_penalty_per_unit: float = 2.5
    holding_cost_per_unit: float = 0.15
    demand_noise_sigma: float = 0.06
    reward_mode: RewardMode = "profit"
    seed: int | None = None
    task_variant: str = "default"


@dataclass
class PricingAction(Action):
    """
    Agent chooses a price as a multiplier of the (observed) reference price.

    Example: price_multiplier=1.1 -> price = reference_price * 1.1
    """

    price_multiplier: float = 1.0


@dataclass
class PricingObservation(Observation):
    """Market signals visible before choosing the next price."""

    step_index: int = 0
    horizon: int = 30
    inventory: float = 0.0
    competitor_price_multiplier: float = 1.0
    elasticity: float = 0.0
    viral_active: bool = False
    viral_steps_remaining: int = 0
    reference_price: float = 100.0
    unit_cost: float = 0.0
    last_price: float = 100.0
    last_demand: float = 0.0
    last_units_sold: float = 0.0
    unmet_demand_last_step: float = 0.0


@dataclass
class DynamicPricingState(State):
    """Episode metadata for trainers, evaluators, and automated graders."""

    cumulative_profit: float = 0.0
    cumulative_revenue: float = 0.0
    task_variant: str = "default"
    extra: Dict[str, Any] = field(default_factory=dict)
