"""Automated checks for task completion and reward sanity (evaluation harness)."""

from __future__ import annotations

from dataclasses import fields
from typing import Callable, List, Sequence, Tuple

from dynamic_pricing_openenv.environment import DynamicPricingEnvironment
from dynamic_pricing_openenv.models import PricingAction, PricingObservation, PricingScenarioConfig


def rollout_episode(
    env: DynamicPricingEnvironment,
    choose_multiplier: Callable[[PricingObservation], float],
) -> Tuple[List[PricingObservation], DynamicPricingEnvironment]:
    """
    Run one episode with a callback policy (multiplier given last observation).

    Returns:
        Trajectory of observations (including terminal), and the same env instance.
    """
    observations: List[PricingObservation] = []
    obs = env.reset()
    observations.append(obs)
    while not obs.done:
        mult = choose_multiplier(obs)
        obs = env.step(PricingAction(price_multiplier=mult))
        observations.append(obs)
    return observations, env


def grade_runtime_correctness(env: DynamicPricingEnvironment) -> bool:
    """Smoke test: reset/step/state run without error and shapes are consistent."""
    obs = env.reset()
    st = env.state
    assert st.episode_id is not None
    assert st.step_count == 0
    assert isinstance(obs, PricingObservation)
    obs2 = env.step(PricingAction(price_multiplier=1.0))
    assert env.state.step_count >= 1
    assert obs2.reward is not None or obs2.done
    return True


def grade_action_bounds_respected(env: DynamicPricingEnvironment) -> bool:
    """Prices outside [min,max] multipliers should still produce valid finite rewards."""
    cfg = PricingScenarioConfig(horizon=3, seed=123)
    env._default_config = cfg  # noqa: SLF001 - intentional harness hook
    for mult in (-5.0, 0.01, 99.0):
        env.reset()
        o = env.step(PricingAction(price_multiplier=mult))
        if o.reward is None or not isinstance(o.reward, (int, float)):
            return False
        if not (o.reward == o.reward):  # NaN check
            return False
    return True


def grade_surge_window_visible_during_burst(env: DynamicPricingEnvironment) -> bool:
    """When viral is active, observation must expose viral flags (task design)."""
    cfg = PricingScenarioConfig(
        horizon=20,
        seed=7,
        viral_episode_probability=1.0,
        viral_duration_steps=5,
    )
    env._default_config = cfg  # noqa: SLF001
    obs = env.reset()
    if not obs.viral_active and obs.viral_steps_remaining == 0:
        return False
    return True


def grade_profit_matches_components(env: DynamicPricingEnvironment) -> bool:
    """Spot-check profit accounting for one deterministic step."""
    cfg = PricingScenarioConfig(
        horizon=1,
        seed=0,
        initial_inventory=1000.0,
        base_demand=50.0,
        viral_episode_probability=0.0,
        stockout_penalty_per_unit=0.0,
        holding_cost_per_unit=0.0,
        demand_noise_sigma=0.0,
    )
    env._default_config = cfg  # noqa: SLF001
    env.reset()
    o = env.step(PricingAction(price_multiplier=1.0))
    ref = cfg.reference_price
    sold = o.last_units_sold
    expected_profit = sold * (ref - cfg.unit_cost)
    if abs(float(o.reward) - expected_profit) > 1e-6:
        return False
    return True


def summarize_trajectory(observations: Sequence[PricingObservation]) -> dict:
    """Aggregate stats for external scoring / leaderboards."""
    viral_steps = sum(1 for o in observations if o.viral_active)
    stockout_units = sum(o.unmet_demand_last_step for o in observations)
    rewards = [float(o.reward) for o in observations if o.reward is not None]
    return {
        "total_reward": sum(rewards),
        "viral_steps": viral_steps,
        "total_unmet_demand": stockout_units,
        "terminal_inventory": observations[-1].inventory if observations else 0.0,
    }


def observation_field_coverage() -> bool:
    """Grader: observation exposes required economic signals."""
    names = {f.name for f in fields(PricingObservation)}
    required = {
        "inventory",
        "competitor_price_multiplier",
        "elasticity",
        "viral_active",
        "reference_price",
        "last_units_sold",
    }
    return required.issubset(names)


def compare_flat_vs_surge_policy(env: DynamicPricingEnvironment) -> dict:
    """
    Curriculum-friendly benchmark: constant 1.0x vs higher price during viral bursts.

    Returns aggregate metrics for both policies; surge should often win under burst demand.
    """

    def flat_policy(_: PricingObservation) -> float:
        return 1.0

    def surge_policy(obs: PricingObservation) -> float:
        return 1.22 if obs.viral_active else 1.0

    base = PricingScenarioConfig(
        horizon=40,
        seed=42,
        viral_episode_probability=0.55,
        viral_duration_steps=5,
    )
    env._default_config = base  # noqa: SLF001
    traj_flat, _ = rollout_episode(env, flat_policy)
    flat_stats = summarize_trajectory(traj_flat)

    env._default_config = base  # noqa: SLF001
    traj_surge, _ = rollout_episode(env, surge_policy)
    surge_stats = summarize_trajectory(traj_surge)

    return {"flat": flat_stats, "surge": surge_stats}
