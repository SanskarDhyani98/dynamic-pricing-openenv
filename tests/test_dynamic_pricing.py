"""Tests for OpenEnv interface compliance and domain dynamics."""

from dynamic_pricing_openenv.environment import DynamicPricingEnvironment
from dynamic_pricing_openenv.graders import (
    compare_flat_vs_surge_policy,
    grade_action_bounds_respected,
    grade_profit_matches_components,
    grade_runtime_correctness,
    grade_surge_window_visible_during_burst,
    observation_field_coverage,
    rollout_episode,
    summarize_trajectory,
)
from dynamic_pricing_openenv.models import PricingAction, PricingScenarioConfig


def test_openenv_interface_triple() -> None:
    env = DynamicPricingEnvironment()
    assert grade_runtime_correctness(env) is True
    st = env.state
    assert st.step_count >= 1


def test_graders_and_observation_contract() -> None:
    assert observation_field_coverage() is True
    env = DynamicPricingEnvironment()
    assert grade_action_bounds_respected(env) is True
    assert grade_surge_window_visible_during_burst(env) is True
    assert grade_profit_matches_components(env) is True


def test_episode_rollout_terminates() -> None:
    env = DynamicPricingEnvironment(
        PricingScenarioConfig(horizon=5, seed=1, viral_episode_probability=0.0)
    )

    def policy(obs) -> float:
        return 1.05 if obs.competitor_price_multiplier > 1.0 else 0.95

    traj, _ = rollout_episode(env, policy)
    assert traj[-1].done is True
    assert len(traj) == 6
    stats = summarize_trajectory(traj)
    assert "total_reward" in stats


def test_surge_benchmark_policy() -> None:
    env = DynamicPricingEnvironment()
    report = compare_flat_vs_surge_policy(env)
    assert "flat" in report and "surge" in report


def test_sequential_inventory_coupling() -> None:
    cfg = PricingScenarioConfig(
        horizon=10,
        seed=99,
        initial_inventory=5.0,
        base_demand=200.0,
        viral_episode_probability=0.0,
        demand_noise_sigma=0.0,
        stockout_penalty_per_unit=10.0,
    )
    env = DynamicPricingEnvironment(cfg)
    env.reset()
    total_unmet = 0.0
    obs = env.step(PricingAction(price_multiplier=1.0))
    total_unmet += obs.unmet_demand_last_step
    while not obs.done:
        obs = env.step(PricingAction(price_multiplier=1.0))
        total_unmet += obs.unmet_demand_last_step
    assert total_unmet > 0.0
