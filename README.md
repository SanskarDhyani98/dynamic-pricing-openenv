# Dynamic Pricing OpenEnv

OpenEnv-style reinforcement learning environment for **e-commerce dynamic pricing**: the agent sets `price_multiplier` each period; demand depends on **elasticity**, a **competitor** signal, **inventory**, and optional **viral / surge** bursts. Reward is **profit** or **revenue** per step (configurable).

## Requirements

- Python **3.9+** (3.10+ recommended if you switch to official [`openenv-core`](https://pypi.org/project/openenv-core/) from PyPI)

## Install

```bash
cd openaienv
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest
```

## Run the HTTP server

```bash
export PYTHONPATH=.
python -m dynamic_pricing_openenv
```

- **Index:** [http://127.0.0.1:8000/](http://127.0.0.1:8000/) — JSON overview of endpoints  
- **Interactive API:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) — Swagger UI (`Try it out` on `POST /reset`, `POST /step`)  
- **OpenEnv endpoints:** `POST /reset`, `POST /step`, `GET /state`, `GET /health`

## API quick reference

1. `POST /reset` with body `{}` — start episode; response has `observation`, `reward`, `done`.
2. `POST /step` with body:

```json
{
  "action": { "price_multiplier": 1.05 },
  "timeout_s": 15
}
```

3. `GET /state` — episode metadata (`episode_id`, `step_count`, cumulative totals, etc.).

## Python client (same machine)

```python
from dynamic_pricing_openenv import DynamicPricingEnv, PricingAction

client = DynamicPricingEnv(base_url="http://127.0.0.1:8000")
r = client.reset()
while not r.done:
    r = client.step(PricingAction(price_multiplier=1.1))
```

## In-process env (no HTTP)

```python
from dynamic_pricing_openenv import DynamicPricingEnvironment, PricingAction, PricingScenarioConfig

env = DynamicPricingEnvironment(PricingScenarioConfig(horizon=20, seed=1))
obs = env.reset()
while not obs.done:
    obs = env.step(PricingAction(price_multiplier=1.0))
```

## Tests

```bash
PYTHONPATH=. pytest tests/ -v
```

## Layout

| Path | Purpose |
|------|---------|
| `dynamic_pricing_openenv/environment.py` | `DynamicPricingEnvironment` (`reset` / `step` / `state`) |
| `dynamic_pricing_openenv/models.py` | `PricingAction`, `PricingObservation`, `PricingScenarioConfig`, `DynamicPricingState` |
| `dynamic_pricing_openenv/app.py` | FastAPI `app` for uvicorn |
| `dynamic_pricing_openenv/client.py` | `DynamicPricingEnv` HTTP client |
| `dynamic_pricing_openenv/graders.py` | Automated checks / rollouts for evaluation |
| `dynamic_pricing_openenv/openenv_runtime/` | Minimal OpenEnv-compatible HTTP + types (works on Python 3.9) |

## License

Runtime types in `openenv_runtime/` retain Meta BSD-style headers where vendored. Add your own license for the rest of the repo if you publish it.
