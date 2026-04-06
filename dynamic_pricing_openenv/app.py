"""ASGI entrypoint for `uvicorn dynamic_pricing_openenv.app:app`."""

from dynamic_pricing_openenv.openenv_runtime.http_server import create_fastapi_app

from dynamic_pricing_openenv.environment import DynamicPricingEnvironment
from dynamic_pricing_openenv.models import PricingAction, PricingObservation

_env = DynamicPricingEnvironment()
app = create_fastapi_app(_env, PricingAction, PricingObservation)
