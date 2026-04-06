# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause
# Minimal HTTP wrapper: POST /reset, POST /step, GET /state

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, Type

from fastapi import Body, FastAPI

from .interfaces import Environment
from .types import Action, Observation


class HTTPEnvServer:
    """Expose Environment.reset/step/state as HTTP endpoints."""

    def __init__(
        self,
        env: Environment,
        action_cls: Type[Action],
        observation_cls: Type[Observation],
    ) -> None:
        self.env = env
        self.action_cls = action_cls
        self.observation_cls = observation_cls

    def register_routes(self, app: FastAPI) -> None:
        @app.get("/")
        async def root() -> Dict[str, Any]:
            """Browser-friendly index; OpenEnv control plane uses the routes below."""
            return {
                "service": app.title,
                "openenv_api": {
                    "POST /reset": "Start an episode; JSON body may be {}.",
                    "POST /step": 'Apply action; JSON body: {"action": {...}, "timeout_s": 15}',
                    "GET /state": "Episode metadata (step_count, episode_id, ...).",
                    "GET /health": "Liveness probe.",
                },
                "docs": "/docs",
                "note": "GET / is informational. RL clients call POST /reset and POST /step.",
            }

        @app.post("/reset")
        async def reset(request: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
            _ = request
            observation = self.env.reset()
            return self._serialize_observation(observation)

        @app.post("/step")
        async def step(request: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
            action_data = dict(request.get("action", {}))
            action = self._deserialize_action(action_data)
            observation = self.env.step(action)
            return self._serialize_observation(observation)

        @app.get("/state")
        async def get_state() -> Dict[str, Any]:
            state = self.env.state
            return asdict(state)

        @app.get("/health")
        async def health() -> Dict[str, str]:
            return {"status": "healthy"}

    def _deserialize_action(self, action_data: Dict[str, Any]) -> Action:
        data = dict(action_data)
        metadata = data.pop("metadata", {})
        action = self.action_cls(**data)
        action.metadata = metadata if isinstance(metadata, dict) else {}
        return action

    def _serialize_observation(self, observation: Observation) -> Dict[str, Any]:
        obs_dict = asdict(observation)
        reward = obs_dict.pop("reward", None)
        done = obs_dict.pop("done", False)
        obs_dict.pop("metadata", None)
        return {"observation": obs_dict, "reward": reward, "done": done}


def create_fastapi_app(
    env: Environment,
    action_cls: Type[Action],
    observation_cls: Type[Observation],
) -> FastAPI:
    app = FastAPI(title="Dynamic Pricing OpenEnv Server")
    server = HTTPEnvServer(env, action_cls, observation_cls)
    server.register_routes(app)
    return app
