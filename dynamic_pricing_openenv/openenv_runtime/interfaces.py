# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from abc import ABC, abstractmethod

from .types import Action, Observation, State


class Environment(ABC):
    """Base class for environment servers following Gym/Gymnasium-style APIs."""

    def __init__(self, transform: object | None = None) -> None:
        self.transform = transform

    @abstractmethod
    def reset(self) -> Observation:
        """Reset the environment and return initial observation."""

    @abstractmethod
    def step(self, action: Action) -> Observation:
        """Take a step in the environment."""

    @property
    @abstractmethod
    def state(self) -> State:
        """Get the current environment state."""
