# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause
# Vendored subset compatible with Python 3.9 (no dataclass kw_only).

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Union


Scalar = Union[int, float, bool]


@dataclass
class Action:
    """Base class for all environment actions."""

    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Observation:
    """Base class for all environment observations."""

    done: bool = False
    reward: Optional[Union[bool, int, float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class State:
    """Base class for environment state."""

    episode_id: Optional[str] = None
    step_count: int = 0


@dataclass
class EnvironmentMetadata:
    """Metadata about an environment for documentation and UI purposes."""

    name: str
    description: str
    readme_content: Optional[str] = None
    version: Optional[str] = None
    author: Optional[str] = None
    documentation_url: Optional[str] = None
