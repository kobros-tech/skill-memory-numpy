# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Skill Memory: continual learning in plain NumPy."""

__version__ = "0.5.0"

from .data import Benchmark, load
from .errors import CapacityError
from .interface import Model, ModelFactory, Strategy, check_model
from .learner import ERLearner, SkillMemoryLearner
from .nn import MLP, SlimResNet18
from .protocol import average_forgetting, run_protocol

__all__ = [
    "MLP",
    "Benchmark",
    "CapacityError",
    "ERLearner",
    "Model",
    "ModelFactory",
    "SkillMemoryLearner",
    "SlimResNet18",
    "Strategy",
    "average_forgetting",
    "check_model",
    "load",
    "run_protocol",
]
