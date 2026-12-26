"""Skill Memory: continual learning in plain NumPy."""

__version__ = "0.3.0"

from .learner import ERLearner, SkillMemoryLearner
from .nn import MLP, SlimResNet18
from .protocol import run_protocol

__all__ = ["ERLearner", "MLP", "SkillMemoryLearner", "SlimResNet18", "run_protocol"]
