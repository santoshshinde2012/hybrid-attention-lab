"""Registered experiments for this proof of concept. To add one, write a class and list it here."""

from .associative_recall import AssociativeRecall
from .base import Experiment
from .by_hand import ByHand
from .decode_latency import DecodeLatency
from .kv_memory import KVMemory
from .long_context_lm import LongContextLM
from .state_capacity import StateCapacity

ALL_EXPERIMENTS: tuple[type[Experiment], ...] = (
    ByHand,
    KVMemory,
    DecodeLatency,
    AssociativeRecall,
    StateCapacity,
    LongContextLM,
)

__all__ = ["ALL_EXPERIMENTS", "Experiment"]
