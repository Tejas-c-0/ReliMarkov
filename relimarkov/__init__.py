"""ReliMarkov 3.0. Adaptive tag ranking and creator-first recommendation."""

from .events import watch_state
from .model import ReliMarkov

__all__ = ["ReliMarkov", "watch_state"]
__version__ = "3.0.0"
