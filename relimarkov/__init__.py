"""ReliMarkov 2.1. A creator-first next-video recommender."""

from .events import watch_state
from .model import ReliMarkov

__all__ = ["ReliMarkov", "watch_state"]
__version__ = "2.1.0"
