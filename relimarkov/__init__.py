"""ReliMarkov 2.0. An interpretable next-video recommender."""

from .events import watch_state
from .model import ReliMarkov

__all__ = ["ReliMarkov", "watch_state"]
__version__ = "2.0.0"
