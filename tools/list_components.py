"""Print all discovered datasets, models, losses and algorithms."""

from smallpolyp.discovery import discover_components
from smallpolyp.registry import ALGORITHMS, DATASETS, LOSSES, MODELS


discover_components()
print("datasets:  ", ", ".join(DATASETS.names()))
print("models:    ", ", ".join(MODELS.names()))
print("losses:    ", ", ".join(LOSSES.names()))
print("algorithms:", ", ".join(ALGORITHMS.names()))
