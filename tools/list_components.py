"""Print components from this checkout, even before editable installation."""

import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from smallpolyp.discovery import discover_components
from smallpolyp.registry import ALGORITHMS, DATASETS, LOSSES, MODELS

discover_components()
print("datasets:  ", ", ".join(DATASETS.names()))
print("models:    ", ", ".join(MODELS.names()))
print("losses:    ", ", ".join(LOSSES.names()))
print("algorithms:", ", ".join(ALGORITHMS.names()))
