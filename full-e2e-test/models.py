"""Loads models.json: the single list of supported models and their metric."""
import json
from pathlib import Path

_cfg = json.loads((Path(__file__).parent / "models.json").read_text())
MODELS = _cfg["models"]
TOLERANCE = _cfg["tolerance"]
DEFAULT_QUANT = _cfg["default_quantizations"]
