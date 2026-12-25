import json
from dataclasses import asdict, dataclass
from itertools import accumulate
from pathlib import Path

import yaml

CHECKPOINT_METADATA = "remco.json"


@dataclass
class ModelConfig:
    model: str = "models/Qwen3.5-4B"
    query_tokens: int = 8
    target_groups: tuple[int, ...] = (64, 128, 256)
    grids: tuple[tuple[int, int], ...] = ((1, 1), (1, 2), (2, 2))
    embedding_dim: int = 128
    max_visual_tokens: int = 1024
    resize_to_page: bool = True
    lora_rank: int = 32
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    def __post_init__(self):
        self.target_groups = tuple(self.target_groups)
        self.grids = tuple(tuple(grid) for grid in self.grids)
        if len(self.grids) != len(self.target_groups) or not self.grids:
            raise ValueError("Each grid must have one target-token group")
        if any(n <= 0 for n in self.target_groups):
            raise ValueError("Target-token counts must be positive")
        if any(len(g) != 2 or min(g) <= 0 for g in self.grids):
            raise ValueError("Grids must contain positive row and column counts")
        if min(self.query_tokens, self.embedding_dim, self.max_visual_tokens, self.lora_rank, self.lora_alpha) <= 0:
            raise ValueError("Token counts, dimensions and LoRA sizes must be positive")
        if not 0 <= self.lora_dropout < 1:
            raise ValueError("LoRA dropout must lie in [0, 1)")
        asset_path(self.model, Path("."))

    @property
    def budgets(self):
        return tuple(accumulate(self.target_groups))

    @property
    def crop_ends(self):
        return tuple(accumulate(r * c for r, c in self.grids))

    def to_dict(self):
        return asdict(self)


def asset_path(value: str, root: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        raise ValueError("Use a relative asset path under --root")
    if ".." in path.parts:
        raise ValueError("Asset paths must stay within --root")
    return root / path


def read_checkpoint_metadata(path: str | Path) -> dict:
    """Read the current checkpoint metadata or its historical filename."""
    directory = Path(path)
    try:
        data = (directory / CHECKPOINT_METADATA).read_text()
    except FileNotFoundError:
        data = (directory / "mure.json").read_text()
    return json.loads(data)


def load_settings(path: Path) -> dict:
    """Read plain YAML configurations, with support for legacy JSON files."""
    settings = json.loads(path.read_text()) if path.suffix == ".json" else yaml.safe_load(path.read_text())
    if not isinstance(settings, dict) or not {"model", "training"} <= settings.keys():
        raise ValueError("Configuration must contain model and training mappings")
    if not all(isinstance(settings[key], dict) for key in ("model", "training")):
        raise ValueError("Model and training settings must be mappings")
    return settings
