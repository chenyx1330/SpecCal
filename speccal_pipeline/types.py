from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional


@dataclass
class TestArtifacts:
    mode: str
    predictions_path: Path
    metrics_path: Path
    metrics: Dict[str, float]
    backend_output_dir: Path


@dataclass
class TrainArtifacts:
    model_ckpt: Path
    runtime_config_path: Optional[Path] = None
