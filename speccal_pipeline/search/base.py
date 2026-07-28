from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from ..types import TestArtifacts


class SpecCalRefiner(ABC):
    @abstractmethod
    def run(
        self,
        model_ckpt: Path,
        output_dir: Path,
        initial_predictions: Optional[Path],
    ) -> TestArtifacts:
        raise NotImplementedError
