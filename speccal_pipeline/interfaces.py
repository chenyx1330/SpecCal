from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from .types import TestArtifacts, TrainArtifacts


class BaseModelAdapter(ABC):
    @abstractmethod
    def train(self, dataset_kind: str, output_dir: Path) -> TrainArtifacts:
        raise NotImplementedError

    @abstractmethod
    def resolve_model_ckpt(self) -> Path:
        raise NotImplementedError

    @abstractmethod
    def test_direct(self, model_ckpt: Path, output_dir: Path) -> TestArtifacts:
        raise NotImplementedError

    @abstractmethod
    def test_with_speccal(
        self,
        model_ckpt: Path,
        output_dir: Path,
        initial_predictions: Optional[Path],
    ) -> TestArtifacts:
        raise NotImplementedError
