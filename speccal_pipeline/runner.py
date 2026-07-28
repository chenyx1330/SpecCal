from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from .adapters import IR2MolAdapter, PatchTransAdapter
from .config import LoadedConfig
from .interfaces import BaseModelAdapter
from .types import TestArtifacts, TrainArtifacts
from .utils.io import dump_json, ensure_dir, resolve_path


class PipelineRunner:
    def __init__(self, loaded: LoadedConfig):
        self.loaded = loaded
        self.adapter = self._build_adapter()

    def _build_adapter(self) -> BaseModelAdapter:
        if self.loaded.model == "ir2mol":
            return IR2MolAdapter(self.loaded)
        if self.loaded.model == "patchtrans":
            return PatchTransAdapter(self.loaded)
        raise ValueError(f"Unsupported base model: {self.loaded.model}")

    def run(self) -> Dict[str, Any]:
        out_dir = ensure_dir(resolve_path(self.loaded.base_dir, self.loaded.output_dir))
        run_cfg = self.loaded.data.get("run", {})
        dataset_kind = self.loaded.dataset
        stage_name = "pretrain" if dataset_kind == "sim" else "finetune"

        summary: Dict[str, Any] = {
            "model": self.loaded.model,
            "dataset": dataset_kind,
            "stage": stage_name,
            "output_dir": str(out_dir),
            "artifacts": {},
        }

        trained: Optional[TrainArtifacts] = None
        if bool(run_cfg.get("train", True)):
            trained = self.adapter.train(dataset_kind=dataset_kind, output_dir=out_dir / "train")
            summary["artifacts"]["train"] = {
                "model_ckpt": str(trained.model_ckpt),
                "runtime_config": str(trained.runtime_config_path) if trained.runtime_config_path else None,
            }

        model_ckpt = trained.model_ckpt if trained is not None else self.adapter.resolve_model_ckpt()
        summary["model_ckpt_used"] = str(model_ckpt)

        direct_artifacts: Optional[TestArtifacts] = None
        if bool(run_cfg.get("test_direct", True)):
            direct_artifacts = self.adapter.test_direct(
                model_ckpt=model_ckpt,
                output_dir=out_dir / "test_direct",
            )
            summary["artifacts"]["test_direct"] = {
                "predictions_path": str(direct_artifacts.predictions_path),
                "metrics_path": str(direct_artifacts.metrics_path),
                "metrics": direct_artifacts.metrics,
            }

        if bool(run_cfg.get("test_speccal", True)):
            mcts_artifacts = self.adapter.test_with_speccal(
                model_ckpt=model_ckpt,
                output_dir=out_dir / "test_speccal",
                initial_predictions=(
                    direct_artifacts.predictions_path if direct_artifacts is not None else None
                ),
            )
            summary["artifacts"]["test_speccal"] = {
                "predictions_path": str(mcts_artifacts.predictions_path),
                "metrics_path": str(mcts_artifacts.metrics_path),
                "metrics": mcts_artifacts.metrics,
            }

        dump_json(out_dir / "run_summary.json", summary)
        return summary
