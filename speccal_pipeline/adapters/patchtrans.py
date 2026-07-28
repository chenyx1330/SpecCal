from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from ..config import LoadedConfig
from ..errors import PipelineConfigError
from ..interfaces import BaseModelAdapter
from ..search.patchtrans import PatchTransSpecCalRefiner
from ..types import TestArtifacts, TrainArtifacts
from ..utils.io import copy_artifact, dump_json, dump_yaml, ensure_dir, load_yaml, resolve_path
from ..utils.metrics import parse_score_file
from ..utils.process import run_command


class PatchTransAdapter(BaseModelAdapter):
    def __init__(self, loaded: LoadedConfig):
        self.loaded = loaded
        self.cfg: Dict[str, Any] = loaded.data["patchtrans"]
        roots_cfg = loaded.data.get("project_roots", {})
        patch_root = roots_cfg.get("patchtrans", "../base_models/patch_transformer")
        self.project_root = resolve_path(loaded.base_dir, patch_root)
        self.python = loaded.python_executable

    def _resolve(self, value: str | Path) -> Path:
        return resolve_path(self.loaded.base_dir, value)

    @staticmethod
    def _resolve_from_project(project_root: Path, value: str | Path) -> Path:
        p = Path(value)
        if p.is_absolute():
            return p
        return (project_root / p).resolve()

    def train(self, dataset_kind: str, output_dir: Path) -> TrainArtifacts:
        train_cfg = self.cfg.get("train", {})
        template = train_cfg.get("template")
        if not template:
            raise PipelineConfigError("patchtrans.train.template is required")

        runtime_dir = ensure_dir(output_dir / "runtime")
        logs_dir = ensure_dir(output_dir / "logs")

        runtime_cfg = load_yaml(self._resolve(template))
        runtime_cfg["num_epochs"] = int(train_cfg.get("epochs", runtime_cfg.get("num_epochs", 10)))

        if "data" in train_cfg:
            runtime_cfg["data"] = str(self._resolve(train_cfg["data"]))

        for key in ("vocab_smiles", "vocab_formula"):
            if key in train_cfg:
                runtime_cfg[key] = str(self._resolve(train_cfg[key]))

        save_path_cfg = train_cfg.get("save_path")
        if save_path_cfg:
            runtime_cfg["save_path"] = str(self._resolve(save_path_cfg))
        else:
            runtime_cfg["save_path"] = str((output_dir / "backend_train").resolve())

        if dataset_kind == "real":
            pretrained = train_cfg.get("pretrained_ckpt")
            if not pretrained:
                raise PipelineConfigError(
                    "dataset=real means fine-tune; patchtrans.train.pretrained_ckpt is required"
                )
            runtime_cfg["model"] = str(self._resolve(pretrained))

        runtime_yaml = runtime_dir / "train.runtime.yaml"
        dump_yaml(runtime_yaml, runtime_cfg)

        run_command(
            cmd=[self.python, "code/train_main.py", "--para", str(runtime_yaml)],
            cwd=self.project_root,
            log_path=logs_dir / ("finetune.log" if dataset_kind == "real" else "pretrain.log"),
        )

        model_ckpt_cfg = train_cfg.get("model_ckpt")
        if model_ckpt_cfg:
            model_ckpt = self._resolve(model_ckpt_cfg)
        else:
            model_ckpt = self._resolve_from_project(
                self.project_root, Path(runtime_cfg["save_path"]) / "model" / "EPOCH_final.pt"
            )

        return TrainArtifacts(model_ckpt=model_ckpt, runtime_config_path=runtime_yaml)

    def resolve_model_ckpt(self) -> Path:
        test_cfg = self.cfg.get("test_direct", {})
        explicit = test_cfg.get("model_ckpt") or self.cfg.get("model_ckpt")
        if not explicit:
            raise PipelineConfigError(
                "No model checkpoint found. Provide patchtrans.test_direct.model_ckpt "
                "or run training in this pipeline execution."
            )
        return self._resolve(explicit)

    def test_direct(self, model_ckpt: Path, output_dir: Path) -> TestArtifacts:
        test_cfg = self.cfg.get("test_direct", {})
        template = test_cfg.get("template")
        if not template:
            raise PipelineConfigError("patchtrans.test_direct.template is required")

        ensure_dir(output_dir)
        logs_dir = ensure_dir(output_dir / "logs")
        backend_dir = ensure_dir(output_dir / "backend_output")

        runtime_cfg = load_yaml(self._resolve(template))
        runtime_cfg["model"] = str(model_ckpt)
        runtime_cfg["save_path"] = str(backend_dir)

        if "test_data" in test_cfg:
            runtime_cfg["test_data"] = str(self._resolve(test_cfg["test_data"]))

        for key in ("vocab_smiles", "vocab_formula"):
            if key in test_cfg:
                runtime_cfg[key] = str(self._resolve(test_cfg[key]))

        for key in ("beam_width", "n_best", "batch_size", "seed", "testInf"):
            if key in test_cfg:
                runtime_cfg[key] = test_cfg[key]

        runtime_yaml = output_dir / "runtime_inference.yaml"
        dump_yaml(runtime_yaml, runtime_cfg)

        run_command(
            cmd=[self.python, "code/inference_main.py", "--para", str(runtime_yaml)],
            cwd=self.project_root,
            log_path=logs_dir / "inference.log",
        )

        beam_width = int(runtime_cfg.get("beam_width", 10))
        n_best = int(runtime_cfg.get("n_best", 10))
        pred_backend = backend_dir / f"BeamSearch_BW{beam_width}_NB{n_best}_result.txt"
        if not pred_backend.exists():
            raise PipelineConfigError(f"PatchTrans inference output not found: {pred_backend}")

        pred_final = copy_artifact(pred_backend, output_dir / "predictions.txt")
        metrics = parse_score_file(backend_dir / "score_result.txt")
        metrics_path = output_dir / "metrics.json"
        dump_json(metrics_path, metrics)

        return TestArtifacts(
            mode="direct",
            predictions_path=pred_final,
            metrics_path=metrics_path,
            metrics=metrics,
            backend_output_dir=backend_dir,
        )

    def test_with_speccal(
        self,
        model_ckpt: Path,
        output_dir: Path,
        initial_predictions: Optional[Path],
    ) -> TestArtifacts:
        mcts_cfg = self.cfg.get("speccal")
        if not isinstance(mcts_cfg, dict):
            raise PipelineConfigError("Missing patchtrans.speccal config section")

        refiner = PatchTransSpecCalRefiner(
            cfg=mcts_cfg,
            base_dir=self.loaded.base_dir,
            project_root=self.project_root,
            python_executable=self.python,
        )
        return refiner.run(
            model_ckpt=model_ckpt,
            output_dir=output_dir,
            initial_predictions=initial_predictions,
        )
