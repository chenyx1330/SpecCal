from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from ..config import LoadedConfig
from ..errors import PipelineConfigError
from ..interfaces import BaseModelAdapter
from ..search.ir2mol import IR2MolSpecCalRefiner
from ..types import TestArtifacts, TrainArtifacts
from ..utils.io import dump_json, dump_yaml, ensure_dir, load_yaml, resolve_path
from ..utils.metrics import parse_score_text
from ..utils.process import run_command


class IR2MolAdapter(BaseModelAdapter):
    def __init__(self, loaded: LoadedConfig):
        self.loaded = loaded
        self.cfg: Dict[str, Any] = loaded.data["ir2mol"]
        roots_cfg = loaded.data.get("project_roots", {})
        ir_root = roots_cfg.get("ir2mol", "../base_models/ir2mol")
        self.project_root = resolve_path(loaded.base_dir, ir_root)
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
        data_folder = train_cfg.get("data_folder")
        if not template or not data_folder:
            raise PipelineConfigError(
                "ir2mol.train.template and ir2mol.train.data_folder are required for training"
            )

        runtime_dir = ensure_dir(output_dir / "runtime")
        logs_dir = ensure_dir(output_dir / "logs")

        template_path = self._resolve(template)
        template_yaml = load_yaml(template_path)
        steps = int(train_cfg.get("steps", template_yaml.get("train_steps", 250000)))
        template_yaml["train_steps"] = steps

        runtime_template = runtime_dir / "train_template.runtime.yaml"
        dump_yaml(runtime_template, template_yaml)

        data_folder_path = self._resolve(data_folder)

        if dataset_kind == "real":
            pretrained = train_cfg.get("pretrained_ckpt")
            if not pretrained:
                raise PipelineConfigError(
                    "dataset=real means fine-tune; ir2mol.train.pretrained_ckpt is required"
                )
            cmd = [
                self.python,
                "-m",
                "src.IR2mol_wrapper.scripts.run_fine_tune",
                "--template_path",
                str(runtime_template),
                "--data_folder",
                str(data_folder_path),
                "--pretrained",
                str(self._resolve(pretrained)),
            ]
            log_name = "finetune.log"
        else:
            cmd = [
                self.python,
                "-m",
                "src.IR2mol_wrapper.scripts.run_training",
                "--template_path",
                str(runtime_template),
                "--data_folder",
                str(data_folder_path),
            ]
            log_name = "pretrain.log"

        run_command(
            cmd=cmd,
            cwd=self.project_root,
            log_path=logs_dir / log_name,
        )

        model_ckpt_cfg = train_cfg.get("model_ckpt")
        if model_ckpt_cfg:
            model_ckpt = self._resolve(model_ckpt_cfg)
        else:
            save_model_prefix = template_yaml.get("save_model")
            if not save_model_prefix:
                raise PipelineConfigError(
                    "Unable to infer checkpoint path. "
                    "Set ir2mol.train.model_ckpt or provide save_model in template."
                )
            inferred = f"{save_model_prefix}_step_{steps}.pt"
            model_ckpt = self._resolve_from_project(self.project_root, inferred)

        return TrainArtifacts(model_ckpt=model_ckpt, runtime_config_path=runtime_template)

    def resolve_model_ckpt(self) -> Path:
        test_cfg = self.cfg.get("test_direct", {})
        explicit = test_cfg.get("model_ckpt") or self.cfg.get("model_ckpt")
        if not explicit:
            raise PipelineConfigError(
                "No model checkpoint found. Provide test_direct.model_ckpt "
                "or run training in this pipeline execution."
            )
        return self._resolve(explicit)

    def test_direct(self, model_ckpt: Path, output_dir: Path) -> TestArtifacts:
        test_cfg = self.cfg.get("test_direct", {})
        src_txt = test_cfg.get("src_txt")
        tgt_txt = test_cfg.get("tgt_txt")
        if not src_txt or not tgt_txt:
            raise PipelineConfigError("ir2mol.test_direct.src_txt and tgt_txt are required")

        src_path = self._resolve(src_txt)
        tgt_path = self._resolve(tgt_txt)
        logs_dir = ensure_dir(output_dir / "logs")
        ensure_dir(output_dir)

        predictions_path = output_dir / "predictions.txt"
        n_best = int(test_cfg.get("n_best", 10))
        cmd = [
            "onmt_translate",
            "-model",
            str(model_ckpt),
            "-src",
            str(src_path),
            "-output",
            str(predictions_path),
            "-batch_size",
            str(test_cfg.get("batch_size", 32)),
            "-beam_size",
            str(test_cfg.get("beam_size", 10)),
            "-n_best",
            str(n_best),
            "-min_length",
            str(test_cfg.get("min_length", 5)),
        ]
        gpu = test_cfg.get("gpu", 0)
        if gpu is not None:
            cmd.extend(["-gpu", str(gpu)])

        run_command(
            cmd=cmd,
            cwd=self.project_root,
            log_path=logs_dir / "translate.log",
        )

        score_cmd = [
            self.python,
            "-m",
            "src.IR2mol_wrapper.scripts.score",
            "--tgt_path",
            str(tgt_path),
            "--inference_path",
            str(predictions_path),
            "--n_beams",
            str(n_best),
        ]
        score_completed = run_command(
            cmd=score_cmd,
            cwd=self.project_root,
            log_path=logs_dir / "score.log",
        )

        metrics = parse_score_text(
            (score_completed.stdout or "") + "\n" + (score_completed.stderr or "")
        )
        metrics_path = output_dir / "metrics.json"
        dump_json(metrics_path, metrics)

        return TestArtifacts(
            mode="direct",
            predictions_path=predictions_path,
            metrics_path=metrics_path,
            metrics=metrics,
            backend_output_dir=output_dir,
        )

    def test_with_speccal(
        self,
        model_ckpt: Path,
        output_dir: Path,
        initial_predictions: Optional[Path],
    ) -> TestArtifacts:
        mcts_cfg = self.cfg.get("speccal")
        if not isinstance(mcts_cfg, dict):
            raise PipelineConfigError("Missing ir2mol.speccal config section")

        refiner = IR2MolSpecCalRefiner(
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
