from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from ..errors import PipelineConfigError
from ..types import TestArtifacts
from ..utils.io import dump_json, ensure_dir, resolve_path
from ..utils.metrics import parse_score_text
from ..utils.process import run_command
from .base import SpecCalRefiner


class IR2MolSpecCalRefiner(SpecCalRefiner):
    def __init__(
        self,
        cfg: Dict[str, Any],
        base_dir: Path,
        project_root: Path,
        python_executable: str,
    ):
        self.cfg = cfg
        self.base_dir = base_dir
        self.project_root = project_root
        self.python = python_executable

    def _resolve(self, value: str | Path) -> Path:
        return resolve_path(self.base_dir, value)

    def run(
        self,
        model_ckpt: Path,
        output_dir: Path,
        initial_predictions: Optional[Path],
    ) -> TestArtifacts:
        ensure_dir(output_dir)
        logs_dir = ensure_dir(output_dir / "logs")

        spectra_file = self._resolve(self.cfg["spectra_file"])
        target_spectra_file = self._resolve(self.cfg["target_spectra_file"])
        tgt_txt = self._resolve(self.cfg["tgt_txt"])
        reward_mode = str(self.cfg.get("reward_mode", "chem")).lower().strip()

        initial_file_cfg = self.cfg.get("initial_predictions_file")
        if initial_predictions is None and initial_file_cfg is None:
            raise PipelineConfigError(
                "IR2Mol SpecCal requires initial predictions. "
                "Set run.test_direct=true or configure speccal.initial_predictions_file."
            )
        initial_predictions_file = (
            initial_predictions if initial_predictions is not None else self._resolve(initial_file_cfg)
        )

        cmd = [
            self.python,
            "-m",
            "src.main_new",
            "--device",
            str(self.cfg.get("device", "cuda")),
            "--spectra_file",
            str(spectra_file),
            "--target_spectra_file",
            str(target_spectra_file),
            "--initial_predictions_file",
            str(initial_predictions_file),
            "--ir2mol_model",
            str(model_ckpt),
            "--output_dir",
            str(output_dir),
            "--mcts_iterations",
            str(self.cfg.get("mcts_iterations", 30)),
            "--reward_threshold",
            str(self.cfg.get("reward_threshold", 0.85)),
            "--mcts_c",
            str(self.cfg.get("mcts_c", 1.4)),
            "--sample_tokens",
            str(self.cfg.get("sample_tokens", 2)),
            "--num_pos",
            str(self.cfg.get("num_pos", 1)),
            "--temperature",
            str(self.cfg.get("temperature", 1.0)),
            "--max_sampling_attempts",
            str(self.cfg.get("max_sampling_attempts", 5)),
            "--formula_penalty_weight",
            str(self.cfg.get("formula_penalty_weight", 0.2)),
            "--position_penalty_weight",
            str(self.cfg.get("position_penalty_weight", 0.2)),
            "--mmr_lambda",
            str(self.cfg.get("mmr_lambda", 0.7)),
            "--similarity_dedup_threshold",
            str(self.cfg.get("similarity_dedup_threshold", 0.9)),
            "--refined_quota",
            str(self.cfg.get("refined_quota", 7)),
            "--phase",
            str(self.cfg.get("phase", "gas")),
            "--reward_mode",
            reward_mode,
        ]

        if reward_mode == "chem":
            chemprop_model = self.cfg.get("chemprop_model")
            if not chemprop_model:
                raise PipelineConfigError(
                    "speccal.chemprop_model is required when reward_mode=chem"
                )
            cmd.extend(["--chemprop_model", str(self._resolve(chemprop_model))])

        if bool(self.cfg.get("use_gaussian_smoothing", False)):
            cmd.append("--use_gaussian_smoothing")

        run_command(
            cmd=cmd,
            cwd=self.project_root,
            log_path=logs_dir / "speccal_refine.log",
        )

        refined_predictions = output_dir / "refined_results.txt"
        if not refined_predictions.exists():
            raise PipelineConfigError(
                f"SpecCal output not found: {refined_predictions}"
            )

        score_cmd = [
            self.python,
            "-m",
            "src.IR2mol_wrapper.scripts.score",
            "--tgt_path",
            str(tgt_txt),
            "--inference_path",
            str(refined_predictions),
            "--initial_prediction_path",
            str(initial_predictions_file),
            "--n_beams",
            str(self.cfg.get("n_best", 10)),
        ]
        score_completed = run_command(
            cmd=score_cmd,
            cwd=self.project_root,
            log_path=logs_dir / "score.log",
        )
        score_text = (score_completed.stdout or "") + "\n" + (score_completed.stderr or "")
        metrics = parse_score_text(score_text)

        metrics_path = output_dir / "metrics.json"
        dump_json(metrics_path, metrics)

        return TestArtifacts(
            mode="speccal",
            predictions_path=refined_predictions,
            metrics_path=metrics_path,
            metrics=metrics,
            backend_output_dir=output_dir,
        )
