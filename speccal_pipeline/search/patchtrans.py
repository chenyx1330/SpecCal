from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from ..errors import PipelineConfigError
from ..types import TestArtifacts
from ..utils.io import copy_artifact, dump_json, dump_yaml, ensure_dir, load_yaml, resolve_path
from ..utils.metrics import parse_score_file
from ..utils.process import run_command
from .base import SpecCalRefiner


class PatchTransSpecCalRefiner(SpecCalRefiner):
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

    def _resolve_if_present(self, payload: Dict[str, Any], key: str) -> None:
        if key in payload and payload[key] is not None:
            payload[key] = str(self._resolve(payload[key]))

    def run(
        self,
        model_ckpt: Path,
        output_dir: Path,
        initial_predictions: Optional[Path],
    ) -> TestArtifacts:
        ensure_dir(output_dir)
        logs_dir = ensure_dir(output_dir / "logs")
        backend_dir = ensure_dir(output_dir / "backend_output")

        template = self.cfg.get("template")
        if not template:
            raise PipelineConfigError("patchtrans.speccal.template is required")

        runtime_cfg = load_yaml(self._resolve(template))
        runtime_cfg["model"] = str(model_ckpt)
        runtime_cfg["save_path"] = str(backend_dir)

        if "test_set_pt" in self.cfg:
            runtime_cfg["test_set_pt"] = str(self._resolve(self.cfg["test_set_pt"]))
        if "raw_ir_txt" in self.cfg:
            runtime_cfg["raw_ir_txt"] = str(self._resolve(self.cfg["raw_ir_txt"]))
        if "chemprop_model" in self.cfg:
            runtime_cfg["chemprop_model"] = str(self._resolve(self.cfg["chemprop_model"]))

        for key in ("vocab_smiles", "vocab_formula"):
            if key in self.cfg:
                runtime_cfg[key] = str(self._resolve(self.cfg[key]))

        initial_txt = self.cfg.get("initial_smiles_txt")
        if initial_predictions is not None:
            runtime_cfg["initial_smiles_txt"] = str(initial_predictions)
        elif initial_txt is not None:
            runtime_cfg["initial_smiles_txt"] = str(self._resolve(initial_txt))

        for key in (
            "initial_group_size",
            "max_iterations",
            "reward_threshold",
            "C_param",
            "num_samples",
            "num_pos",
            "temperature",
            "position_penalty_weight",
            "max_sampling_attempts",
            "decode_max_len",
            "decode_max_extra_tokens",
            "top_n",
            "fixed_quota_mix_result",
            "refined_quota",
            "mmr_lambda",
            "sim_dedup_thr",
            "formula_penalty_weight",
            "use_gaussian_smoothing",
            "gaussian_sigma",
            "phase",
            "seed",
        ):
            if key in self.cfg:
                runtime_cfg[key] = self.cfg[key]

        runtime_yaml = output_dir / "runtime_mcts.yaml"
        dump_yaml(runtime_yaml, runtime_cfg)

        run_command(
            cmd=[self.python, "code/mcts_main.py", "--para", str(runtime_yaml)],
            cwd=self.project_root,
            log_path=logs_dir / "mcts.log",
        )

        pred_backend = backend_dir / "mcts_results.txt"
        if not pred_backend.exists():
            raise PipelineConfigError(f"Patch Transformer SpecCal output not found: {pred_backend}")

        pred_final = copy_artifact(pred_backend, output_dir / "predictions.txt")
        metrics = parse_score_file(backend_dir / "score_result.txt")
        metrics_path = output_dir / "metrics.json"
        dump_json(metrics_path, metrics)

        return TestArtifacts(
            mode="speccal",
            predictions_path=pred_final,
            metrics_path=metrics_path,
            metrics=metrics,
            backend_output_dir=backend_dir,
        )
