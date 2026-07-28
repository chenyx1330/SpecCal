from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

from .errors import PipelineConfigError
from .utils.io import load_yaml

SUPPORTED_MODELS = {"ir2mol", "patchtrans"}
SUPPORTED_DATASETS = {"sim", "real"}


@dataclass
class LoadedConfig:
    path: Path
    base_dir: Path
    data: Dict[str, Any]

    @property
    def model(self) -> str:
        return str(self.data["model"]).lower().strip()

    @property
    def dataset(self) -> str:
        return str(self.data["dataset"]).lower().strip()

    @property
    def output_dir(self) -> str:
        return str(self.data["output_dir"])

    @property
    def python_executable(self) -> str:
        runtime = self.data.get("runtime", {})
        return str(runtime.get("python", sys.executable))


def _with_defaults(raw: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(raw)
    run_cfg = dict(out.get("run", {}))
    run_cfg.setdefault("train", True)
    run_cfg.setdefault("test_direct", True)
    run_cfg.setdefault("test_speccal", True)
    out["run"] = run_cfg

    out.setdefault("project_roots", {})
    out.setdefault("runtime", {})
    return out


def _validate(cfg: Dict[str, Any]) -> None:
    for required in ("model", "dataset", "output_dir"):
        if required not in cfg:
            raise PipelineConfigError(f"Missing required config key: {required}")

    model = str(cfg["model"]).lower().strip()
    if model not in SUPPORTED_MODELS:
        raise PipelineConfigError(
            f"Unsupported model '{model}'. Expected one of: {sorted(SUPPORTED_MODELS)}"
        )

    dataset = str(cfg["dataset"]).lower().strip()
    if dataset not in SUPPORTED_DATASETS:
        raise PipelineConfigError(
            f"Unsupported dataset '{dataset}'. Expected one of: {sorted(SUPPORTED_DATASETS)}"
        )

    run_cfg = cfg.get("run", {})
    if not isinstance(run_cfg, dict):
        raise PipelineConfigError("'run' must be a mapping")

    if model not in cfg:
        raise PipelineConfigError(
            f"Missing model-specific section '{model}' in config."
        )


def load_config(path: str | Path) -> LoadedConfig:
    p = Path(path).resolve()
    if not p.exists():
        raise PipelineConfigError(f"Config file not found: {p}")
    raw = load_yaml(p)
    cfg = _with_defaults(raw)
    _validate(cfg)
    return LoadedConfig(path=p, base_dir=p.parent, data=cfg)
