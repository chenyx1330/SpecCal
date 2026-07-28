from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from rdkit import Chem

from .spectra_similarity import calculate_sid_score

DEFAULT_TARGET_LEN = 1800

PHASE_TO_FEATURE = {
    "gas": [1.0, 0.0, 0.0, 0.0, 0.0],
    "liquid": [0.0, 1.0, 0.0, 0.0, 0.0],
    "kbr": [0.0, 0.0, 1.0, 0.0, 0.0],
    "nujolmull": [0.0, 0.0, 0.0, 1.0, 0.0],
    "ccl4": [0.0, 0.0, 0.0, 0.0, 1.0],
}
SUPPORTED_ELEMENTS = {"C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"}


def _import_chemprop_entrypoints() -> Tuple[Callable, Callable, Callable, Callable]:
    here = Path(__file__).resolve()

    def _push(path: Path) -> None:
        path_str = str(path)
        if path.is_dir() and path_str not in sys.path:
            sys.path.insert(0, path_str)

    repo_root = here.parents[3]
    _push(repo_root / "reward_models" / "chemprop_ir")

    try:
        from src.chemprop_wrapper.chemprop_IR.chemprop.train.predict_single import (  # type: ignore
            predict_single,
        )
        from src.chemprop_wrapper.chemprop_IR.chemprop.utils import (  # type: ignore
            load_args,
            load_checkpoint,
            load_scalers,
        )

        return predict_single, load_args, load_checkpoint, load_scalers
    except Exception:
        pass

    try:
        from chemprop.train.predict_single import predict_single  # type: ignore
        from chemprop.utils import load_args, load_checkpoint, load_scalers  # type: ignore

        return predict_single, load_args, load_checkpoint, load_scalers
    except Exception as exc:
        raise ImportError(
            "Unable to import Chemprop-IR entrypoints from reward_models/chemprop_ir."
        ) from exc


class ChemPropSIDReward:
    def __init__(
        self,
        chemprop_model_path: Optional[str] = None,
        model_path: Optional[str] = None,
        device: str = "cuda",
        phase: str = "gas",
        use_gaussian_smoothing: bool = False,
        gaussian_sigma: float = 1.0,
        target_ir_len: int = DEFAULT_TARGET_LEN,
    ):
        self.predict_single, load_args, load_checkpoint, load_scalers = _import_chemprop_entrypoints()

        resolved_model_path = chemprop_model_path if chemprop_model_path is not None else model_path
        if not resolved_model_path:
            raise ValueError("chemprop_model_path (or model_path) is required")

        self.model_path = resolved_model_path
        self.use_cuda = device == "cuda" and torch.cuda.is_available()
        self.gpu_index = 0 if self.use_cuda else None
        self.phase = phase.lower().strip()
        self.use_gaussian_smoothing = bool(use_gaussian_smoothing)
        self.gaussian_sigma = float(gaussian_sigma) if self.use_gaussian_smoothing else 0.0
        self.target_ir_len = int(target_ir_len)

        self.try_all_phase = self.phase == "all"
        if not self.try_all_phase and self.phase not in PHASE_TO_FEATURE:
            raise ValueError(f"Unsupported phase: {phase}")
        self.default_phase_feature = None if self.try_all_phase else PHASE_TO_FEATURE[self.phase]

        checkpoint_paths: List[str] = []
        checkpoint_path = Path(self.model_path)
        if checkpoint_path.is_file() and str(checkpoint_path).endswith(".pt"):
            checkpoint_paths.append(str(checkpoint_path))
        elif checkpoint_path.is_dir():
            checkpoint_paths = [str(p) for p in checkpoint_path.glob("*.pt")]

        if not checkpoint_paths:
            raise ValueError(f"No checkpoint files found in {self.model_path}")

        checkpoint_paths = sorted(checkpoint_paths)
        self.checkpoint_paths = checkpoint_paths

        self.scaler, self.features_scaler = load_scalers(checkpoint_paths[0])
        self.train_args = load_args(checkpoint_paths[0])
        self.models = [load_checkpoint(cp, cuda=self.use_cuda) for cp in checkpoint_paths]

    def calculate_reward(
        self,
        smiles: str,
        target_ir: Optional[Sequence[float]] = None,
        features: Optional[List[float]] = None,
        memory=None,
        src_mask=None,
        **kwargs,
    ) -> float:
        del memory, src_mask
        if target_ir is None:
            target_ir = kwargs.get("target_ir")
        if target_ir is None:
            raise ValueError("target_ir is required for ChemProp SID scoring")

        smiles = smiles.replace(" ", "")
        if len(target_ir) != self.target_ir_len:
            raise ValueError(f"target_ir must be {self.target_ir_len}-dimensional.")

        if not self.try_all_phase:
            eval_features = features if features is not None else self.default_phase_feature
            predicted_ir = self._predict_ir(smiles, eval_features)
            pred_trim, target_trim = self._apply_phase_mask(
                predicted_ir=predicted_ir,
                target_ir=target_ir,
                phase_feature=eval_features,
            )
            return calculate_sid_score(
                pred_trim,
                target_trim,
                gaussian_sigma=self.gaussian_sigma,
            )

        best_score = float("-inf")
        for phase_idx in range(5):
            phase_feature = [0.0] * 5
            phase_feature[phase_idx] = 1.0
            predicted_ir = self._predict_ir(smiles, phase_feature)
            pred_trim, target_trim = self._apply_phase_mask(
                predicted_ir=predicted_ir,
                target_ir=target_ir,
                phase_feature=phase_feature,
            )
            score = calculate_sid_score(
                pred_trim,
                target_trim,
                gaussian_sigma=self.gaussian_sigma,
            )
            if score > best_score:
                best_score = score

        return best_score

    def calculate_reward_nochem(self, smiles: str, formula: Optional[str] = None) -> float:
        return _formula_only_nochem_score(smiles=smiles, formula=formula)

    def _predict_ir(
        self,
        smiles: str,
        features: Optional[List[float]] = None,
    ) -> List[float]:
        prediction = self.predict_single(
            test_smiles=smiles,
            test_features=features,
            models=self.models,
            train_args=self.train_args,
            scaler=self.scaler,
            features_scaler=self.features_scaler,
            cuda=self.use_cuda,
            gpu=self.gpu_index,
        )
        if prediction is None:
            raise ValueError(f"Invalid SMILES for IR prediction: {smiles}")
        return prediction

    def _apply_phase_mask(
        self,
        predicted_ir: Sequence[float],
        target_ir: Sequence[float],
        phase_feature: Optional[Sequence[float]],
    ) -> tuple[List[float], List[float]]:
        pred_trim = np.asarray(predicted_ir[: self.target_ir_len], dtype=np.float64)
        targ_trim = np.asarray(target_ir[: self.target_ir_len], dtype=np.float64)

        spectral_mask = None
        if len(self.models) > 0 and hasattr(self.models[0], "spectral_mask"):
            spectral_mask = getattr(self.models[0], "spectral_mask")

        if spectral_mask is None or phase_feature is None:
            return pred_trim.tolist(), targ_trim.tolist()

        spectral_mask = np.asarray(spectral_mask, dtype=np.float64)
        if spectral_mask.ndim != 2:
            return pred_trim.tolist(), targ_trim.tolist()

        n_phase = spectral_mask.shape[0]
        phase_arr = np.asarray(phase_feature, dtype=np.float64)
        if phase_arr.size < n_phase:
            return pred_trim.tolist(), targ_trim.tolist()

        phase_arr = phase_arr[-n_phase:]
        point_mask = np.matmul(phase_arr, spectral_mask)
        point_mask = np.asarray(point_mask, dtype=np.float64)
        point_mask = point_mask[: self.target_ir_len] != 0

        pred_trim[~point_mask] = np.nan
        targ_trim[~point_mask] = np.nan
        return pred_trim.tolist(), targ_trim.tolist()


def _parse_formula(formula: Optional[str]) -> Optional[dict[str, int]]:
    if formula is None:
        return None
    compact = "".join(formula.split())
    if not compact:
        return None

    matches = re.findall(r"([A-Z][a-z]?)(\d*)", compact)
    if not matches:
        return None

    counts: dict[str, int] = {}
    for element, count_str in matches:
        if element not in SUPPORTED_ELEMENTS:
            return None
        counts[element] = counts.get(element, 0) + (int(count_str) if count_str else 1)
    return counts


def _formula_only_nochem_score(smiles: str, formula: Optional[str]) -> float:
    smiles = smiles.replace(" ", "")
    target_counts = _parse_formula(formula)
    if target_counts is None:
        return 0.0

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0.0

    non_h_elements = [e for e in SUPPORTED_ELEMENTS if e != "H"]
    counts = {e: 0 for e in non_h_elements}
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol not in SUPPORTED_ELEMENTS:
            return 0.0
        if symbol in counts:
            counts[symbol] += 1

    mismatch_l1 = 0
    target_total = 0
    for element in non_h_elements:
        tgt = target_counts.get(element, 0)
        target_total += tgt
        mismatch_l1 += abs(counts.get(element, 0) - tgt)

    mismatch_norm = mismatch_l1 / max(1, target_total)
    return float(max(0.0, 1.0 - mismatch_norm))


class FormulaConstraintReward:
    @staticmethod
    def calculate_reward_nochem(smiles: str, formula: Optional[str] = None) -> float:
        return _formula_only_nochem_score(smiles=smiles, formula=formula)
