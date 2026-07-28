import os
import sys
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .spectra_similarity import calculate_sid_score

DEFAULT_TARGET_LEN = 1800
DEFAULT_PREDICTED_START = 400.0
DEFAULT_PREDICTED_STEP = 2.0
DEFAULT_PREDICTED_LEN = 1801
DEFAULT_TARGET_START = 400.0
DEFAULT_TARGET_STEP = 2.0

TRY_ALL_PHASE = False

PHASE_TO_FEATURE = {
    "gas": [1.0, 0.0, 0.0, 0.0, 0.0],
    "liquid": [0.0, 1.0, 0.0, 0.0, 0.0],
    "kbr": [0.0, 0.0, 1.0, 0.0, 0.0],
    "nujolmull": [0.0, 0.0, 0.0, 1.0, 0.0],
    "ccl4": [0.0, 0.0, 0.0, 0.0, 1.0],
}


def _import_chemprop_entrypoints() -> Tuple[Callable, Callable, Callable, Callable]:
    """Import ChemProp helpers with robust fallbacks across workspace layouts."""
    here = os.path.dirname(os.path.abspath(__file__))
    code_root = os.path.dirname(here)
    project_root = os.path.dirname(code_root)

    def _push(path: str) -> None:
        if os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)

    repo_root = os.path.dirname(os.path.dirname(project_root))
    _push(os.path.join(repo_root, "reward_models", "chemprop_ir"))

    # Preferred: same import style used in IR2Mol.
    try:
        from src.chemprop_wrapper.chemprop_IR.chemprop.train.predict_single import predict_single  # type: ignore
        from src.chemprop_wrapper.chemprop_IR.chemprop.utils import load_args, load_checkpoint, load_scalers  # type: ignore

        return predict_single, load_args, load_checkpoint, load_scalers
    except Exception:
        pass

    # Fallback: direct chemprop package import.
    try:
        from chemprop.train.predict_single import predict_single  # type: ignore
        from chemprop.utils import load_args, load_checkpoint, load_scalers  # type: ignore

        return predict_single, load_args, load_checkpoint, load_scalers
    except Exception as exc:
        raise ImportError(
            "Unable to import ChemProp entrypoints. Ensure Chemprop-IR or chemprop package is importable."
        ) from exc


class ChemPropSIDReward:
    """
    Black-box IR reward evaluator:
    SMILES -> predicted IR (1801) -> trim/mask -> SID(target)
    """

    def __init__(
        self,
        chemprop_model_path: Optional[str] = None,
        model_path: Optional[str] = None,
        device: str = "cuda",
        phase: str = "gas",
        formula_penalty_weight: float = 0.0,
        use_gaussian_smoothing: bool = False,
        gaussian_sigma: float = 1.0,
    ):
        from pathlib import Path

        self.predict_single, load_args, load_checkpoint, load_scalers = _import_chemprop_entrypoints()

        resolved_model_path = chemprop_model_path if chemprop_model_path is not None else model_path
        if not resolved_model_path:
            raise ValueError("chemprop_model_path (or model_path) is required")

        self.model_path = resolved_model_path
        self.use_cuda = device == "cuda" and torch.cuda.is_available()
        self.gpu_index = 0 if self.use_cuda else None
        self.phase = phase.lower().strip()
        self.formula_penalty_weight = float(formula_penalty_weight)
        self.use_gaussian_smoothing = bool(use_gaussian_smoothing)
        self.gaussian_sigma = float(gaussian_sigma) if self.use_gaussian_smoothing else 0.0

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
        """Primary reward API compatible with MCTS evaluator calls."""
        if target_ir is None:
            target_ir = kwargs.get("target_ir")
        if target_ir is None:
            raise ValueError("target_ir is required for ChemProp SID scoring")

        smiles = smiles.replace(" ", "")

        if len(target_ir) != DEFAULT_TARGET_LEN:
            raise ValueError(f"target_ir must be {DEFAULT_TARGET_LEN}-dimensional.")

        use_try_all = self.try_all_phase or TRY_ALL_PHASE

        if not use_try_all:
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
        pred_trim = np.asarray(predicted_ir[:DEFAULT_TARGET_LEN], dtype=np.float64)
        targ_trim = np.asarray(target_ir[:DEFAULT_TARGET_LEN], dtype=np.float64)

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
        point_mask = point_mask[:DEFAULT_TARGET_LEN] != 0

        pred_trim[~point_mask] = np.nan
        targ_trim[~point_mask] = np.nan
        return pred_trim.tolist(), targ_trim.tolist()

    def _resample_predict_ir(self, values: Sequence[float]) -> List[float]:
        """Resample predicted IR (400-4000, step=2) to target length (备用)."""
        pred = np.asarray(values, dtype=np.float64)
        if pred.size == 0:
            raise ValueError("Predicted IR is empty.")
        if pred.size != DEFAULT_PREDICTED_LEN:
            raise ValueError(
                f"Predicted IR must be {DEFAULT_PREDICTED_LEN} points, got {pred.size}."
            )

        return self._resample_ir(
            pred,
            orig_start=DEFAULT_PREDICTED_START,
            orig_step=DEFAULT_PREDICTED_STEP,
            target_start=DEFAULT_TARGET_START,
            target_step=DEFAULT_TARGET_STEP,
            target_len=DEFAULT_TARGET_LEN,
        )

    @staticmethod
    def _resample_ir(
        spec: Sequence[float],
        orig_start: float = 400.0,
        orig_step: float = 2.0,
        target_start: float = 400.0,
        target_step: float = 9.0,
        target_len: int = 400,
    ) -> List[float]:
        """Linearly resample IR spectrum to target grid."""
        if len(spec) == 0:
            return [0.0] * target_len

        n = len(spec)
        max_index = n - 1
        result: List[float] = []

        for i in range(target_len):
            x = target_start + target_step * i
            idx = (x - orig_start) / orig_step
            if idx <= 0:
                result.append(float(spec[0]))
                continue
            if idx >= max_index:
                result.append(float(spec[max_index]))
                continue
            lo = int(idx)
            hi = lo + 1
            t = idx - lo
            v = (1.0 - t) * spec[lo] + t * spec[hi]
            result.append(float(v))

        return result


# Backward-compatible alias for older references.
class IRSIDReward(ChemPropSIDReward):
    pass


# Backward-compatible alias expected by legacy mcts.__init__ imports.
PatchModelReward = ChemPropSIDReward


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Compute SID score for a single SMILES and a src.txt IR entry")
    parser.add_argument(
        "--src",
        default="data/my_fine_tune_data/new_data/gas/src-test_raw.txt",
        help="Source file: '{formula} | {1800 ir values}'",
    )
    parser.add_argument("--index", type=int, default=2, help="1-based line index in src.txt (default: 2)")
    parser.add_argument("--smiles", default="CC#CCO", help="Input SMILES for prediction")
    parser.add_argument("--model_path", default="data/trained_chem_model/experiment_model/model_files1")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()

    def parse_src_line(line: str) -> tuple[str, List[float]]:
        if "|" not in line:
            raise ValueError("src line missing '|' separator")
        formula, ir_part = line.split("|", 1)
        ir_tokens = ir_part.strip().split()
        if len(ir_tokens) != DEFAULT_TARGET_LEN:
            raise ValueError(f"IR length must be {DEFAULT_TARGET_LEN}, got {len(ir_tokens)}")
        return formula.strip(), [float(x) for x in ir_tokens]

    src_path = Path(args.src)
    if not src_path.exists():
        raise FileNotFoundError(f"Missing src file: {src_path}")

    src_lines = src_path.read_text().strip().splitlines()
    if not src_lines:
        raise ValueError("No data found in src file")

    line_index = args.index - 1
    if line_index < 0 or line_index >= len(src_lines):
        raise IndexError(f"index {args.index} out of range (1..{len(src_lines)})")

    formula, target_ir = parse_src_line(src_lines[line_index])

    reward_calculator = ChemPropSIDReward(model_path=args.model_path, device=args.device)
    features = [1.0, 0.0, 0.0, 0.0, 0.0]
    smiles = args.smiles.strip().replace(" ", "")

    predicted_ir = reward_calculator._predict_ir(smiles, features)
    pred_trim = predicted_ir[:DEFAULT_TARGET_LEN]
    reward = calculate_sid_score(
        pred_trim,
        target_ir,
        gaussian_sigma=reward_calculator.gaussian_sigma,
    )

    print(f"Formula: {formula}")
    print(f"Target IR length: {len(target_ir)}")
    print(f"SMILES: {smiles}")
    print(f"SID score: {reward:.6f}")
