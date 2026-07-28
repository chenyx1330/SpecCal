import numpy as np
import torch
import re
from typing import Sequence, Optional, List
from rdkit import Chem

from .spectral_similarity import calculate_sid_score
from .chemprop_IR.chemprop.train.predict_single import predict_single

#控制ir的波数范围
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

SUPPORTED_ELEMENTS = {"C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"}

class IRSIDReward:
    """
    Black-box IR reward evaluator:
    SMILES -> predicted IR (1801) -> downsampled (400) -> SID(target)
    """

    def __init__(
        self,
        model_path: Optional[str],
        device: str = "cuda",
        phase: str = "gas",
        init_chemprop: bool = True,
        use_gaussian_smoothing: bool = False,
    ):
        
        from src.chemprop_wrapper.chemprop_IR.chemprop.utils import load_args, load_checkpoint, load_scalers
        import os
        from pathlib import Path
        self.model_path = model_path
        self.use_cuda = device == "cuda" and torch.cuda.is_available()
        self.gpu_index = 0 if self.use_cuda else None
        self.phase = phase.lower().strip()
        self.try_all_phase = self.phase == "all"
        self.init_chemprop = bool(init_chemprop)
        self.use_gaussian_smoothing = bool(use_gaussian_smoothing)
        self.gaussian_sigma = 1.0 if self.use_gaussian_smoothing else 0.0
        if not self.try_all_phase and self.phase not in PHASE_TO_FEATURE:
            raise ValueError(f"Unsupported phase: {phase}")
        self.default_phase_feature = None if self.try_all_phase else PHASE_TO_FEATURE[self.phase]

        # nochem 模式可跳过 Chemprop 模型加载。
        self.checkpoint_paths = []
        self.scaler = None
        self.features_scaler = None
        self.train_args = None
        self.models = []
        if not self.init_chemprop:
            return

        if not model_path:
            raise ValueError("model_path is required when init_chemprop=True")

        # 只加载一次模型
        checkpoint_paths = []
        checkpoint_path = Path(model_path)
        if checkpoint_path.is_file() and str(checkpoint_path).endswith('.pt'):
            checkpoint_paths.append(str(checkpoint_path))
        elif checkpoint_path.is_dir():
            checkpoint_paths = [str(p) for p in checkpoint_path.glob('*.pt')]
        if not checkpoint_paths:
            raise ValueError(f"No checkpoint files found in {model_path}")
        checkpoint_paths = sorted(checkpoint_paths)
        self.checkpoint_paths = checkpoint_paths
        # 加载scaler和args
        self.scaler, self.features_scaler = load_scalers(checkpoint_paths[0])
        self.train_args = load_args(checkpoint_paths[0])
        # 加载模型实例
        self.models = [load_checkpoint(cp, cuda=self.use_cuda) for cp in checkpoint_paths]

    # ============================
    # ====== Public API ==========
    # ============================

    def calculate_reward(
        self,
        smiles: str,
        target_ir: Sequence[float],
        features: Optional[List[float]] = None,
    ) -> float:
        """
        Only exposed interface.
        """
        smiles = smiles.replace(" ","")

        print('[EVAL] Calculating reward for SMILES:', smiles)
        if not self.models:
            raise RuntimeError("Chemprop model is not initialized. Use reward_mode='nochem' or set init_chemprop=True.")
        if len(target_ir) != DEFAULT_TARGET_LEN:
            raise ValueError(f"target_ir must be {DEFAULT_TARGET_LEN}-dimensional.") 

        use_try_all = self.try_all_phase or TRY_ALL_PHASE

        if not use_try_all:
            eval_features = features if features is not None else self.default_phase_feature
            predicted_ir = self._predict_ir(smiles, eval_features)
            print('[EVAL] predicted_ir length:', len(predicted_ir))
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
        best_feature = None
        for phase_idx in range(5):
            phase_feature = [0.0] * 5
            phase_feature[phase_idx] = 1.0

            predicted_ir = self._predict_ir(smiles, phase_feature)
            print('[EVAL] predicted_ir length:', len(predicted_ir), 'phase_feature:', phase_feature)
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
                best_feature = phase_feature

        print('[EVAL] best phase_feature:', best_feature, 'best score:', best_score)
        return best_score

    def calculate_reward_nochem(
        self,
        smiles: str,
        formula: Optional[str],
    ) -> float:
        """Formula-only reward without calling Chemprop IR model.

        Score is in [0, 1]: 1 means exact heavy-atom formula match (H ignored),
        0 means large mismatch/invalid input.
        """
        smiles = smiles.replace(" ", "")
        formula_counts = self._parse_formula_counts(formula)
        if formula_counts is None:
            return 0.0

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return 0.0
        if not self._has_only_allowed_elements(mol):
            return 0.0

        non_h_elements = [e for e in SUPPORTED_ELEMENTS if e != "H"]
        counts = {e: 0 for e in non_h_elements}
        for atom in mol.GetAtoms():
            sym = atom.GetSymbol()
            if sym in counts:
                counts[sym] += 1

        mismatch_l1 = 0
        target_total = 0
        for e in non_h_elements:
            tgt = formula_counts.get(e, 0)
            target_total += tgt
            mismatch_l1 += abs(counts.get(e, 0) - tgt)

        mismatch_norm = mismatch_l1 / max(1, target_total)
        score = max(0.0, 1.0 - mismatch_norm)
        print('[EVAL-NOCHEM] smiles:', smiles, 'formula:', formula, 'score:', score)
        return float(score)

    # ============================
    # ===== Internal logic =======
    # ============================

    @staticmethod
    def _parse_formula_counts(formula: Optional[str]) -> Optional[dict]:
        if formula is None:
            return None
        compact = "".join(formula.split())
        if not compact:
            return None

        matches = re.findall(r"([A-Z][a-z]?)(\d*)", compact)
        if not matches:
            return None

        counts = {}
        for element, count_str in matches:
            if element not in SUPPORTED_ELEMENTS:
                return None
            count = int(count_str) if count_str else 1
            counts[element] = counts.get(element, 0) + count
        return counts

    @staticmethod
    def _has_only_allowed_elements(mol: Chem.Mol) -> bool:
        for atom in mol.GetAtoms():
            if atom.GetSymbol() not in SUPPORTED_ELEMENTS:
                return False
        return True

    def _predict_ir(
        self,
        smiles: str,
        features: Optional[List[float]] = None,
    ) -> List[float]:
        # 只用已加载的模型进行预测
        
        print("features_only:", self.train_args.features_only)
        print("use_input_features:", self.train_args.use_input_features)
        print("features_size:", self.train_args.features_size)
        
        
        prediction = predict_single(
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
        return prediction  # 1801 dims, 400–4000, step=2

    def _apply_phase_mask(
        self,
        predicted_ir: Sequence[float],
        target_ir: Sequence[float],
        phase_feature: Optional[Sequence[float]],
    ) -> tuple[List[float], List[float]]:
        """
        先截断到前 1800 点，再根据 phase feature + spectral_mask 置 NaN。
        """
        pred_trim = np.asarray(predicted_ir[:DEFAULT_TARGET_LEN], dtype=np.float64)
        targ_trim = np.asarray(target_ir[:DEFAULT_TARGET_LEN], dtype=np.float64)

        spectral_mask = None
        if len(self.models) > 0 and hasattr(self.models[0], 'spectral_mask'):
            spectral_mask = getattr(self.models[0], 'spectral_mask')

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

    #对chemprop IR预测得到的结果进行降采样（备用）
    def _resample_predict_ir(self, values: Sequence[float]) -> List[float]:
        """
        Resample predicted IR (400–4000, step=2) to 400 points
        using the same linear scheme as data_process.py.
        """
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

if __name__ == "__main__":
    # Simple test harness: read one src.txt entry and compute SID for a given SMILES.
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Compute SID score for a single SMILES and a src.txt IR entry")
    parser.add_argument(
        "--src",
        default="data/my_fine_tune_data/new_data/gas/src-test_raw.txt",
        help="Source file: '{formula} | {1800 ir values}'",
    )
    parser.add_argument("--index", type=int, default=2, help="1-based line index in src.txt (default: 2)")
    parser.add_argument("--smiles", default='CC#CCO' , help="Input SMILES for prediction")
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

    reward_calculator = IRSIDReward(model_path=args.model_path, device=args.device)
    features = [1.0, 0.0, 0.0, 0.0, 0.0]
    smiles = args.smiles.strip().replace(" ", "")

    predicted_ir = reward_calculator._predict_ir(smiles, features)
    pred_trim = predicted_ir[:DEFAULT_TARGET_LEN]
    reward = calculate_sid_score(pred_trim, target_ir)

    print(f"Formula: {formula}")
    print(f"Target IR length: {len(target_ir)}")
    print(f"SMILES: {smiles}")
    print(f"SID score: {reward:.6f}")
