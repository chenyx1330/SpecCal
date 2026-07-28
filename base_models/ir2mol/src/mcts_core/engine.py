# SpecCal IR2Mol MCTS engine.

import math
import os
import random
import re
import sys
from typing import Dict, List, Optional

from rdkit import Chem

from .node import Node
from .smiles_utils import is_valid_smiles

_SRC_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_IR2MOL_ROOT = os.path.dirname(_SRC_ROOT)
_REPO_ROOT = os.path.dirname(os.path.dirname(_IR2MOL_ROOT))
_CHEMPROP_ROOT = os.path.join(_REPO_ROOT, "reward_models", "chemprop_ir")
if _CHEMPROP_ROOT not in sys.path:
    sys.path.append(_CHEMPROP_ROOT)

from src.IR2mol_wrapper.generator_new import IR2MolGenerator
from src.chemprop_wrapper.predictor_new import IRSIDReward


INVALID_SMILES_REWARD = -0.1
SUPPORTED_ELEMENTS = {"C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"} #合法元素


class MCTSEngine:
    def __init__(
        self,
        ir_generator: IR2MolGenerator,
        ir_evaluator: IRSIDReward,
        root_node: Node,
        reward_mode: str = "chem",
        phase_feature: Optional[List[float]] = None,
        formula: str = None,
        formula_penalty_weight: float = 0.2,
        max_iterations: int = 30,
        reward_threshold: float = 0.8,
        C_param: float = 1.4,
        num_samples: int = 2,
        num_pos: int = 1,
        temperature: float = 1.0,
        position_penalty_weight: float = 0.2,
        max_sampling_attempts: int = 5,
        feature_dim: int = 5,
    ):
        self.ir_generator = ir_generator
        self.ir_evaluator = ir_evaluator
        self.root = root_node
        self.reward_mode = reward_mode.lower().strip()
        if self.reward_mode not in {"chem", "nochem"}:
            raise ValueError(f"Unsupported reward_mode: {reward_mode}")
        self.phase_feature = phase_feature
        self.formula = formula
        self.formula_penalty_weight = formula_penalty_weight
        self.max_iterations = max_iterations
        self.reward_threshold = reward_threshold
        self.C_param = C_param
        self.num_samples = num_samples
        self.num_pos = max(1, int(num_pos))
        self.temperature = temperature
        self.position_penalty_weight = position_penalty_weight
        self.max_sampling_attempts = max_sampling_attempts
        self.feature_dim = feature_dim
        self.formula_counts = self._parse_formula(formula)
        self.allowed_elements = set(SUPPORTED_ELEMENTS)

    # ============================
    # ========= Main =============
    # ============================

    def run(self, target_ir_spectrum: List[float], target_ir_spectrum_raw: List[float]) -> bool:
        """运行 MCTS。返回 True 表示因早停结束，False 表示跑满迭代。"""
        for _ in range(self.max_iterations):
            leaf = self._select(self.root)
            children = self._expand(leaf, target_ir_spectrum)
            #生成的新节点均进行back propagation，评估时使用未经处理的原始IR谱
            for child in children:
                self._evaluate(child, target_ir_spectrum_raw) #评估时使用的是未经处理的原始IR谱
                self._backpropagate(child)
                #reward足够大且满足分子式约束时提前停止搜索
                if child.reward >= self.reward_threshold and self._matches_formula(child.smiles):
                    print("Early stop: reward threshold reached and formula matched.")
                    return True

        print("MCTS run completed.")
        return False

    # ============================
    # ========= Selection ========
    # ============================

    def _select(self, node: Node) -> Node:
        while not node.is_leaf():
            node = max(node.children, key=self._uct)
        return node

    def _uct(self, node: Node) -> float:
        if node.visits == 0:
            return float("inf")
        exploit = node.value
        explore = self.C_param * math.sqrt(
            math.log(node.parent.visits + 1) / node.visits
        )
        return exploit + explore

    # ============================
    # ========= Expansion ========
    # ============================

    def _expand(self, node: Node, target_ir: List[float]) -> List[Node]:
        print(f"[EXPAND] From SMILES: {node.smiles}")

        if self.formula is not None:
            src_str = f"{self.formula} | {self._ir_to_src_string(target_ir)}"
        else:
            src_str = self._ir_to_src_string(target_ir)
        tgt_str = node.smiles_tokenized if node.smiles_tokenized else node.smiles

        children = []
        seen = {node.smiles}
        for child in node.children:
            seen.add(child.smiles)

        attempts = 0 
        target_n = self.num_samples * self.num_pos
        while len(children) < target_n and attempts < self.max_sampling_attempts:
            attempts += 1
            results = self.ir_generator.resample_and_complete1(
                src_str=src_str,
                tgt_str=tgt_str,
                num_pos=self.num_pos,
                num_sample=self.num_samples,
                temperature=self.temperature,
                position_penalty_weight=self.position_penalty_weight,
            )

            for res in results:
                smi = res["smiles"]
                print('smi before cleanup:', smi)

                # 只去除首部<s>和其后空格，末尾</s>和其前空格
                if smi.startswith("<s>"):
                    smi = smi[len("<s>"):]  # 去掉<s>
                    if smi.startswith(" "):
                        smi = smi[1:]
                if smi.endswith("</s>"):
                    smi = smi[:-len("</s>")]
                    if smi.endswith(" "):
                        smi = smi[:-1]

                print('smi', smi)

                smi_tokenized = smi
                smi_canonical = smi.replace(" ", "")

                if smi_canonical in seen:
                    continue
                mol = Chem.MolFromSmiles(smi_canonical)
                if mol is not None and self.formula_counts is not None and not self._has_only_allowed_elements(mol):
                    continue # 对合法分子仍保持元素限制

                seen.add(smi_canonical)
                child = Node(smi_canonical, parent=node, smiles_tokenized=smi_tokenized)
                child.features = self.phase_feature
                node.add_child(child)
                children.append(child)
                if len(children) >= target_n:
                    break

        print(f"[EXPAND] Created {len(children)} children (attempts={attempts}).")
        return children

    # ============================
    # ========= Evaluation =======
    # ============================

    def _evaluate(self, node: Node, target_ir: List[float]):
        if not is_valid_smiles(node.smiles):
            node.update_reward(INVALID_SMILES_REWARD)
            return
        print('node.smiles for evaluation:', node.smiles)
        try:
            if self.reward_mode == "nochem":
                reward = self.ir_evaluator.calculate_reward_nochem(
                    smiles=node.smiles,
                    formula=self.formula,
                )
            else:
                reward = self.ir_evaluator.calculate_reward(
                    smiles=node.smiles,
                    target_ir=target_ir,
                    features=node.features,
                )
            # Normalize reward type (python/numpy/torch scalar) and guard NaN/Inf.
            try:
                reward_f = float(reward)
            except Exception:
                reward_f = INVALID_SMILES_REWARD

            if (reward is None) or (not math.isfinite(reward_f)):
                reward_f = INVALID_SMILES_REWARD

            reward_with_penalty = reward_f
            if (
                self.reward_mode == "chem"
                and self.formula_counts is not None
                and self.formula_penalty_weight > 0
            ):
                mismatch_norm = self._formula_mismatch_norm(node.smiles)
                reward_with_penalty = reward_f - (self.formula_penalty_weight * mismatch_norm)
            
            print(
                f"[EVAL] SMILES: {node.smiles}, Reward: {reward_f:.4f}, "
                f"Reward(penalized): {reward_with_penalty:.4f}"
            )
            node.update_reward(reward_with_penalty)
        except Exception as e:
            print(f"[EVAL ERROR] {node.smiles}: {e}")
            node.update_reward(INVALID_SMILES_REWARD)

    # ============================
    # ===== Backpropagation ======
    # ============================

    def _backpropagate1(self, node: Node):
        current = node
        while current is not None:
            current.visits += 1
            current.value = (
                (current.value * (current.visits - 1) + current.reward)
                / current.visits
            )
            current.average_reward = current.value
            current = current.parent
            
    def _backpropagate(self, node: Node):
        rollout_reward = node.reward  # 本次评估得到的回报（或 reward_with_penalty）
        current = node
        while current is not None:
            current.visits += 1
            current.value = (current.value * (current.visits - 1) + rollout_reward) / current.visits
            current.average_reward = current.value
            current = current.parent

    # ============================
    # ========= Utils ============
    # ============================

    def _generate_random_feature(self) -> List[float]:
        vec = [0.0] * self.feature_dim
        vec[random.randrange(self.feature_dim)] = 1.0
        return vec

    def _parse_formula(self, formula: Optional[str]) -> Optional[Dict[str, int]]:
        if formula is None:
            return None
        compact = "".join(formula.split())
        if not compact:
            return None

        matches = re.findall(r"([A-Z][a-z]?)(\d*)", compact)
        if not matches:
            return None

        counts: Dict[str, int] = {}
        for element, count_str in matches:
            if element not in SUPPORTED_ELEMENTS:
                return None
            count = int(count_str) if count_str else 1
            counts[element] = counts.get(element, 0) + count
        return counts

    def _has_only_allowed_elements(self, mol: Chem.Mol) -> bool:
        for atom in mol.GetAtoms():
            if atom.GetSymbol() not in self.allowed_elements:
                return False
        return True

    def _formula_mismatch_norm_L1(self, smiles: str) -> float:
        """Return a normalized formula mismatch score in [0, +inf).

        - Uses heavy-atom counts for allowed elements (C/N/O/S/P). H is ignored
          to match the current exact-filter behavior in `_matches_formula`.
        - 0.0 means exact match (for the elements considered).
        """
        if self.formula_counts is None:
            return 0.0

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return 1.0

        # If molecule contains elements outside the target space, treat as large mismatch.
        if not self._has_only_allowed_elements(mol):
            return 1.0

        non_h_elements = [e for e in self.allowed_elements if e != "H"]
        counts = {e: 0 for e in non_h_elements}
        for atom in mol.GetAtoms():
            sym = atom.GetSymbol()
            if sym in counts:
                counts[sym] += 1

        mismatch_l1 = 0
        target_total = 0
        for e in non_h_elements:
            tgt = self.formula_counts.get(e, 0)
            target_total += tgt
            mismatch_l1 += abs(counts.get(e, 0) - tgt)

        # Normalize by target size to keep penalty scale consistent across formulas.
        denom = max(1, target_total)
        return mismatch_l1 / denom

    def _formula_mismatch_norm(self, smiles: str) -> float:
        """Return a normalized formula mismatch score (L2) in [0, +inf).

        Same behavior as `_formula_mismatch_norm` except it uses L2 norm
        (Euclidean distance) over element-count differences.

        Notes:
        - Uses heavy-atom counts for allowed elements (C/N/O/S/P). H is ignored.
        - Returns 1.0 if RDKit parsing fails or molecule contains disallowed elements.
        """
        if self.formula_counts is None:
            return 0.0

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return 1.0

        if not self._has_only_allowed_elements(mol):
            return 1.0

        non_h_elements = [e for e in self.allowed_elements if e != "H"]
        counts = {e: 0 for e in non_h_elements}
        for atom in mol.GetAtoms():
            sym = atom.GetSymbol()
            if sym in counts:
                counts[sym] += 1

        sum_sq = 0.0
        target_total = 0
        for e in non_h_elements:
            tgt = self.formula_counts.get(e, 0)
            target_total += tgt
            diff = float(counts.get(e, 0) - tgt)
            sum_sq += diff * diff

        mismatch_l2 = math.sqrt(sum_sq)
        denom = max(1, target_total)
        return mismatch_l2 / denom

    def _matches_formula(self, smiles: str) -> bool:
        if self.formula_counts is None:
            return True

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False

        counts = {element: 0 for element in self.allowed_elements}
        for atom in mol.GetAtoms():
            symbol = atom.GetSymbol()
            if symbol not in self.allowed_elements:
                return False
            counts[symbol] += 1

        for element in self.allowed_elements:
            if element == "H":
                continue
            if counts[element] != self.formula_counts.get(element, 0):
                return False
        return True

    def _ir_to_src_string(self, ir: List[float]) -> str:
        """
        Convert numeric IR spectrum into IR2Mol expected string format.
        """
        return " ".join(str(int(round(v))) for v in ir)


def _main_formula_filter_test() -> None:
    root = Node("CCC(CC)CC(C)O")
    engine = MCTSEngine(
        ir_generator=None,
        ir_evaluator=None,
        root_node=root,
        formula="O 2",
    )

    test_smiles = [
        "O=O",
        "[O][O]",
        "O",
        "OO",
        "CO",
        "N#N",
        "O=C=O",
        "[O-][O+]",
    ]

    print("Formula filter test: O2")
    for smi in test_smiles:
        ok = engine._matches_formula(smi)
        print(f"{smi}: {ok}")


if __name__ == "__main__":
    _main_formula_filter_test()
