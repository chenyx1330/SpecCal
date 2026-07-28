from __future__ import annotations

import math
import re
from typing import Dict, List, Optional

from rdkit import Chem, DataStructs
from rdkit import RDLogger
from rdkit.Chem import AllChem

from .node import Node

INVALID_REWARD = -0.05
SUPPORTED_ELEMENTS = {"C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"}

RDLogger.DisableLog("rdApp.error")


def _is_valid_smiles(smiles: str) -> bool:
    return Chem.MolFromSmiles(smiles) is not None


def _normalize_smiles_text(smiles: str) -> str:
    return "".join(str(smiles).split())


class BaseModelMCTSEngine:
    def __init__(
        self,
        generator,
        evaluator,
        root_node: Node,
        memory,
        src_mask,
        formula: Optional[str] = None,
        formula_penalty_weight: float = 0.2,
        max_iterations: int = 30,
        reward_threshold: float = 0.85,
        C_param: float = 1.5,
        num_samples: int = 2,
        num_pos: int = 1,
        temperature: float = 1.0,
        position_penalty_weight: float = 0.4,
        max_sampling_attempts: int = 3,
        decode_max_len: int = 23,
        decode_max_extra_tokens: int = 24,
    ):
        self.generator = generator
        self.evaluator = evaluator
        self.root = root_node
        self.memory = memory
        self.src_mask = src_mask
        self.formula = formula
        self.formula_penalty_weight = formula_penalty_weight
        self.max_iterations = max_iterations
        self.reward_threshold = reward_threshold
        self.C_param = C_param
        self.num_samples = num_samples
        self.num_pos = max(1, int(num_pos))
        self.temperature = temperature
        self.position_penalty_weight = float(position_penalty_weight)
        self.max_sampling_attempts = max_sampling_attempts
        self.decode_max_len = max(4, int(decode_max_len))
        self.decode_max_extra_tokens = max(1, int(decode_max_extra_tokens))
        self.formula_counts = self._parse_formula(formula)
        self._reward_cache: Dict[str, float] = {}

    def run(self) -> bool:
        for _ in range(self.max_iterations):
            leaf = self._select(self.root)
            children = self._expand(leaf)
            for child in children:
                self._evaluate(child)
                self._backpropagate(child)
                if child.reward >= self.reward_threshold and self._matches_formula(child.smiles):
                    return True
        return False

    def _select(self, node: Node) -> Node:
        while not node.is_leaf():
            node = max(node.children, key=self._uct)
        return node

    def _uct(self, node: Node) -> float:
        if node.visits == 0:
            return float("inf")
        exploit = node.value
        explore = self.C_param * math.sqrt(math.log(node.parent.visits + 1) / node.visits)
        return exploit + explore

    def _expand(self, node: Node) -> List[Node]:
        seen = {_normalize_smiles_text(node.smiles)}
        for child in node.children:
            seen.add(_normalize_smiles_text(child.smiles))

        children: List[Node] = []
        target_n = self.num_samples * self.num_pos
        attempts = 0

        while len(children) < target_n and attempts < self.max_sampling_attempts:
            attempts += 1
            proposals = self.generator.resample_and_complete(
                memory=self.memory,
                src_mask=self.src_mask,
                parent_smiles=node.smiles,
                formula_str=self.formula,
                num_pos=self.num_pos,
                num_sample=self.num_samples,
                temperature=self.temperature,
                max_len=self.decode_max_len,
                max_extra_tokens=self.decode_max_extra_tokens,
                position_penalty_weight=self.position_penalty_weight,
            )

            for prop in proposals:
                smi_tokenized = prop.get("smiles_tokenized", prop["smiles"]) if isinstance(prop, dict) else ""
                if not smi_tokenized:
                    continue

                smi_tokenized = self._cleanup_special_tokens(smi_tokenized)
                smi_canon = _normalize_smiles_text(smi_tokenized)
                if smi_canon in seen:
                    continue

                mol = Chem.MolFromSmiles(smi_canon)
                if mol is not None and self.formula_counts is not None and not self._has_valid_elements(mol):
                    continue

                seen.add(smi_canon)
                child = Node(smi_canon, parent=node, smiles_tokenized=smi_tokenized)
                child.features = getattr(node, "features", None)
                node.add_child(child)
                children.append(child)
                if len(children) >= target_n:
                    break

        return children

    def _evaluate(self, node: Node) -> None:
        if not _is_valid_smiles(node.smiles):
            node.update_reward(INVALID_REWARD)
            return

        if node.smiles in self._reward_cache:
            node.update_reward(float(self._reward_cache[node.smiles]))
            return

        try:
            reward = self.evaluator.calculate_reward(
                smiles=node.smiles,
                memory=self.memory,
                src_mask=self.src_mask,
                features=getattr(node, "features", None),
            )
            try:
                reward_f = float(reward)
            except Exception:
                reward_f = INVALID_REWARD

            if reward is None or (not math.isfinite(reward_f)):
                reward_f = INVALID_REWARD

            reward_with_penalty = reward_f
            if self.formula_counts is not None and self.formula_penalty_weight > 0:
                mismatch_norm = self._formula_mismatch_norm(node.smiles)
                reward_with_penalty = reward_f - (self.formula_penalty_weight * mismatch_norm)

            node.update_reward(float(reward_with_penalty))
            self._reward_cache[node.smiles] = float(reward_with_penalty)
        except Exception:
            node.update_reward(INVALID_REWARD)

    def _backpropagate(self, node: Node) -> None:
        rollout = node.reward
        cur = node
        while cur is not None:
            cur.visits += 1
            cur.value = (cur.value * (cur.visits - 1) + rollout) / cur.visits
            cur.average_reward = cur.value
            cur = cur.parent

    def _parse_formula(self, formula: Optional[str]) -> Optional[Dict[str, int]]:
        if formula is None:
            return None
        compact = "".join(formula.split())
        matches = re.findall(r"([A-Z][a-z]?)(\d*)", compact)
        if not matches:
            return None
        counts: Dict[str, int] = {}
        for elem, cnt in matches:
            if elem not in SUPPORTED_ELEMENTS:
                return None
            counts[elem] = counts.get(elem, 0) + (int(cnt) if cnt else 1)
        return counts

    def _has_valid_elements(self, mol: Chem.Mol) -> bool:
        for atom in mol.GetAtoms():
            if atom.GetSymbol() not in SUPPORTED_ELEMENTS:
                return False
        return True

    def _formula_mismatch_norm(self, smiles: str) -> float:
        if self.formula_counts is None:
            return 0.0

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return 1.0

        if not self._has_valid_elements(mol):
            return 1.0

        non_h = [e for e in SUPPORTED_ELEMENTS if e != "H"]
        counts = {e: 0 for e in non_h}
        for atom in mol.GetAtoms():
            sym = atom.GetSymbol()
            if sym in counts:
                counts[sym] += 1

        sum_sq = 0.0
        target_total = 0
        for elem in non_h:
            tgt = self.formula_counts.get(elem, 0)
            target_total += tgt
            diff = float(counts.get(elem, 0) - tgt)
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
        non_h = [e for e in SUPPORTED_ELEMENTS if e != "H"]
        counts = {e: 0 for e in non_h}
        for atom in mol.GetAtoms():
            s = atom.GetSymbol()
            if s in counts:
                counts[s] += 1
        return all(counts[e] == self.formula_counts.get(e, 0) for e in non_h)

    @staticmethod
    def _cleanup_special_tokens(tokenized: str) -> str:
        smi = tokenized.strip()
        for bos in ("<s>", "<bos>"):
            if smi.startswith(bos):
                smi = smi[len(bos) :]
                smi = smi.lstrip()
        for eos in ("</s>", "<eos>"):
            if smi.endswith(eos):
                smi = smi[: -len(eos)]
                smi = smi.rstrip()
        return smi


def get_top_nodes(
    root: Node,
    n: int,
    mmr_lambda: float = 0.7,
    similarity_dedup_threshold: float = 0.9,
    formula: Optional[str] = None,
) -> List[Node]:
    all_nodes: List[Node] = []

    def traverse(node: Node) -> None:
        for child in node.children:
            all_nodes.append(child)
            traverse(child)

    traverse(root)
    if not all_nodes or n <= 0:
        return []

    best_by_canonical: Dict[str, Node] = {}
    for node in all_nodes:
        canonical = _normalize_smiles_text(node.smiles)
        prev = best_by_canonical.get(canonical)
        if prev is None or node.reward > prev.reward:
            best_by_canonical[canonical] = node

    formula_counts = _parse_formula_counts(formula)
    candidates = []
    for node in best_by_canonical.values():
        mol = Chem.MolFromSmiles(node.smiles)
        is_valid = mol is not None
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048) if is_valid else None
        candidates.append(
            {
                "node": node,
                "fp": fp,
                "is_valid": is_valid,
                "formula_match": is_valid and _matches_formula_like_engine(node.smiles, formula_counts),
            }
        )

    if not candidates:
        return []

    rewards = [float(c["node"].reward) for c in candidates]
    r_min, r_max = min(rewards), max(rewards)
    if r_max > r_min:
        for cand in candidates:
            cand["reward_norm"] = (float(cand["node"].reward) - r_min) / (r_max - r_min)
    else:
        for cand in candidates:
            cand["reward_norm"] = 0.5

    selected: List[dict] = []
    matched_pool = [c for c in candidates if c["is_valid"] and c["formula_match"]]
    unmatched_valid_pool = [c for c in candidates if c["is_valid"] and not c["formula_match"]]
    invalid_pool = [c for c in candidates if not c["is_valid"]]

    _mmr_select_from_pool(
        pool=matched_pool,
        selected=selected,
        max_add=n,
        mmr_lambda=mmr_lambda,
        similarity_dedup_threshold=similarity_dedup_threshold,
    )

    if len(selected) < n:
        _mmr_select_from_pool(
            pool=unmatched_valid_pool,
            selected=selected,
            max_add=n - len(selected),
            mmr_lambda=mmr_lambda,
            similarity_dedup_threshold=similarity_dedup_threshold,
        )

    if len(selected) < n and invalid_pool:
        invalid_pool.sort(key=lambda c: c["reward_norm"], reverse=True)
        selected.extend(invalid_pool[: n - len(selected)])

    return [s["node"] for s in selected]


def fixed_quota_mix_results(
    refined_nodes: List[Node],
    initial_smiles: List[str],
    n_best: int,
    refined_quota: int,
) -> List[str]:
    quota = max(0, min(int(refined_quota), int(n_best)))

    results: List[str] = []
    seen = set()

    for node in refined_nodes[:quota]:
        smi = node.smiles_tokenized if node.smiles_tokenized else node.smiles
        canonical = _normalize_smiles_text(node.smiles)
        if canonical in seen:
            continue
        seen.add(canonical)
        results.append(smi)

    for smi in initial_smiles:
        if len(results) >= n_best:
            break
        canonical = _normalize_smiles_text(smi)
        if canonical in seen:
            continue
        seen.add(canonical)
        results.append(smi)

    if len(results) < n_best:
        for node in refined_nodes[quota:]:
            if len(results) >= n_best:
                break
            smi = node.smiles_tokenized if node.smiles_tokenized else node.smiles
            canonical = _normalize_smiles_text(node.smiles)
            if canonical in seen:
                continue
            seen.add(canonical)
            results.append(smi)

    return results[:n_best]


def save_tree_info(root: Node, output_path: str) -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("depth\tsmiles\tvisits\tvalue\treward\tavg_reward\tparent\n")
        stack = [(root, 0)]
        while stack:
            node, depth = stack.pop()
            parent_smiles = node.parent.smiles if node.parent else ""
            f.write(
                f"{depth}\t{node.smiles}\t{node.visits}\t"
                f"{node.value:.6f}\t{node.reward:.6f}\t"
                f"{node.average_reward:.6f}\t{parent_smiles}\n"
            )
            for child in reversed(node.children):
                stack.append((child, depth + 1))


def _parse_formula_counts(formula: Optional[str]) -> Optional[Dict[str, int]]:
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


def _matches_formula_like_engine(smiles: str, formula_counts: Optional[Dict[str, int]]) -> bool:
    if formula_counts is None:
        return True

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False

    counts = {element: 0 for element in SUPPORTED_ELEMENTS}
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol not in SUPPORTED_ELEMENTS:
            return False
        counts[symbol] += 1

    for element in SUPPORTED_ELEMENTS:
        if element == "H":
            continue
        if counts[element] != formula_counts.get(element, 0):
            return False
    return True


def _mmr_select_from_pool(
    pool: List[dict],
    selected: List[dict],
    max_add: int,
    mmr_lambda: float,
    similarity_dedup_threshold: float,
) -> None:
    lam = max(0.0, min(1.0, float(mmr_lambda)))
    sim_thr = max(0.0, min(1.0, float(similarity_dedup_threshold)))

    added = 0
    while pool and added < max_add:
        best_idx = None
        best_score = -1e18

        for idx, cand in enumerate(pool):
            if not selected:
                novelty = 1.0
            else:
                max_sim = max(DataStructs.TanimotoSimilarity(cand["fp"], s["fp"]) for s in selected)
                novelty = 1.0 - max_sim

            mmr_score = lam * cand["reward_norm"] + (1.0 - lam) * novelty
            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx

        if best_idx is None:
            break

        picked = pool.pop(best_idx)
        selected.append(picked)
        added += 1

        remained = []
        for cand in pool:
            sim = DataStructs.TanimotoSimilarity(cand["fp"], picked["fp"])
            if sim < sim_thr:
                remained.append(cand)
        pool[:] = remained
