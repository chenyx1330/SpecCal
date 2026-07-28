"""
PatchMCTSEngine
===============
Monte-Carlo Tree Search engine for refining Patch Transformer outputs.

Algorithm
---------
1. Selection  — traverse the tree using UCT until a leaf is reached.
2. Expansion  — call the generator to produce *num_samples × num_pos* new SMILES
                by trimming *num_pos* tail tokens from the leaf SMILES and
                sampling completions with temperature.
3. Evaluation — score each new node with the reward function.
4. Backprop   — propagate the reward up to the root.

Early stop when a node with reward ≥ reward_threshold AND matching formula is
found, or when max_iterations is exhausted.
"""

import math
import re
import time
from typing import Dict, List, Optional

from rdkit import Chem, DataStructs
from rdkit import RDLogger
from rdkit.Chem import AllChem

from .node import Node
from .smiles_utils import canonicalize, is_valid_smiles

INVALID_REWARD = -0.05
SUPPORTED_ELEMENTS = {"C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"}

# Keep custom process logs but suppress noisy RDKit parser spam.
RDLogger.DisableLog("rdApp.error")


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class PatchMCTSEngine:
    """MCTS engine for Patch Transformer.

    Parameters
    ----------
    generator : PatchBasedGenerator
        Handles encoding and SMILES sampling.
    evaluator : PatchModelReward | ChemPropSIDReward
        Callable via ``evaluator.calculate_reward(smiles, memory, src_mask, ...)``.
    root_node : Node
        The initial SMILES node (typically the top beam-search result).
    memory, src_mask : Tensor
        Pre-computed encoder output for the current molecule.
    formula : str or None
        Molecular formula constraint (e.g. ``"C8H10N4O2"``).
    formula_penalty_weight : float
        Weight of the formula mismatch in reward post-processing.
    max_iterations : int
        Maximum MCTS iterations (select→expand→evaluate→backprop).
    reward_threshold : float
        Early-stop if a node reaches this reward AND matches the formula.
    C_param : float
        Exploration constant in UCT.
    num_samples : int
        Number of temperature samples per expansion call.
    num_pos : int
        Number of tail tokens to remove during expansion (refinement depth).
    temperature : float
        Sampling temperature (>1 = more random, <1 = more greedy).
    max_sampling_attempts : int
        Max attempts to generate *num_samples × num_pos* unique children.
    """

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
        reward_threshold: float = 0.95,
        C_param: float = 1.4,
        num_samples: int = 2,
        num_pos: int = 1,
        temperature: float = 1.2,
        position_penalty_weight: float = 0.2,
        max_sampling_attempts: int = 5,
        decode_max_len: int = 60,
        decode_max_extra_tokens: int = 20,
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

    # -----------------------------------------------------------------------
    # Public: run
    # -----------------------------------------------------------------------

    def run(self) -> bool:
        """Execute MCTS.  Returns True if early-stopped, False if exhausted."""
        for iteration in range(self.max_iterations):
            leaf = self._select(self.root)
            children = self._expand(leaf)
            for child in children:
                self._evaluate(child)
                self._backpropagate(child)
                if (
                    child.reward >= self.reward_threshold
                    and self._matches_formula(child.smiles)
                ):
                    print(
                        f"[MCTS] Early stop at iteration {iteration}: "
                        f"reward={child.reward:.4f}, smiles={child.smiles}"
                    )
                    return True
        return False

    # -----------------------------------------------------------------------
    # Selection — UCT
    # -----------------------------------------------------------------------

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

    # -----------------------------------------------------------------------
    # Expansion — resample-and-complete
    # -----------------------------------------------------------------------

    def _expand(self, node: Node) -> List[Node]:
        print(f"[EXPAND] From: {node.smiles}")

        seen = {node.smiles}
        for child in node.children:
            seen.add(child.smiles)

        children: List[Node] = []
        target_n = self.num_samples * self.num_pos
        attempts = 0

        while len(children) < target_n and attempts < self.max_sampling_attempts:
            attempts += 1
            t_attempt = time.time()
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
            print(
                f"[EXPAND] attempt={attempts}/{self.max_sampling_attempts} "
                f"proposals={len(proposals)} elapsed={time.time() - t_attempt:.2f}s"
            )
            for prop in proposals:
                smi_tokenized = prop.get("smiles_tokenized", prop["smiles"])
                # Match SpecCal cleanup: trim boundary <s> and </s> only.
                if smi_tokenized.startswith("<s>"):
                    smi_tokenized = smi_tokenized[len("<s>"):]
                    if smi_tokenized.startswith(" "):
                        smi_tokenized = smi_tokenized[1:]
                if smi_tokenized.endswith("</s>"):
                    smi_tokenized = smi_tokenized[: -len("</s>")]
                    if smi_tokenized.endswith(" "):
                        smi_tokenized = smi_tokenized[:-1]
                # Match SpecCal behavior: canonical key for tree dedup is
                # tokenized SMILES with spaces removed (no RDKit canonicalization here).
                smi_canon = smi_tokenized.replace(" ", "")
                if smi_canon in seen:
                    continue
                # Skip molecules with disallowed elements (if formula is set)
                mol = Chem.MolFromSmiles(smi_canon)
                if mol is not None and self.formula_counts is not None:
                    if not self._has_valid_elements(mol):
                        continue
                seen.add(smi_canon)
                child = Node(smi_canon, parent=node, smiles_tokenized=smi_tokenized)
                child.features = getattr(node, "features", None)
                node.add_child(child)
                children.append(child)
                if len(children) >= target_n:
                    break

        print(f"[EXPAND] Created {len(children)} children (attempts={attempts})")
        return children

    # -----------------------------------------------------------------------
    # Evaluation
    # -----------------------------------------------------------------------

    def _evaluate(self, node: Node) -> None:
        if not is_valid_smiles(node.smiles):
            node.update_reward(INVALID_REWARD)
            return

        if node.smiles in self._reward_cache:
            cached = self._reward_cache[node.smiles]
            print(f"[EVAL-CACHE] {node.smiles}  reward={cached:.4f}")
            node.update_reward(float(cached))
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

            print(
                f"[EVAL] {node.smiles}  reward={reward_f:.4f}  "
                f"reward(penalized)={reward_with_penalty:.4f}"
            )
            node.update_reward(float(reward_with_penalty))
            self._reward_cache[node.smiles] = float(reward_with_penalty)
        except Exception as exc:
            print(f"[EVAL ERROR] {node.smiles}: {exc}")
            node.update_reward(INVALID_REWARD)

    # -----------------------------------------------------------------------
    # Backpropagation
    # -----------------------------------------------------------------------

    def _backpropagate(self, node: Node) -> None:
        rollout = node.reward
        cur = node
        while cur is not None:
            cur.visits += 1
            cur.value = (cur.value * (cur.visits - 1) + rollout) / cur.visits
            cur.average_reward = cur.value
            cur = cur.parent

    # -----------------------------------------------------------------------
    # Utils
    # -----------------------------------------------------------------------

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
        """Return normalized L2 formula mismatch over non-H allowed elements."""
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


# ---------------------------------------------------------------------------
# Top-N extraction with MMR diversity
# ---------------------------------------------------------------------------

def get_top_nodes(
    root: Node,
    n: int,
    mmr_lambda: float = 0.7,
    similarity_dedup_threshold: float = 0.9,
    formula_counts: Optional[Dict[str, int]] = None,
) -> List[Node]:
    """Extract up to *n* diverse, high-reward nodes from the MCTS tree.

    Selection strategy
    ------------------
    1. Collect all non-root nodes (depth-first).
    2. Deduplicate by canonical SMILES (keep best reward per SMILES).
    3. Normalise rewards and compute Morgan fingerprints.
    4. Use MMR (Maximal Marginal Relevance) to balance reward vs. diversity.
    5. Priority order: valid + formula-match > valid > invalid.
    """
    all_nodes: List[Node] = []

    def _traverse(node: Node) -> None:
        for child in node.children:
            all_nodes.append(child)
            _traverse(child)

    _traverse(root)

    if not all_nodes or n <= 0:
        return []

    # Step 1: dedup — keep highest-reward node per canonical SMILES
    best: Dict[str, Node] = {}
    for node in all_nodes:
        canon = canonicalize(node.smiles) or node.smiles
        if canon not in best or node.reward > best[canon].reward:
            best[canon] = node

    if not best:
        return []

    # Step 2: build candidate pool with fingerprints and metadata
    rewards = [nd.reward for nd in best.values()]
    r_min, r_max = min(rewards), max(rewards)
    r_range = max(r_max - r_min, 1e-9)

    candidates = []
    for node in best.values():
        mol = Chem.MolFromSmiles(node.smiles)
        is_valid = mol is not None
        fp = (
            AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
            if is_valid
            else None
        )
        formula_ok = True
        if formula_counts is not None and is_valid:
            non_h = [e for e in SUPPORTED_ELEMENTS if e != "H"]
            counts = {e: 0 for e in non_h}
            for atom in mol.GetAtoms():
                s = atom.GetSymbol()
                if s in counts:
                    counts[s] += 1
            formula_ok = all(
                counts[e] == formula_counts.get(e, 0) for e in non_h
            )
        candidates.append(
            {
                "node": node,
                "fp": fp,
                "is_valid": is_valid,
                "formula_match": formula_ok,
                "reward_norm": (node.reward - r_min) / r_range,
            }
        )

    # Step 3: priority pools
    pool_pf = [c for c in candidates if c["is_valid"] and c["formula_match"]]
    pool_v  = [c for c in candidates if c["is_valid"] and not c["formula_match"]]
    pool_inv = [c for c in candidates if not c["is_valid"]]

    selected: List[dict] = []
    for pool in (pool_pf, pool_v, pool_inv):
        if len(selected) >= n:
            break
        _mmr_fill(pool, selected, n - len(selected), mmr_lambda, similarity_dedup_threshold)

    return [c["node"] for c in selected[:n]]


def _mmr_fill(
    pool: List[dict],
    selected: List[dict],
    max_add: int,
    mmr_lambda: float,
    sim_thr: float,
) -> None:
    """Append up to *max_add* items from *pool* into *selected* using MMR."""
    lam = max(0.0, min(1.0, mmr_lambda))
    added = 0

    while pool and added < max_add:
        best_idx: Optional[int] = None
        best_score = float("-inf")

        for idx, cand in enumerate(pool):
            if not selected or cand["fp"] is None:
                novelty = 1.0
            else:
                max_sim = max(
                    (
                        DataStructs.TanimotoSimilarity(cand["fp"], s["fp"])
                        for s in selected
                        if s["fp"] is not None
                    ),
                    default=0.0,
                )
                novelty = 1.0 - max_sim

            score = lam * cand["reward_norm"] + (1.0 - lam) * novelty
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx is None:
            break

        picked = pool.pop(best_idx)
        selected.append(picked)
        added += 1

        # Near-duplicate pruning
        pool[:] = [
            c
            for c in pool
            if c["fp"] is None
            or picked["fp"] is None
            or DataStructs.TanimotoSimilarity(c["fp"], picked["fp"]) < sim_thr
        ]
