"""
mcts_main.py — MCTS refinement pipeline for Patch Transformer
====================================================================

Workflow
--------
1. Load the trained Patch Transformer model.
2. Load test samples from ``test_set.pt`` (plus vocabs to decode gt strings).
3. Load raw IR from ``raw_ir_txt`` for ChemProp SID scoring.
4. For each test molecule:
   a. Encode the spectrum (+ formula) once to get ``memory``.
    b. Load initial SMILES candidates (grouped per molecule).
    c. Add initial candidates as the first-layer children of the root.
   d. Run ``PatchMCTSEngine`` to refine the initial prediction.
   e. Collect top-N diverse results from the explored tree.
5. Write results to ``<save_path>/mcts_results.txt`` and compute metrics.

Usage
-----
    python -m mcts_main --para mcts_para_template.yaml
"""

import argparse
import copy
import logging
import os
import random
import re
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from tqdm import tqdm

# Ensure the code root is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcts.engine import PatchMCTSEngine  # noqa: E402
from mcts.generator import PatchBasedGenerator           # noqa: E402
from mcts.node import Node                               # noqa: E402
from mcts.reward import ChemPropSIDReward  # noqa: E402


import yaml  # noqa: E402


PHASE_TO_FEATURE = {
    "gas": [1.0, 0.0, 0.0, 0.0, 0.0],
    "liquid": [0.0, 1.0, 0.0, 0.0, 0.0],
    "kbr": [0.0, 0.0, 1.0, 0.0, 0.0],
    "nujolmull": [0.0, 0.0, 0.0, 1.0, 0.0],
    "ccl4": [0.0, 0.0, 0.0, 0.0, 1.0],
}

SUPPORTED_ELEMENTS = {"C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def canonicalize_safe(smiles: str) -> str:
    try:
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToSmiles(mol) if mol is not None else smiles
    except Exception:
        return smiles


def _normalize_smiles_text(smiles: str) -> str:
    return "".join(str(smiles).split())


def _canonical_for_dedup(smiles: str) -> str:
    return "".join(str(smiles).split())


def _get_tokenized_smiles(node: Node) -> str:
    if getattr(node, "smiles_tokenized", None):
        return node.smiles_tokenized
    return node.smiles


def _safe_filename(text: str) -> str:
    cleaned = []
    for ch in str(text):
        if ch.isalnum() or ch in ("-", "_"):
            cleaned.append(ch)
        else:
            cleaned.append("_")
    return "".join(cleaned)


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


def save_hyperparameter_snapshot(
    output_path: str,
    raw_config: Dict,
    resolved_hparams: Dict,
) -> None:
    """Persist full hyperparameters for reproducibility."""
    payload = {
        "raw_config": copy.deepcopy(raw_config),
        "resolved_hyperparameters": copy.deepcopy(resolved_hparams),
    }
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=True, allow_unicode=False)


def _fixed_quota_mix_results(
    refined_nodes: list[Node],
    initial_smiles: list[str],
    n_best: int,
    refined_quota: int,
) -> list[str]:
    quota = max(0, min(int(refined_quota), int(n_best)))
    results: list[str] = []
    seen = set()

    for node in refined_nodes[:quota]:
        smi = _get_tokenized_smiles(node)
        canon = _canonical_for_dedup(node.smiles)
        if canon in seen:
            continue
        seen.add(canon)
        results.append(smi)

    for smi in initial_smiles:
        if len(results) >= n_best:
            break
        canon = _canonical_for_dedup(smi)
        if canon in seen:
            continue
        seen.add(canon)
        results.append(smi)

    if len(results) < n_best:
        for node in refined_nodes[quota:]:
            if len(results) >= n_best:
                break
            smi = _get_tokenized_smiles(node)
            canon = _canonical_for_dedup(node.smiles)
            if canon in seen:
                continue
            seen.add(canon)
            results.append(smi)

    return results[:n_best]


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
    """Mirror MCTSEngine._matches_formula behavior (ignore H exact match)."""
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
    """Select up to max_add items from pool and append into selected in-place."""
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
                max_sim = max(
                    DataStructs.TanimotoSimilarity(cand["fp"], s["fp"]) for s in selected
                )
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

        # Near-neighbor dedup against the newly selected node.
        remained = []
        for cand in pool:
            sim = DataStructs.TanimotoSimilarity(cand["fp"], picked["fp"])
            if sim < sim_thr:
                remained.append(cand)
        pool[:] = remained


def get_top_nodes(
    root: Node,
    n: int,
    mmr_lambda: float = 0.7,
    similarity_dedup_threshold: float = 0.9,
    formula: Optional[str] = None,
) -> List[Node]:
    """Extract Top-N nodes with main_new.py-equivalent priority and MMR."""
    all_nodes = []

    def traverse(node):
        for child in node.children:
            all_nodes.append(child)
            traverse(child)

    traverse(root)

    if not all_nodes or n <= 0:
        return []

    # Step-1: exact dedup (keep best-reward node for each canonical text)
    best_by_canonical = {}
    for node in all_nodes:
        canonical = node.smiles.replace(" ", "")
        prev = best_by_canonical.get(canonical)
        if prev is None or node.reward > prev.reward:
            best_by_canonical[canonical] = node

    # Step-2: build candidate pool (only valid molecules have fingerprints)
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
        for c in candidates:
            c["reward_norm"] = (float(c["node"].reward) - r_min) / (r_max - r_min)
    else:
        for c in candidates:
            c["reward_norm"] = 0.5

    selected = []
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


def _decode_ids_to_text(ids: Sequence[int], itos: Sequence[str]) -> str:
    tokens: List[str] = []
    for idx in ids:
        if idx < 0 or idx >= len(itos):
            continue
        tok = itos[idx]
        if tok in ("<s>", "</s>", "<blank>", "<unk>"):
            continue
        tokens.append(tok)
    return "".join(tokens)


def _tensor_to_ids(x) -> List[int]:
    if torch.is_tensor(x):
        return x.detach().cpu().reshape(-1).tolist()
    return list(x)


def load_test_data_from_pt(
    test_set_pt: str,
    vocab_smiles_path: str,
    formula_mode: bool,
    vocab_formula_path: Optional[str] = None,
) -> List[Dict]:
    """Load test samples from test_set.pt and decode text fields with vocabs.

    Returned items contain:
      - spec: model-ready spectrum tensor/list (already preprocessed)
      - gt_smiles: decoded ground-truth smiles string
      - formula: decoded formula string (or None)
      - formula_ids: token ids for formula input (or None)
    """
    test_obj = torch.load(test_set_pt)
    smiles_vocab = torch.load(vocab_smiles_path, map_location="cpu")
    smiles_itos = smiles_vocab.get_itos()

    formula_itos = None
    if formula_mode:
        if not vocab_formula_path:
            raise ValueError("vocab_formula is required when formula=True")
        formula_vocab = torch.load(vocab_formula_path, map_location="cpu")
        formula_itos = formula_vocab.get_itos()

    samples: List[Dict] = []

    if hasattr(test_obj, "spec_list") and hasattr(test_obj, "smi_list"):
        for i, spec in enumerate(test_obj.spec_list):
            smi_ids = _tensor_to_ids(test_obj.smi_list[i])
            gt_smiles = _decode_ids_to_text(smi_ids, smiles_itos)

            formula_text = None
            formula_ids = None
            if formula_mode and hasattr(test_obj, "formula_list"):
                formula_ids = _tensor_to_ids(test_obj.formula_list[i])
                formula_text = _decode_ids_to_text(formula_ids, formula_itos)

            samples.append(
                {
                    "spec": spec,
                    "gt_smiles": gt_smiles,
                    "formula": formula_text,
                    "formula_ids": formula_ids,
                }
            )
        return samples

    if hasattr(test_obj, "iterrows") and all(
        c in test_obj.columns for c in ["spectra", "smiles"]
    ):
        for _, row in test_obj.iterrows():
            formula_text = row["formula"] if formula_mode and "formula" in row else None
            formula_ids = None
            if formula_mode and formula_text is not None:
                token_matches = []
                # keep compact formula for downstream parser
                formula_text = "".join(str(formula_text).split())
                token_matches = []
                import re

                for seg in re.findall(r"[A-Z][a-z]*\d*", formula_text):
                    token_matches.extend([x for x in re.split(r"(\d+)", seg) if x])
                stoi = torch.load(vocab_formula_path, map_location="cpu").get_stoi() if formula_mode else {}
                formula_ids = [stoi.get(tok, stoi.get("<unk>", 0)) for tok in token_matches]

            samples.append(
                {
                    "spec": row["spectra"],
                    "gt_smiles": str(row["smiles"]),
                    "formula": formula_text,
                    "formula_ids": formula_ids,
                }
            )
        return samples

    raise ValueError("Unsupported test_set.pt structure. Expected generateDataset-like object.")


def _parse_raw_ir_line(line: str) -> List[float]:
    payload = line.split("|", 1)[1].strip() if "|" in line else line.strip()
    if not payload:
        raise ValueError("Empty IR payload line in raw_ir_txt")
    return [float(x) for x in payload.split()]


def load_raw_ir_txt(raw_ir_txt: str) -> List[List[float]]:
    rows: List[List[float]] = []
    with open(raw_ir_txt, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(_parse_raw_ir_line(line))
    return rows


def load_initial_smiles_txt(path: str) -> List[str]:
    rows: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(line)
    return rows


def build_initial_smiles_for_sample(
    rows: Optional[List[str]],
    mol_idx: int,
    group_size: int,
    fallback_smiles: str,
) -> List[Dict[str, str]]:
    if rows is None:
        base = [fallback_smiles]
    else:
        start = mol_idx * group_size
        end = start + group_size
        base = rows[start:end]

    cleaned: List[Dict[str, str]] = []
    for smi in base:
        smi_tokenized = str(smi).strip()
        smi_canonical = _normalize_smiles_text(smi_tokenized)
        if not smi_canonical:
            continue
        cleaned.append({"canonical": smi_canonical, "tokenized": smi_tokenized})

    if not cleaned:
        fallback = _normalize_smiles_text(fallback_smiles)
        cleaned = [{"canonical": fallback, "tokenized": fallback}]

    return cleaned


def encode_from_test_sample(generator: PatchBasedGenerator, spec_values, formula_ids: Optional[List[int]]):
    spec_t = torch.as_tensor(spec_values, dtype=torch.float, device=generator.device).reshape(1, -1)
    with torch.no_grad():
        if generator.formula and formula_ids is not None:
            f_t = torch.tensor([formula_ids], dtype=torch.long, device=generator.device)
            f_mask = (f_t != generator.pad_idx).unsqueeze(-2)
            spec_mask = torch.ones(1, 1, generator.spec_mask_len, dtype=torch.bool, device=generator.device)
            src_mask = torch.cat((f_mask, spec_mask), dim=-1)
            memory = generator.model.encode(f_t, spec_t, src_mask)
        else:
            src_mask = torch.ones(1, 1, generator.spec_mask_len, dtype=torch.bool, device=generator.device)
            memory = generator.model.encode(spec_t, src_mask)
    return memory, src_mask


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="MCTS refinement for Patch Transformer.")
    parser.add_argument("--para", type=str, required=True, help="Path to YAML config file.")
    args = parser.parse_args()

    with open(args.para, "r") as f:
        config = yaml.safe_load(f)

    save_path: str = config["save_path"]
    os.makedirs(save_path, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(save_path, "mcts.log")),
        ],
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logger = logging.getLogger("MCTS_MAIN")
    logger.info("Config: %s", config)

    set_random_seed(config.get("seed", 42))

    phase_name = str(config.get("phase", "gas")).lower().strip()
    phase_feature = None if phase_name == "all" else PHASE_TO_FEATURE.get(phase_name)

    # ------------------------------------------------------------------
    # Build generator
    # ------------------------------------------------------------------
    logger.info("Building PatchBasedGenerator ...")
    generator = PatchBasedGenerator(
        model_path=config["model"],
        vocab_smiles_path=config["vocab_smiles"],
        spec_len=config["spec_len"],
        patch_len=config["patch_len"],
        spec_mask_len=config["spec_mask_len"],
        d_model=config["d_model"],
        num_heads=config["num_heads"],
        layer_num=config["layer_num"],
        d_ff=config["d_ff"],
        dropout=config["dropout"],
        formula=config.get("formula", True),
        vocab_formula_path=config.get("vocab_formula"),
    )

    # ------------------------------------------------------------------
    # Evaluator (ChemProp only)
    # ------------------------------------------------------------------
    chemprop_model_path = config.get("chemprop_model")
    if not chemprop_model_path:
        raise ValueError("chemprop_model is required. OptionA/PatchModelReward has been removed.")

    logger.info("Reward: ChemPropSIDReward (chemprop model: %s)", chemprop_model_path)
    _chemprop_evaluator = ChemPropSIDReward(
        chemprop_model_path=chemprop_model_path,
        device="cuda" if torch.cuda.is_available() else "cpu",
        phase=config.get("phase", "gas"),
        formula_penalty_weight=config.get("formula_penalty_weight", 0.2),
        use_gaussian_smoothing=bool(config.get("use_gaussian_smoothing", False)),
        gaussian_sigma=float(config.get("gaussian_sigma", 1.0)),
    )

    # ------------------------------------------------------------------
    # Load test data
    # ------------------------------------------------------------------
    test_set_pt = config["test_set_pt"]
    logger.info("Loading test data from %s ...", test_set_pt)
    test_samples = load_test_data_from_pt(
        test_set_pt=test_set_pt,
        vocab_smiles_path=config["vocab_smiles"],
        formula_mode=config.get("formula", True),
        vocab_formula_path=config.get("vocab_formula"),
    )
    logger.info("Test set: %d molecules", len(test_samples))

    raw_ir_txt = config.get("raw_ir_txt")
    raw_ir_rows: Optional[List[List[float]]] = None
    if raw_ir_txt:
        logger.info("Loading raw IR for scoring from %s ...", raw_ir_txt)
        raw_ir_rows = load_raw_ir_txt(raw_ir_txt)
        if len(raw_ir_rows) < len(test_samples):
            raise ValueError(
                f"raw_ir_txt rows ({len(raw_ir_rows)}) < test samples ({len(test_samples)})"
            )

    # ------------------------------------------------------------------
    # Output files
    # ------------------------------------------------------------------
    top_n: int = config.get("top_n", 10)
    result_file = os.path.join(save_path, "mcts_results.txt")
    tgt_file    = os.path.join(save_path, "mcts_tgt.txt")
    trees_dir = os.path.join(save_path, "trees")
    stats_file = os.path.join(save_path, "exploration_stats.csv")
    os.makedirs(trees_dir, exist_ok=True)

    # Clear output files
    open(result_file, "w").close()
    open(tgt_file, "w").close()

    formula_mode: bool = config.get("formula", True)
    refined_quota: int = config.get("refined_quota", top_n)
    use_fixed_quota_mix = bool(
        config.get("fixed_quota_mix_result", config.get("fixed_quota_fix_result", True))
    )

    hyperparams_file = os.path.join(save_path, "mcts_hyperparameters.yaml")
    resolved_hparams = {
        "seed": config.get("seed", 42),
        "phase": config.get("phase", "gas"),
        "phase_name_normalized": phase_name,
        "phase_feature": phase_feature,
        "formula": formula_mode,
        "top_n": top_n,
        "refined_quota": refined_quota,
        "fixed_quota_mix_result": use_fixed_quota_mix,
        "initial_group_size": max(1, int(config.get("initial_group_size", 10))),
        "mmr_lambda": config.get("mmr_lambda", 0.7),
        "sim_dedup_thr": config.get("sim_dedup_thr", 0.9),
        "formula_penalty_weight": config.get("formula_penalty_weight", 0.2),
        "use_gaussian_smoothing": bool(config.get("use_gaussian_smoothing", False)),
        "gaussian_sigma": float(config.get("gaussian_sigma", 1.0)),
        "max_iterations": config.get("max_iterations", 30),
        "reward_threshold": config.get("reward_threshold", 0.95),
        "C_param": config.get("C_param", 1.4),
        "num_samples": config.get("num_samples", 2),
        "num_pos": config.get("num_pos", 1),
        "temperature": config.get("temperature", 1.2),
        "position_penalty_weight": config.get("position_penalty_weight", 0.2),
        "max_sampling_attempts": config.get("max_sampling_attempts", 5),
        "decode_max_len": config.get("decode_max_len", 60),
        "decode_max_extra_tokens": config.get("decode_max_extra_tokens", 20),
    }
    save_hyperparameter_snapshot(
        output_path=hyperparams_file,
        raw_config=config,
        resolved_hparams=resolved_hparams,
    )
    logger.info("Hyperparameters snapshot -> %s", hyperparams_file)

    initial_smiles_rows: Optional[List[str]] = None
    initial_smiles_txt = config.get("initial_smiles_txt")
    initial_group_size = max(1, int(config.get("initial_group_size", 10)))
    if initial_smiles_txt:
        logger.info("Loading initial smiles from %s ...", initial_smiles_txt)
        initial_smiles_rows = load_initial_smiles_txt(initial_smiles_txt)
        min_needed = len(test_samples) * initial_group_size
        if len(initial_smiles_rows) < min_needed:
            raise ValueError(
                f"initial_smiles_txt rows ({len(initial_smiles_rows)}) < required ({min_needed})"
            )

    with open(stats_file, "w", encoding="utf-8") as sf:
        sf.write("sample_id,formula,early_stop,n_new_in_top10,n_from_root\n")

    logger.info("Starting MCTS refinement ...")
    t0 = time.time()

    with open(result_file, "a", encoding="utf-8", buffering=1) as rf, open(
        tgt_file, "a", encoding="utf-8", buffering=1
    ) as tf:
        for mol_idx, row in tqdm(
            enumerate(test_samples), total=len(test_samples), desc="Molecules"
        ):
            spectrum_preprocessed = row["spec"]
            formula_str  = row.get("formula") if formula_mode else None
            formula_ids  = row.get("formula_ids") if formula_mode else None
            gt_smiles    = row["gt_smiles"]

            tf.write(gt_smiles + "\n")
            tf.flush()
            try:
                os.fsync(tf.fileno())
            except OSError:
                pass

            try:
                # ---- Encode once per molecule --------------------------------
                memory, src_mask = encode_from_test_sample(
                    generator=generator,
                    spec_values=spectrum_preprocessed,
                    formula_ids=formula_ids,
                )

                # ---- Initial seed for refine (no beam search) ----------------
                if initial_smiles_rows is not None:
                    initial_pairs = build_initial_smiles_for_sample(
                        rows=initial_smiles_rows,
                        mol_idx=mol_idx,
                        group_size=initial_group_size,
                        fallback_smiles=gt_smiles,
                    )
                else:
                    initial_pairs = build_initial_smiles_for_sample(
                        rows=None,
                        mol_idx=mol_idx,
                        group_size=initial_group_size,
                        fallback_smiles=gt_smiles,
                    )

                initial_smiles = [p["tokenized"] for p in initial_pairs]

                # ---- Per-molecule evaluator (ChemProp only) -------------------
                if raw_ir_rows is None:
                    raise ValueError("raw_ir_txt is required for ChemProp scoring")
                _raw_spec_copy = list(raw_ir_rows[mol_idx])

                class _ChemPropEvalAdapter:
                    def __init__(self, base_eval, target_ir_raw_, phase_feat=None):
                        self._base = base_eval
                        self._tgt  = target_ir_raw_
                        self._feat = phase_feat

                    def calculate_reward(self, smiles, **kwargs):
                        eval_features = kwargs.get("features", self._feat)
                        return self._base.calculate_reward(
                            smiles=smiles,
                            target_ir=self._tgt,
                            features=eval_features,
                        )

                mol_evaluator = _ChemPropEvalAdapter(
                    _chemprop_evaluator,
                    _raw_spec_copy,
                    phase_feat=phase_feature,
                )

                # ---- MCTS root + initial first-layer children ---------------
                root = Node("[ROOT]", is_root=True)

                # ---- Run MCTS ------------------------------------------------
                engine = PatchMCTSEngine(
                    generator=generator,
                    evaluator=mol_evaluator,
                    root_node=root,
                    memory=memory,
                    src_mask=src_mask,
                    formula=formula_str,
                    formula_penalty_weight=config.get("formula_penalty_weight", 0.2),
                    max_iterations=config.get("max_iterations", 30),
                    reward_threshold=config.get("reward_threshold", 0.95),
                    C_param=config.get("C_param", 1.4),
                    num_samples=config.get("num_samples", 2),
                    num_pos=config.get("num_pos", 1),
                    temperature=config.get("temperature", 1.2),
                    position_penalty_weight=config.get("position_penalty_weight", 0.2),
                    max_sampling_attempts=config.get("max_sampling_attempts", 5),
                    decode_max_len=config.get("decode_max_len", 60),
                    decode_max_extra_tokens=config.get("decode_max_extra_tokens", 20),
                )

                # Seed tree with grouped initial smiles as first-layer children.
                for pair in initial_pairs:
                    smi = pair["canonical"]
                    smi_tokenized = pair["tokenized"]
                    if not smi:
                        continue
                    child = Node(smi, parent=root, smiles_tokenized=smi_tokenized)
                    child.features = phase_feature
                    root.add_child(child)
                    engine._evaluate(child)
                    engine._backpropagate(child)

                early_stopped = engine.run()

                # Save tree snapshot for this molecule.
                safe_formula = _safe_filename(formula_str if formula_str is not None else "no_formula")
                tree_path = os.path.join(trees_dir, f"tree_{mol_idx + 1:04d}_{safe_formula}.txt")
                save_tree_info(root, tree_path)

                # ---- Collect top-N from the tree ----------------------------
                top_nodes = get_top_nodes(
                    root=root,
                    n=top_n,
                    mmr_lambda=config.get("mmr_lambda", 0.7),
                    similarity_dedup_threshold=config.get("sim_dedup_thr", 0.9),
                    formula=formula_str,
                )

                if use_fixed_quota_mix:
                    top_smiles = _fixed_quota_mix_results(
                        refined_nodes=top_nodes,
                        initial_smiles=initial_smiles,
                        n_best=top_n,
                        refined_quota=refined_quota,
                    )
                else:
                    top_smiles = []
                    seen = set()
                    for node in top_nodes:
                        if len(top_smiles) >= top_n:
                            break
                        smi = _get_tokenized_smiles(node)
                        canon = _canonical_for_dedup(node.smiles)
                        if canon in seen:
                            continue
                        seen.add(canon)
                        top_smiles.append(smi)

                while len(top_smiles) < top_n:
                    top_smiles.append("INVALID")

                canonical_initial = {_canonical_for_dedup(s) for s in initial_smiles}
                n_from_root = sum(1 for smi in top_smiles if _canonical_for_dedup(smi) in canonical_initial)
                n_new_in_top10 = len(top_smiles) - n_from_root
                with open(stats_file, "a", encoding="utf-8") as sf:
                    sf.write(
                        f"{mol_idx + 1},{safe_formula},{early_stopped},{n_new_in_top10},{n_from_root}\n"
                    )

                for smi in top_smiles[:top_n]:
                    rf.write(smi + "\n")
                rf.flush()
                try:
                    os.fsync(rf.fileno())
                except OSError:
                    pass

            except Exception as exc:
                logger.error("Mol %d error: %s", mol_idx, exc, exc_info=True)
                for _ in range(top_n):
                    rf.write("INVALID\n")
                rf.flush()
                try:
                    os.fsync(rf.fileno())
                except OSError:
                    pass
                with open(stats_file, "a", encoding="utf-8") as sf:
                    sf.write(f"{mol_idx + 1},error,False,0,0\n")

    elapsed = time.time() - t0
    logger.info("Refinement complete.  Time: %.1f s  (%.2f s/mol)", elapsed, elapsed / max(1, len(test_samples)))
    logger.info("Results -> %s", result_file)
    logger.info("Tree snapshots -> %s", trees_dir)
    logger.info("Exploration stats -> %s", stats_file)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    try:
        from utils import score_main  # available in the code root

        score_main(
            inference_path=result_file,
            tgt_path=tgt_file,
            save_path=save_path,
            n_beams=top_n,
        )
    except Exception as exc:
        logger.warning("Metrics computation skipped: %s", exc)


if __name__ == "__main__":
    main()
