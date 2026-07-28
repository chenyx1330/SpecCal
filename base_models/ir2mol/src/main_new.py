import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

_IR2MOL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO_ROOT = os.path.dirname(os.path.dirname(_IR2MOL_ROOT))
_CHEMPROP_ROOT = os.path.join(_REPO_ROOT, "reward_models", "chemprop_ir")

if _IR2MOL_ROOT not in sys.path:
    sys.path.append(_IR2MOL_ROOT)
if _CHEMPROP_ROOT not in sys.path:
    sys.path.append(_CHEMPROP_ROOT)

from config.args_parser import parse_args
from src.mcts_core.engine import MCTSEngine
from src.mcts_core.node import Node
from src.IR2mol_wrapper.generator_new import IR2MolGenerator
from src.chemprop_wrapper.predictor_new import IRSIDReward


PHASE_TO_FEATURE = {
    "gas": [1.0, 0.0, 0.0, 0.0, 0.0],
    "liquid": [0.0, 1.0, 0.0, 0.0, 0.0],
    "kbr": [0.0, 0.0, 1.0, 0.0, 0.0],
    "nujolmull": [0.0, 0.0, 0.0, 1.0, 0.0],
    "ccl4": [0.0, 0.0, 0.0, 0.0, 1.0],
}

SUPPORTED_ELEMENTS = {"C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"}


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

# ============================
# ========= 数据加载工具 =======
# ============================
def load_data(spectra_path: str, raw_spectra_path: str, smiles_path: str, n_best: int = 10):
    """同时加载目标光谱、raw光谱和对应的初始SMILES组"""
    spectra = []
    with open(spectra_path, "r", encoding="utf-8") as f:
        for line in f:
            if "|" in line:
                header, vals = line.strip().split("|")
                spectra.append((header.strip(), [float(x) for x in vals.split()]))

    raw_spectra = []
    with open(raw_spectra_path, "r", encoding="utf-8") as f:
        for line in f:
            if "|" in line:
                header, vals = line.strip().split("|")
                raw_spectra.append((header.strip(), [float(x) for x in vals.split()]))
    
    with open(smiles_path, "r", encoding="utf-8") as f:
        all_smiles = [line.strip() for line in f if line.strip()]
    
    # 按 n_best 分组
    smiles_groups = [all_smiles[i : i + n_best] for i in range(0, len(all_smiles), n_best)]
    
    if len(spectra) != len(smiles_groups):
        print(f"警告: 光谱数({len(spectra)})与SMILES组数({len(smiles_groups)})不匹配!")
    if len(raw_spectra) != len(smiles_groups):
        print(f"警告: raw光谱数({len(raw_spectra)})与SMILES组数({len(smiles_groups)})不匹配!")

    n = min(len(spectra), len(raw_spectra), len(smiles_groups))
    return list(zip(spectra[:n], raw_spectra[:n], smiles_groups[:n]))

def get_top_nodes(
    root: Node,
    n: int,
    mmr_lambda: float = 0.7,
    similarity_dedup_threshold: float = 0.9,
    formula: Optional[str] = None,
) -> List[Node]:
    """从树中提取Top-N节点：优先合法且 formula match，再按MMR补齐。"""
    all_nodes = []

    def traverse(node):
        for child in node.children:
            all_nodes.append(child)
            traverse(child)

    traverse(root)

    if not all_nodes or n <= 0:
        return []

    # Step-1: 精确去重（同一canonical保留reward最高者）
    best_by_canonical = {}
    for node in all_nodes:
        canonical = node.smiles.replace(" ", "")
        prev = best_by_canonical.get(canonical)
        if prev is None or node.reward > prev.reward:
            best_by_canonical[canonical] = node

    # Step-2: 构建候选（记录合法性；合法分子才有指纹）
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

    # 奖励归一化，避免尺度影响MMR
    rewards = [float(c["node"].reward) for c in candidates]
    r_min, r_max = min(rewards), max(rewards)
    if r_max > r_min:
        for c in candidates:
            c["reward_norm"] = (float(c["node"].reward) - r_min) / (r_max - r_min)
    else:
        for c in candidates:
            c["reward_norm"] = 0.5

    # Step-3: 先选“合法且formula-match”，再选“其余合法”，最后才用非法SMILES补齐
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


def _fixed_quota_mix_results(
    refined_nodes: List[Node],
    initial_smiles: List[str],
    n_best: int,
    refined_quota: int,
) -> List[str]:
    """固定配额混合：top_k_refined + top_(N-k)_initial。"""
    quota = max(0, min(int(refined_quota), int(n_best)))

    results = []
    seen = set()

    # A) 固定配额保留refined
    for node in refined_nodes[:quota]:
        smi = _get_tokenized_smiles(node)
        canonical = node.smiles.replace(" ", "")
        if canonical in seen:
            continue
        seen.add(canonical)
        results.append(smi)

    # B) 用initial补足到N
    for smi in initial_smiles:
        if len(results) >= n_best:
            break
        canonical = smi.replace(" ", "")
        if canonical in seen:
            continue
        seen.add(canonical)
        results.append(smi)

    # C) 若仍不足，再从剩余refined补齐
    if len(results) < n_best:
        for node in refined_nodes[quota:]:
            if len(results) >= n_best:
                break
            smi = _get_tokenized_smiles(node)
            canonical = node.smiles.replace(" ", "")
            if canonical in seen:
                continue
            seen.add(canonical)
            results.append(smi)

    return results[:n_best]

def _safe_filename(text: str) -> str:
    """Create a filesystem-safe name using only ASCII chars."""
    cleaned = []
    for ch in text:
        if ch.isalnum() or ch in ("-", "_"):
            cleaned.append(ch)
        else:
            cleaned.append("_")
    return "".join(cleaned)

def save_tree_info(root: Node, output_path: str):
    """Save a text snapshot of the MCTS tree."""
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
            # Keep a stable order in output (left-to-right)
            for child in reversed(node.children):
                stack.append((child, depth + 1))

def _get_tokenized_smiles(node: Node) -> str:
    """Prefer tokenized SMILES when available."""
    if node.smiles_tokenized:
        return node.smiles_tokenized
    return node.smiles

# ============================
# ========= 主程序逻辑 =========
# ============================

def run_refinement():
    start_time = time.time()
    args = parse_args()
    phase = args.phase.lower().strip()
    reward_mode = args.reward_mode.lower().strip()
    phase_feature = None if phase == "all" else PHASE_TO_FEATURE[phase]
    n_best = 10 # 每组10个
    
    # 1. 初始化模型
    generator = IR2MolGenerator(
        pt_path=args.ir2mol_model,
        device=args.device
    )
    evaluator = IRSIDReward(
        model_path=args.chemprop_model,
        device=args.device,
        phase=phase,
        init_chemprop=(reward_mode == "chem"),
        use_gaussian_smoothing=args.use_gaussian_smoothing,
    )

    # 2. 加载数据
    if not args.spectra_file:
        raise ValueError("Must provide --spectra_file for target IR.")
    if not args.target_spectra_file:
        raise ValueError("Must provide --target_spectra_file for raw spectra.")
    if not args.initial_predictions_file:
        raise ValueError("Must provide --initial_predictions_file.")
    data_batches = load_data(args.spectra_file, args.target_spectra_file, args.initial_predictions_file, n_best)
    output_path = os.path.join(args.output_dir, "refined_results.txt")
    trees_dir = os.path.join(args.output_dir, "trees")
    stats_path = os.path.join(args.output_dir, "exploration_stats.csv")
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(trees_dir, exist_ok=True)

    # 探索统计：早停比例、top10 中“新节点”（非根子节点）比例
    stats_header = "sample_id,formula,early_stop,n_new_in_top10,n_from_root\n"
    with open(stats_path, "w", encoding="utf-8") as sf:
        sf.write(stats_header)

    print(f"开始处理 {len(data_batches)} 组数据...")

    with open(output_path, "w", encoding="utf-8") as out_f:
        for i, ((formula, target_ir), (raw_formula, raw_spectra), initial_smiles) in enumerate(data_batches):
            print(f"[{i+1}/{len(data_batches)}] 正在搜索: {formula}")
            
            root_node = Node(smiles="[ROOT]", is_root=True)
            engine = MCTSEngine(
                ir_generator=generator,
                ir_evaluator=evaluator,
                formula=formula,
                root_node=root_node,
                reward_mode=reward_mode,
                phase_feature=phase_feature,
                formula_penalty_weight=args.formula_penalty_weight,
                max_iterations=args.mcts_iterations,
                reward_threshold=args.reward_threshold,
                C_param=args.mcts_c,
                num_samples=args.sample_tokens,
                num_pos=args.num_pos,
                temperature=args.temperature,
                position_penalty_weight=args.position_penalty_weight,
                max_sampling_attempts=args.max_sampling_attempts,
            )

            # 将初始 10 个 SMILES 加入根节点并评分
            for smi in initial_smiles:
                smi_tokenized = smi
                smi_canonical = smi.replace(" ", "")
                child = Node(smi_canonical, parent=root_node, smiles_tokenized=smi_tokenized)
                child.features = phase_feature
                # 初始评价（非法SMILES会在_evaluate中赋值为-0.1）
                engine._evaluate(child, raw_spectra)
                root_node.add_child(child)
                engine._backpropagate(child)

            # 3. 运行 MCTS 搜索
            # MCTS搜索阶段使用与 phase 一致的 feature；phase=all 时由 predictor 内部尝试全部 phase。
            early_stopped = engine.run(target_ir, raw_spectra)

            # 3.1 保存当前搜索树信息
            safe_formula = _safe_filename(formula)
            tree_path = os.path.join(trees_dir, f"tree_{i+1:04d}_{safe_formula}.txt")
            save_tree_info(root_node, tree_path)

            # 4. 提取并保存结果
            best_nodes = get_top_nodes(
                root_node,
                n_best,
                mmr_lambda=args.mmr_lambda,
                similarity_dedup_threshold=args.similarity_dedup_threshold,
                formula=formula,
            )
            results = _fixed_quota_mix_results(
                refined_nodes=best_nodes,
                initial_smiles=initial_smiles,
                n_best=n_best,
                refined_quota=args.refined_quota,
            )

            # 5. 探索统计：top10 中有多少是“新节点”（不在初始根子节点中）
            canonical_initial = {s.replace(" ", "") for s in initial_smiles}
            n_from_root = sum(1 for s in results if s.replace(" ", "") in canonical_initial)
            n_new_in_top10 = len(results) - n_from_root

            with open(stats_path, "a", encoding="utf-8") as sf:
                sf.write(f"{i+1},{safe_formula},{early_stopped},{n_new_in_top10},{n_from_root}\n")

            # 写入文件 (每行一个 SMILES)
            for res_smi in results[:n_best]:
                out_f.write(f"{res_smi}\n")
            out_f.flush() # 实时保存

    print(f"处理完成！结果已保存至: {output_path}")
    print(f"探索统计已保存至: {stats_path}")
    elapsed_sec = time.time() - start_time
    print(f"总运行时间: {elapsed_sec:.2f} 秒")

if __name__ == "__main__":
    run_refinement()
