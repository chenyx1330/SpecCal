from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds.MurckoScaffold import GetScaffoldForMol

from utils.model import CoCa
from utils.tokenizer import Tokenizer
from utils.vit import SimpleViT

from .engine import BaseModelMCTSEngine, fixed_quota_mix_results, get_top_nodes, save_tree_info
from .generator import SpecToStrucGenerator
from .node import Node
from .reward import ChemPropSIDReward, FormulaConstraintReward, PHASE_TO_FEATURE
from .txt_loader import SpectrumRow, load_spectrum_txt


def _safe_filename(text: str) -> str:
    cleaned = []
    for ch in str(text):
        if ch.isalnum() or ch in ("-", "_"):
            cleaned.append(ch)
        else:
            cleaned.append("_")
    return "".join(cleaned)


def _normalize_smiles_text(smiles: str) -> str:
    return "".join(str(smiles).split())


def _seed_everything(seed: int = 3247) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _canonical_smiles(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def _canonical_scaffold(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return Chem.MolToSmiles(GetScaffoldForMol(mol))


def _calc_sampling_metrics(
    grouped_predictions: List[List[str]],
    grouped_targets: List[str],
    n_best: int,
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    if not grouped_predictions or not grouped_targets:
        for i in range(n_best):
            metrics[f"Top-{i + 1}"] = 0.0
        return metrics

    total = min(len(grouped_predictions), len(grouped_targets))
    ranks: List[int] = []
    for i in range(total):
        target = _canonical_smiles(grouped_targets[i])
        preds = [_canonical_smiles(p) for p in grouped_predictions[i]]
        preds = [p for p in preds if p is not None]

        if target is None or target not in preds:
            ranks.append(n_best)
        else:
            ranks.append(preds.index(target))

    for i in range(n_best):
        top_n = sum(1 for r in ranks if r <= i) / total
        metrics[f"Top-{i + 1}"] = float(top_n)
    return metrics


def _calc_smiles_scaffold_topk_metrics(
    grouped_predictions: List[List[str]],
    grouped_targets: List[str],
    top_ks: Sequence[int] = (1, 5, 10),
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    if not grouped_predictions or not grouped_targets:
        for k in top_ks:
            metrics[f"smiles_match_top{k}"] = 0.0
            metrics[f"scaffold_match_top{k}"] = 0.0
        return metrics

    total = min(len(grouped_predictions), len(grouped_targets))
    smiles_hits = {int(k): 0 for k in top_ks}
    scaffold_hits = {int(k): 0 for k in top_ks}

    for i in range(total):
        tgt_smi = _canonical_smiles(grouped_targets[i])
        tgt_scaf = _canonical_scaffold(grouped_targets[i])

        pred_smis: List[str] = []
        pred_scafs: List[str] = []
        for p in grouped_predictions[i]:
            p_smi = _canonical_smiles(p)
            if p_smi is None:
                continue
            pred_smis.append(p_smi)

            p_scaf = _canonical_scaffold(p_smi)
            if p_scaf is not None:
                pred_scafs.append(p_scaf)

        for k in top_ks:
            k_int = int(k)
            if tgt_smi is not None and tgt_smi in pred_smis[:k_int]:
                smiles_hits[k_int] += 1
            if tgt_scaf is not None and tgt_scaf in pred_scafs[:k_int]:
                scaffold_hits[k_int] += 1

    for k in top_ks:
        k_int = int(k)
        metrics[f"smiles_match_top{k_int}"] = float(smiles_hits[k_int] / total)
        metrics[f"scaffold_match_top{k_int}"] = float(scaffold_hits[k_int] / total)

    return metrics


def _extract_spectrum_columns(df: pd.DataFrame) -> List[str]:
    spectrum_cols = [c for c in df.columns if str(c).startswith("spectrum_")]
    if not spectrum_cols:
        raise ValueError("No spectrum_* columns found in split CSV.")

    def _key(col: str):
        try:
            return int(col.split("_", 1)[1])
        except Exception:
            return col

    spectrum_cols = sorted(spectrum_cols, key=_key)
    return spectrum_cols


def _parse_numeric_sequence(value: Any) -> List[float]:
    if isinstance(value, (list, tuple, np.ndarray)):
        return [float(x) for x in value]
    if torch.is_tensor(value):
        return [float(x) for x in value.detach().cpu().reshape(-1).tolist()]
    if isinstance(value, str):
        text = value.strip().replace("[", " ").replace("]", " ").replace(",", " ")
        if not text:
            return []
        return [float(x) for x in text.split()]
    raise ValueError(f"Unsupported raw IR value type: {type(value)}")


def _build_model(config: Dict[str, Any], tokenizer: Tokenizer, device: torch.device) -> CoCa:
    vit = SimpleViT(
        seq_len=int(config.get("seq_len", 2000)),
        patch_size=int(config.get("patch_size", 40)),
        num_classes=None,
        dim=int(config.get("vit_dim", 1024)),
        depth=int(config.get("vit_depth", 6)),
        heads=int(config.get("vit_heads", 8)),
        mlp_dim=int(config.get("vit_mlp_dim", 1024)),
        channels=int(config.get("vit_channels", 1)),
        dim_head=int(config.get("dim_head", 64)),
    ).to(device)

    model = CoCa(
        dim=int(config.get("coca_dim", 512)),
        img_encoder=vit,
        image_dim=int(config.get("image_dim", 1024)),
        num_tokens=len(tokenizer.vocab),
        unimodal_depth=int(config.get("unimodal_depth", 6)),
        multimodal_depth=int(config.get("multimodal_depth", 9)),
        dim_head=int(config.get("dim_head", 64)),
        heads=int(config.get("coca_heads", 8)),
        caption_loss_weight=float(config.get("caption_loss_weight", 1.0)),
        contrastive_loss_weight=float(config.get("contrastive_loss_weight", 0.0)),
        pad_id=int(tokenizer.pad_token_id),
    ).to(device)

    ckpt = torch.load(config["model_checkpoint_path"], map_location=torch.device("cpu"))
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt
    model.load_state_dict(state)

    model.eval()
    return model


def run_mcts_pipeline(config: Dict[str, Any]) -> Dict[str, Any]:
    _seed_everything(int(config.get("seed", 3247)))

    split_csv = Path(config["split_csv"])
    if not split_csv.is_file():
        raise FileNotFoundError(f"split_csv not found: {split_csv}")

    df = pd.read_csv(split_csv)
    if "split" not in df.columns or "smiles" not in df.columns:
        raise ValueError("split.csv must include at least columns: split, smiles")

    test_df = df[df["split"] == "test"].copy()
    if len(test_df) == 0:
        raise ValueError("No rows with split=='test' found in split.csv")

    spectrum_cols = _extract_spectrum_columns(test_df)

    src_txt = config.get("src_txt")
    src_raw_txt = config.get("src_raw_txt")

    src_rows: Optional[List[SpectrumRow]] = load_spectrum_txt(src_txt) if src_txt else None
    src_raw_rows: Optional[List[SpectrumRow]] = load_spectrum_txt(src_raw_txt) if src_raw_txt else None

    tokenizer = Tokenizer().load_vocab(config["vocab_path"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model(config, tokenizer, device)
    generator = SpecToStrucGenerator(model=model, tokenizer=tokenizer, device=device)

    reward_mode = str(config.get("reward_mode", "chem")).lower().strip()
    phase_name = str(config.get("phase", "gas")).lower().strip()
    phase_feature = None if phase_name == "all" else PHASE_TO_FEATURE.get(phase_name)

    target_ir_len = int(config.get("target_ir_len", 1800))

    chemprop_model = config.get("chemprop_model")
    if reward_mode == "chem":
        if not chemprop_model:
            raise ValueError("chemprop_model is required when reward_mode=chem")
        reward_evaluator: Any = ChemPropSIDReward(
            chemprop_model_path=chemprop_model,
            device=("cuda" if torch.cuda.is_available() else "cpu"),
            phase=phase_name,
            use_gaussian_smoothing=bool(config.get("use_gaussian_smoothing", False)),
            gaussian_sigma=float(config.get("gaussian_sigma", 1.0)),
            target_ir_len=target_ir_len,
        )
    else:
        reward_evaluator = FormulaConstraintReward()

    n_best = int(config.get("n_best", 10))
    output_dir_value = config.get("output_dir")
    if not output_dir_value:
        working_dir = config.get("working_dir")
        job_name = config.get("job_name")
        if not working_dir or not job_name:
            raise ValueError("Set output_dir or provide working_dir and job_name.")
        output_dir_value = str(Path(working_dir) / str(job_name) / "mcts")

    output_dir = Path(output_dir_value)
    output_dir.mkdir(parents=True, exist_ok=True)
    trees_dir = output_dir / "trees"
    trees_dir.mkdir(parents=True, exist_ok=True)

    initial_path = output_dir / "initial_predictions.txt"
    refined_path = output_dir / "refined_results.txt"
    tgt_out_path = output_dir / "targets_from_splitcsv.txt"
    stats_path = output_dir / "exploration_stats.csv"
    metrics_path = output_dir / "metrics.json"

    with stats_path.open("w", encoding="utf-8") as sf:
        sf.write("sample_id,formula,early_stop,n_new_in_top10,n_from_root\n")

    num_test = len(test_df)
    if src_rows is not None and len(src_rows) < num_test:
        raise ValueError(f"src_txt rows ({len(src_rows)}) < test size ({num_test}).")
    if src_raw_rows is not None and len(src_raw_rows) < num_test:
        raise ValueError(f"src_raw_txt rows ({len(src_raw_rows)}) < test size ({num_test}).")

    formula_column = config.get("formula_column", "molecular_formula")
    raw_ir_column = config.get("raw_ir_column", None)

    grouped_predictions: List[List[str]] = []
    grouped_targets: List[str] = []

    with (
        initial_path.open("w", encoding="utf-8") as init_f,
        refined_path.open("w", encoding="utf-8") as ref_f,
        tgt_out_path.open("w", encoding="utf-8") as tgt_f,
    ):
        for idx, (_, row) in enumerate(test_df.iterrows()):
            spectrum_values = [float(row[c]) for c in spectrum_cols]
            target_smiles = str(row["smiles"])

            initial_smiles = generator.generate_initial(
                spectrum_values=spectrum_values,
                target_smiles=target_smiles,
                n_best=n_best,
                max_len=int(config.get("decode_max_len", 23)),
            )

            if len(initial_smiles) < n_best:
                initial_smiles.extend(["INVALID"] * (n_best - len(initial_smiles)))
            initial_smiles = initial_smiles[:n_best]

            for smi in initial_smiles:
                init_f.write(f"{smi}\n")

            formula_from_row = None
            if formula_column and formula_column in row.index and pd.notna(row[formula_column]):
                formula_from_row = str(row[formula_column])
            formula_from_src = src_rows[idx].formula if src_rows is not None else None
            formula = formula_from_row or formula_from_src

            raw_ir: List[float] = []
            if reward_mode == "chem":
                if src_raw_rows is not None:
                    raw_ir = src_raw_rows[idx].values
                elif raw_ir_column and raw_ir_column in row.index:
                    raw_ir = _parse_numeric_sequence(row[raw_ir_column])
                else:
                    raw_ir = [float(x) for x in spectrum_values]

                if len(raw_ir) != target_ir_len:
                    raise ValueError(
                        f"raw IR length is {len(raw_ir)}, expected {target_ir_len}. "
                        "Provide src_raw_txt or adjust target_ir_len/raw_ir_column."
                    )

            class _PerSampleEvaluator:
                def __init__(
                    self,
                    base_eval: Any,
                    reward_mode_local: str,
                    target_ir_local: List[float],
                    formula_local: Optional[str],
                    default_features: Optional[List[float]],
                ):
                    self._base = base_eval
                    self._reward_mode = reward_mode_local
                    self._target_ir = target_ir_local
                    self._formula = formula_local
                    self._default_features = default_features

                def calculate_reward(self, smiles: str, **kwargs) -> float:
                    if self._reward_mode == "nochem":
                        return self._base.calculate_reward_nochem(smiles=smiles, formula=self._formula)

                    eval_features = kwargs.get("features", self._default_features)
                    return self._base.calculate_reward(
                        smiles=smiles,
                        target_ir=self._target_ir,
                        features=eval_features,
                    )

            evaluator = _PerSampleEvaluator(
                base_eval=reward_evaluator,
                reward_mode_local=reward_mode,
                target_ir_local=raw_ir,
                formula_local=formula,
                default_features=phase_feature,
            )

            # In nochem mode, formula matching is already handled inside
            # calculate_reward_nochem, so do not apply an extra formula penalty.
            formula_penalty_weight = 0.0 if reward_mode == "nochem" else float(
                config.get("formula_penalty_weight", 0.25)
            )

            context = generator.encode_spectrum(spectrum_values)
            root = Node("[ROOT]", is_root=True)

            engine = BaseModelMCTSEngine(
                generator=generator,
                evaluator=evaluator,
                root_node=root,
                memory=context,
                src_mask=None,
                formula=formula,
                formula_penalty_weight=formula_penalty_weight,
                max_iterations=int(config.get("mcts_iterations", 50)),
                reward_threshold=float(config.get("reward_threshold", 0.85)),
                C_param=float(config.get("mcts_c", 1.5)),
                num_samples=int(config.get("sample_tokens", 2)),
                num_pos=int(config.get("num_pos", 1)),
                temperature=float(config.get("temperature", 1.0)),
                position_penalty_weight=float(config.get("position_penalty_weight", 0.4)),
                max_sampling_attempts=int(config.get("max_sampling_attempts", 3)),
                decode_max_len=int(config.get("decode_max_len", 23)),
                decode_max_extra_tokens=int(config.get("decode_max_extra_tokens", 24)),
            )

            for smi in initial_smiles:
                smi_tokenized = str(smi).strip()
                smi_canonical = _normalize_smiles_text(smi_tokenized)
                if not smi_canonical:
                    continue
                child = Node(smi_canonical, parent=root, smiles_tokenized=smi_tokenized)
                child.features = phase_feature
                root.add_child(child)
                engine._evaluate(child)
                engine._backpropagate(child)

            early_stopped = engine.run()

            safe_formula = _safe_filename(formula if formula else "no_formula")
            tree_path = trees_dir / f"tree_{idx + 1:04d}_{safe_formula}.txt"
            save_tree_info(root, str(tree_path))

            top_nodes = get_top_nodes(
                root=root,
                n=n_best,
                mmr_lambda=float(config.get("mmr_lambda", 0.7)),
                similarity_dedup_threshold=float(config.get("similarity_dedup_threshold", 0.9)),
                formula=formula,
            )

            results = fixed_quota_mix_results(
                refined_nodes=top_nodes,
                initial_smiles=initial_smiles,
                n_best=n_best,
                refined_quota=int(config.get("refined_quota", 7)),
            )
            while len(results) < n_best:
                results.append("INVALID")

            for smi in results[:n_best]:
                ref_f.write(f"{smi}\n")

            tgt_f.write(target_smiles + "\n")

            init_f.flush()
            ref_f.flush()
            tgt_f.flush()

            grouped_predictions.append(results[:n_best])
            grouped_targets.append(target_smiles)

            canonical_initial = {_normalize_smiles_text(s) for s in initial_smiles}
            n_from_root = sum(1 for smi in results if _normalize_smiles_text(smi) in canonical_initial)
            n_new_in_top10 = len(results) - n_from_root
            with stats_path.open("a", encoding="utf-8") as sf:
                sf.write(f"{idx + 1},{safe_formula},{early_stopped},{n_new_in_top10},{n_from_root}\n")

    metrics = _calc_sampling_metrics(grouped_predictions, grouped_targets, n_best=n_best)
    hit_metrics = _calc_smiles_scaffold_topk_metrics(grouped_predictions, grouped_targets, top_ks=(1, 5, 10))
    metrics.update(hit_metrics)

    with metrics_path.open("w", encoding="utf-8") as mf:
        json.dump(metrics, mf, indent=2)

    summary = {
        "output_dir": str(output_dir),
        "initial_predictions": str(initial_path),
        "refined_predictions": str(refined_path),
        "targets": str(tgt_out_path),
        "stats": str(stats_path),
        "metrics": str(metrics_path),
        "num_samples": len(grouped_targets),
    }
    return summary
