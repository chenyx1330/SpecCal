from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
import tqdm.auto as tqdm


# gas-src 原始波数范围
SRC_WN_MIN = 400.0
SRC_WN_MAX = 4000.0

# CoCa target range and point count
DST_WN_MIN = 400.0
DST_WN_MAX = 3982.0
DST_POINTS = 2000


def canonicalize_smiles(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def _clean_tokenized_text(text: str) -> str:
    return "".join(text.strip().split())


def _count_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def load_tokenized_tgt(path: Path) -> Tuple[List[str], int]:
    keys: List[str] = []
    invalid = 0
    total = _count_lines(path)

    with path.open("r", encoding="utf-8") as f:
        for raw in tqdm.tqdm(f, total=total, desc=f"Parsing {path.name}", unit="line"):
            line = raw.strip()
            if not line:
                continue

            smiles = _clean_tokenized_text(line)
            key = canonicalize_smiles(smiles)
            if key is None:
                invalid += 1
                continue

            keys.append(key)

    return keys, invalid


def load_gas_tgt_index(gas_tgt_path: Path) -> Tuple[Dict[str, int], Dict[str, int]]:
    smiles_to_idx: Dict[str, int] = {}
    stats = {
        "total_lines": 0,
        "empty_lines": 0,
        "invalid_smiles": 0,
        "duplicate_smiles": 0,
    }

    total = _count_lines(gas_tgt_path)
    with gas_tgt_path.open("r", encoding="utf-8") as f:
        for idx, raw in enumerate(tqdm.tqdm(f, total=total, desc="Indexing gas-tgt", unit="line")):
            stats["total_lines"] += 1
            line = raw.strip()
            if not line:
                stats["empty_lines"] += 1
                continue

            smiles = _clean_tokenized_text(line)
            key = canonicalize_smiles(smiles)
            if key is None:
                stats["invalid_smiles"] += 1
                continue

            if key in smiles_to_idx:
                stats["duplicate_smiles"] += 1
                continue

            smiles_to_idx[key] = idx

    return smiles_to_idx, stats


def resolve_indices(
    split_name: str,
    keys: List[str],
    smiles_to_idx: Dict[str, int],
    strict: bool,
) -> Tuple[List[Tuple[str, int]], Dict[str, object]]:
    matched: List[Tuple[str, int]] = []
    missing: List[str] = []

    for key in tqdm.tqdm(keys, desc=f"Matching {split_name}", unit="sample"):
        idx = smiles_to_idx.get(key)
        if idx is None:
            missing.append(key)
            continue
        matched.append((key, idx))

    if strict and missing:
        raise ValueError(
            f"{split_name}: {len(missing)} SMILES not found in gas-tgt. "
            "Run with --no-strict to skip missing rows."
        )

    report: Dict[str, object] = {
        "split": split_name,
        "total_valid_tgt": len(keys),
        "matched_samples": len(matched),
        "missing_samples": len(missing),
        "missing_examples": missing[:20],
    }
    return matched, report


def parse_gas_src_line(raw_line: str, line_idx: int) -> Tuple[str, np.ndarray]:
    line = raw_line.rstrip("\n")
    if "|" not in line:
        raise ValueError(f"gas-src line {line_idx + 1} missing '|' separator")

    left, right = line.split("|", 1)
    formula = _clean_tokenized_text(left)
    values_text = right.strip()

    if not values_text:
        raise ValueError(f"gas-src line {line_idx + 1} has empty IR segment")

    try:
        ir_values = np.asarray([float(x) for x in values_text.split()], dtype=np.float32)
    except ValueError as e:
        raise ValueError(f"gas-src line {line_idx + 1} has non-numeric IR value") from e

    if ir_values.size < 2:
        raise ValueError(f"gas-src line {line_idx + 1} has too few IR points: {ir_values.size}")

    return formula, ir_values


def resample_to_coca(ir_values: np.ndarray, target_points: int = DST_POINTS) -> np.ndarray:
    arr = np.asarray(ir_values, dtype=np.float32).reshape(-1)
    if arr.size < 2:
        raise ValueError(f"IR spectrum has too few points: {arr.size}")

    # 按你要求：把 gas-src 看作 400-4000 波段，再裁剪/插值到 400-3982 的 2000 点
    src_axis = np.linspace(SRC_WN_MIN, SRC_WN_MAX, num=arr.size, dtype=np.float64)
    dst_axis = np.linspace(DST_WN_MIN, DST_WN_MAX, num=target_points, dtype=np.float64)
    out = np.interp(dst_axis, src_axis, arr.astype(np.float64)).astype(np.float32)
    return out


def load_required_src_rows(
    gas_src_path: Path,
    required_indices: Set[int],
) -> Tuple[Dict[int, Tuple[str, np.ndarray]], Dict[str, float]]:
    selected: Dict[int, Tuple[str, np.ndarray]] = {}
    if not required_indices:
        return selected, {"min_src_points": 0.0, "max_src_points": 0.0, "avg_src_points": 0.0}

    max_required = max(required_indices)
    total = _count_lines(gas_src_path)

    src_lengths: List[int] = []

    with gas_src_path.open("r", encoding="utf-8") as f:
        for idx, raw in enumerate(tqdm.tqdm(f, total=total, desc="Reading gas-src", unit="line")):
            if idx > max_required and len(selected) == len(required_indices):
                break
            if idx not in required_indices:
                continue

            formula, raw_ir = parse_gas_src_line(raw, idx)
            src_lengths.append(int(raw_ir.size))
            resampled_ir = resample_to_coca(raw_ir, DST_POINTS)
            selected[idx] = (formula, resampled_ir)

    missing_idx = sorted(required_indices.difference(selected.keys()))
    if missing_idx:
        raise ValueError(
            "gas-src has fewer rows than gas-tgt mapping needs. "
            f"Missing indices sample: {missing_idx[:20]}"
        )

    stats = {
        "min_src_points": float(np.min(src_lengths)) if src_lengths else 0.0,
        "max_src_points": float(np.max(src_lengths)) if src_lengths else 0.0,
        "avg_src_points": float(np.mean(src_lengths)) if src_lengths else 0.0,
    }
    return selected, stats


def build_split_rows(
    split_name: str,
    matched_pairs: List[Tuple[str, int]],
    src_rows: Dict[int, Tuple[str, np.ndarray]],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []

    for smiles_key, idx in tqdm.tqdm(matched_pairs, desc=f"Building {split_name}", unit="sample"):
        formula, ir_values = src_rows[idx]
        row: Dict[str, object] = {
            "split": split_name,
            "smiles": smiles_key,
            "molecular_formula": formula,
        }
        row.update({f"spectrum_{i}": float(v) for i, v in enumerate(ir_values.tolist())})
        rows.append(row)

    return rows


def build_vocab(smiles_list: List[str]) -> Dict[str, int]:
    vocab: Dict[str, int] = {"<s>": 0, "</s>": 1, "<pad>": 2, "<unk>": 3}
    idx = len(vocab)
    for smiles in smiles_list:
        for ch in smiles:
            if ch not in vocab:
                vocab[ch] = idx
                idx += 1
    return vocab


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build CoCa split.csv and vocab.json from gas source/target split files. "
            "Input IR is treated as [400, 4000], then resampled to 2000 points in [400, 3982]."
        )
    )
    parser.add_argument("--tgt_train", type=Path, default='../../data/my_fine_tune_data/NIST_data/tgt-train.txt', help="Path to tgt-train.txt")
    parser.add_argument("--tgt_val", type=Path, default='../../data/my_fine_tune_data/NIST_data/tgt-val.txt', help="Path to tgt-val.txt")
    parser.add_argument("--tgt_test", type=Path, default='../../data/my_fine_tune_data/NIST_data/tgt-test.txt', help="Path to tgt-test.txt")
    parser.add_argument("--gas_src", type=Path, default='../../data/my_fine_tune_data/NIST_data/raw_data/gas_src.txt', help="Path to gas src text file")
    parser.add_argument("--gas_tgt", type=Path, default='../../data/my_fine_tune_data/NIST_data/raw_data/gas_tgt.txt', help="Path to gas tgt text file")
    parser.add_argument("--output_dir", type=Path, default='./NIST_data', help="Output dir for split.csv/vocab.json/report")
    parser.add_argument(
        "--strict",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail when split SMILES is missing in gas-tgt",
    )
    parser.add_argument(
        "--vocab_from",
        choices=["train", "all"],
        default="train",
        help="Build vocab from train split only or all splits",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    smiles_to_idx, gas_tgt_stats = load_gas_tgt_index(args.gas_tgt)

    train_keys, train_invalid = load_tokenized_tgt(args.tgt_train)
    val_keys, val_invalid = load_tokenized_tgt(args.tgt_val)
    test_keys, test_invalid = load_tokenized_tgt(args.tgt_test)

    train_pairs, train_report = resolve_indices("train", train_keys, smiles_to_idx, args.strict)
    val_pairs, val_report = resolve_indices("val", val_keys, smiles_to_idx, args.strict)
    test_pairs, test_report = resolve_indices("test", test_keys, smiles_to_idx, args.strict)

    required_indices: Set[int] = set()
    required_indices.update(idx for _, idx in train_pairs)
    required_indices.update(idx for _, idx in val_pairs)
    required_indices.update(idx for _, idx in test_pairs)

    src_rows, src_length_stats = load_required_src_rows(args.gas_src, required_indices)

    train_rows = build_split_rows("train", train_pairs, src_rows)
    val_rows = build_split_rows("val", val_pairs, src_rows)
    test_rows = build_split_rows("test", test_pairs, src_rows)

    all_rows = train_rows + val_rows + test_rows
    split_df = pd.DataFrame(all_rows)

    split_path = args.output_dir / "split.csv"
    split_df.to_csv(split_path, index=False)

    if args.vocab_from == "train":
        vocab_smiles = [r["smiles"] for r in train_rows]
    else:
        vocab_smiles = [r["smiles"] for r in all_rows]

    vocab = build_vocab(vocab_smiles)
    vocab_path = args.output_dir / "vocab.json"
    with vocab_path.open("w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2, ensure_ascii=False)

    summary = {
        "strict": args.strict,
        "ir_transform": {
            "source_range": [SRC_WN_MIN, SRC_WN_MAX],
            "target_range": [DST_WN_MIN, DST_WN_MAX],
            "target_points": DST_POINTS,
        },
        "source_length_stats": src_length_stats,
        "vocab_from": args.vocab_from,
        "inputs": {
            "tgt_train": str(args.tgt_train),
            "tgt_val": str(args.tgt_val),
            "tgt_test": str(args.tgt_test),
            "gas_src": str(args.gas_src),
            "gas_tgt": str(args.gas_tgt),
        },
        "outputs": {
            "split_csv": str(split_path),
            "vocab_json": str(vocab_path),
        },
        "gas_tgt_stats": gas_tgt_stats,
        "reports": [
            {"invalid_tgt_smiles": train_invalid, **train_report},
            {"invalid_tgt_smiles": val_invalid, **val_report},
            {"invalid_tgt_smiles": test_invalid, **test_report},
        ],
    }

    report_path = args.output_dir / "build_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("Done.")
    print(f"split.csv: {split_path}")
    print(f"vocab.json: {vocab_path}")
    print(
        f"rows -> train: {len(train_rows)}, val: {len(val_rows)}, test: {len(test_rows)}, total: {len(all_rows)}"
    )
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
