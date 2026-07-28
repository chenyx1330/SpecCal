from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
import tqdm.auto as tqdm

SRC_WN_MIN = 400.0
SRC_WN_MAX = 3982.0
DST_POINTS = 2000


def canonicalize_smiles(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def resample_ir_spectrum(ir_values: np.ndarray, target_points: int = DST_POINTS) -> np.ndarray:
    arr = np.asarray(ir_values, dtype=np.float32).reshape(-1)
    if arr.size < 2:
        raise ValueError(f"IR spectrum has too few points: {arr.size}")

    src_axis = np.linspace(SRC_WN_MIN, SRC_WN_MAX, num=arr.size, dtype=np.float64)
    dst_axis = np.linspace(SRC_WN_MIN, SRC_WN_MAX, num=target_points, dtype=np.float64)
    out = np.interp(dst_axis, src_axis, arr.astype(np.float64)).astype(np.float32)
    return out


def load_ir_data_pickle(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(f"Missing IR data pickle: {data_path}")

    ir_df = pd.read_pickle(data_path)
    ir_df = ir_df.rename(columns={"formula": "molecular_formula", "spectra": "ir_spectra"})

    required_cols = {"molecular_formula", "smiles", "ir_spectra"}
    missing_cols = required_cols.difference(ir_df.columns)
    if missing_cols:
        raise ValueError(
            f"{data_path} missing required columns: {sorted(missing_cols)}; "
            f"available: {sorted(ir_df.columns)}"
        )

    ir_df = ir_df[["molecular_formula", "smiles", "ir_spectra"]].copy()
    ir_df["ir_spectra"] = ir_df["ir_spectra"].map(lambda spec: np.asarray(spec, dtype=np.float32))
    return ir_df


def load_reference_data(ir_data_pkl: Path) -> pd.DataFrame:
    all_ir_data = load_ir_data_pickle(ir_data_pkl)
    all_ir_data["smiles_key"] = all_ir_data["smiles"].map(canonicalize_smiles)
    all_ir_data = all_ir_data.dropna(subset=["smiles_key"]).copy()
    all_ir_data = all_ir_data.drop_duplicates(subset=["smiles_key"], keep="first").copy()
    return all_ir_data[["molecular_formula", "smiles_key", "ir_spectra"]]


def load_tgt_file(path: Path) -> Tuple[List[str], int]:
    keys: List[str] = []
    invalid = 0

    with path.open("r", encoding="utf-8") as f:
        total_lines = sum(1 for _ in f)

    with path.open("r", encoding="utf-8") as f:
        for raw in tqdm.tqdm(f, total=total_lines, desc=f"Parsing {path.name}", unit="line"):
            line = raw.strip()
            if not line:
                continue

            clean = line.replace(" ", "")
            key = canonicalize_smiles(clean)
            if key is None:
                invalid += 1
                continue
            keys.append(key)

    return keys, invalid


def build_split_rows(
    split_name: str,
    tgt_path: Path,
    smiles_lookup: Dict[str, Dict[str, object]],
    strict: bool,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    keys, invalid_count = load_tgt_file(tgt_path)
    rows: List[Dict[str, object]] = []
    missing: List[str] = []

    for key in tqdm.tqdm(keys, desc=f"Matching {split_name}", unit="sample"):
        sample = smiles_lookup.get(key)
        if sample is None:
            missing.append(key)
            continue

        resampled = resample_ir_spectrum(np.asarray(sample["ir_spectra"], dtype=np.float32), DST_POINTS)
        row: Dict[str, object] = {
            "split": split_name,
            "smiles": key,
            "molecular_formula": sample["molecular_formula"],
        }
        row.update({f"spectrum_{i}": float(v) for i, v in enumerate(resampled.tolist())})
        rows.append(row)

    if strict and missing:
        raise ValueError(
            f"{split_name}: {len(missing)} SMILES from {tgt_path} not found in ir_data.pkl. "
            "Run with --no-strict to skip missing samples."
        )

    report = {
        "split": split_name,
        "tgt_path": str(tgt_path),
        "total_valid_tgt": len(keys),
        "invalid_tgt_smiles": invalid_count,
        "matched_samples": len(rows),
        "missing_samples": len(missing),
        "missing_examples": missing[:20],
    }
    return rows, report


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
            "Build CoCa split.csv and vocab.json from ir_data.pkl and target split files. "
            "IR is resampled to 2000 points in wavenumber range [400, 3982]."
        )
    )
    parser.add_argument(
        "--ir_data_pkl",
        default="../../data/ir_data.pkl",
        type=Path,
        help="Path to ir_data.pkl",
    )
    parser.add_argument(
        "--tgt_train",
        default="../../data/my_pretrain_data/data/tgt-train.txt",
        type=Path,
        help="Path to tgt-train.txt",
    )
    parser.add_argument(
        "--tgt_val",
        default="../../data/my_pretrain_data/data/tgt-val.txt",
        type=Path,
        help="Path to tgt-val.txt",
    )
    parser.add_argument(
        "--tgt_test",
        default="../../data/my_pretrain_data/test_data/tgt-test.txt",
        type=Path,
        help="Path to tgt-test.txt",
    )
    parser.add_argument(
        "--output_dir",
        default="./data",
        type=Path,
        help="Output directory for split.csv, vocab.json and build_report.json",
    )
    parser.add_argument(
        "--strict",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail when tgt SMILES is missing in ir_data.pkl",
    )
    parser.add_argument(
        "--vocab_from",
        choices=["train", "all"],
        default="train",
        help="Build vocab from train split only or all splits",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    reference_df = load_reference_data(args.ir_data_pkl)
    smiles_lookup: Dict[str, Dict[str, object]] = {}
    for row in tqdm.tqdm(
        reference_df.itertuples(index=False),
        total=len(reference_df),
        desc="Building SMILES lookup",
        unit="sample",
    ):
        smiles_lookup[row.smiles_key] = {
            "molecular_formula": row.molecular_formula,
            "ir_spectra": row.ir_spectra,
        }

    train_rows, train_report = build_split_rows("train", args.tgt_train, smiles_lookup, args.strict)
    val_rows, val_report = build_split_rows("val", args.tgt_val, smiles_lookup, args.strict)
    test_rows, test_report = build_split_rows("test", args.tgt_test, smiles_lookup, args.strict)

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
        "reference_pool_size": int(len(reference_df)),
        "strict": args.strict,
        "wavenumber_range": [SRC_WN_MIN, SRC_WN_MAX],
        "resampled_points": DST_POINTS,
        "vocab_from": args.vocab_from,
        "outputs": {
            "split_csv": str(split_path),
            "vocab_json": str(vocab_path),
        },
        "reports": [train_report, val_report, test_report],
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
