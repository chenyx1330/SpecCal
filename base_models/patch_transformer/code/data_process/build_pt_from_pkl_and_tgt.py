import argparse
from collections import defaultdict
from pathlib import Path
import sys
from typing import DefaultDict, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from tqdm import tqdm

# Make project-local modules importable regardless of current working directory.
CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from utils.DatasetDataLoader import generateDataset


def load_nonempty_lines(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def parse_tgt_line(line: str, line_no: int) -> str:
    tokens = line.strip().split()
    if not tokens:
        raise ValueError(f"Line {line_no}: empty smiles")
    return "".join(tokens)


def canonicalize_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return Chem.MolToSmiles(mol)


def normalize_formula(formula: str) -> str:
    # Keep downstream behavior stable for tokenized/untokenized formula text.
    return "".join(str(formula).split())


def normalize_spectrum(spec, row_idx: int) -> np.ndarray:
    arr = np.asarray(spec, dtype=float).reshape(-1)
    if arr.size < 2:
        raise ValueError(f"Row {row_idx}: spectrum length must be >= 2")
    if not np.isfinite(arr).all():
        raise ValueError(f"Row {row_idx}: spectrum contains NaN/Inf")
    return arr


def load_pkl_dataframe(pkl_path: Path) -> pd.DataFrame:
    obj = pd.read_pickle(pkl_path)

    if isinstance(obj, pd.DataFrame):
        df = obj.copy()
    elif isinstance(obj, list) and obj and isinstance(obj[0], dict):
        df = pd.DataFrame(obj)
    else:
        raise ValueError("Unsupported pkl content: expected pandas DataFrame or list[dict]")

    required = {"formula", "smiles", "spectra"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"PKL missing required columns: {sorted(missing)}")

    return df[["formula", "smiles", "spectra"]].copy()


def build_smiles_index_queue(df: pd.DataFrame) -> Tuple[Dict[str, List[int]], Dict[str, int]]:
    queues: DefaultDict[str, List[int]] = defaultdict(list)
    dropped_invalid_smiles = 0

    for i, smi in enumerate(df["smiles"].tolist()):
        text = "".join(str(smi).split())
        try:
            can = canonicalize_smiles(text)
        except ValueError:
            dropped_invalid_smiles += 1
            continue
        queues[can].append(i)

    return dict(queues), {"dropped_invalid_smiles": dropped_invalid_smiles}


def match_indices_by_tgt(
    tgt_lines: Sequence[str],
    queues: Dict[str, List[int]],
    split_name: str,
) -> Tuple[List[int], Dict[str, int]]:
    matched_indices: List[int] = []
    invalid_tgt_smiles = 0
    missing_in_pkl = 0

    for line_no, line in enumerate(tgt_lines, start=1):
        tgt_smi = parse_tgt_line(line, line_no)
        try:
            can = canonicalize_smiles(tgt_smi)
        except ValueError:
            invalid_tgt_smiles += 1
            continue

        queue = queues.get(can)
        if queue:
            matched_indices.append(queue.pop(0))
        else:
            missing_in_pkl += 1

    stats = {
        "split": split_name,
        "tgt_total": len(tgt_lines),
        "matched": len(matched_indices),
        "invalid_tgt_smiles": invalid_tgt_smiles,
        "missing_in_pkl": missing_in_pkl,
    }
    return matched_indices, stats


def build_split_dataframe(df: pd.DataFrame, indices: Sequence[int], split_name: str) -> pd.DataFrame:
    rows = []
    for idx in tqdm(indices, desc=f"Preparing {split_name}", unit="row"):
        row = df.iloc[idx]
        rows.append(
            {
                "formula": normalize_formula(row["formula"]),
                "smiles": canonicalize_smiles("".join(str(row["smiles"]).split())),
                "spectra": normalize_spectrum(row["spectra"], idx),
            }
        )
    return pd.DataFrame(rows, columns=["formula", "smiles", "spectra"])


def build_and_save_dataset(
    split_df: pd.DataFrame,
    smiles_vocab,
    formula_vocab,
    spec_len: int,
    out_path: Path,
) -> None:
    dataset = generateDataset(
        data=split_df,
        smiles_vocab=smiles_vocab,
        spec_len=spec_len,
        formula=True,
        formula_vocab=formula_vocab,
        aug_mode=None,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build train/val/test PT files from a PKL dataset using tgt split files as "
            "ordering/matching references."
        )
    )
    parser.add_argument("--input-pkl", default='../../../data/ir_data.pkl', help="Path to input data.pkl")
    parser.add_argument("--tgt-train", default='../../../data/my_pretrain_data_new/data/tgt-train.txt', help="Path to tgt-train.txt")
    parser.add_argument("--tgt-val", default='../../../data/my_pretrain_data_new/data/tgt-val.txt', help="Path to tgt-val.txt")
    parser.add_argument("--tgt-test", default='../../../data/my_pretrain_data_new/data/tgt-test-real.txt', help="Path to tgt-test.txt")
    parser.add_argument("--vocab-formula", default='../data/vocab/vocab_formula.pt', help="Path to vocab_formula.pt")
    parser.add_argument("--vocab-smiles", default='../data/vocab/vocab_smiles.pt', help="Path to vocab_smiles.pt")
    parser.add_argument("--spec-len", type=int, default=3200, help="Model spectrum length")
    parser.add_argument("--out-dir", default='../data/pretrain_data_new', help="Output dir for train_set.pt/val_set.pt/test_set.pt")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require every tgt line to be matched from pkl for each split",
    )
    args = parser.parse_args()

    pkl_path = Path(args.input_pkl)
    tgt_train_path = Path(args.tgt_train)
    tgt_val_path = Path(args.tgt_val)
    tgt_test_path = Path(args.tgt_test)
    out_dir = Path(args.out_dir)

    print("Loading pkl dataframe...")
    base_df = load_pkl_dataframe(pkl_path)

    print("Building canonical smiles index queues...")
    queues, queue_stats = build_smiles_index_queue(base_df)

    print("Loading tgt split files...")
    tgt_train_lines = load_nonempty_lines(tgt_train_path)
    tgt_val_lines = load_nonempty_lines(tgt_val_path)
    tgt_test_lines = load_nonempty_lines(tgt_test_path)

    print("Matching train split...")
    train_indices, train_stats = match_indices_by_tgt(tgt_train_lines, queues, "train")
    print("Matching val split...")
    val_indices, val_stats = match_indices_by_tgt(tgt_val_lines, queues, "val")
    print("Matching test split...")
    test_indices, test_stats = match_indices_by_tgt(tgt_test_lines, queues, "test")

    for stats in (train_stats, val_stats, test_stats):
        if args.strict and (stats["invalid_tgt_smiles"] > 0 or stats["missing_in_pkl"] > 0):
            raise ValueError(
                f"[{stats['split']}] strict mode failed: "
                f"invalid_tgt_smiles={stats['invalid_tgt_smiles']}, missing_in_pkl={stats['missing_in_pkl']}"
            )

    print("Preparing split dataframes from matched rows...")
    train_df = build_split_dataframe(base_df, train_indices, "train")
    val_df = build_split_dataframe(base_df, val_indices, "val")
    test_df = build_split_dataframe(base_df, test_indices, "test")

    print("Loading vocab files...")
    formula_vocab = torch.load(args.vocab_formula, map_location="cpu")
    smiles_vocab = torch.load(args.vocab_smiles, map_location="cpu")

    train_out = out_dir / "train_set.pt"
    val_out = out_dir / "val_set.pt"
    test_out = out_dir / "test_set.pt"

    print("Building and saving PT datasets...")
    build_and_save_dataset(train_df, smiles_vocab, formula_vocab, args.spec_len, train_out)
    build_and_save_dataset(val_df, smiles_vocab, formula_vocab, args.spec_len, val_out)
    build_and_save_dataset(test_df, smiles_vocab, formula_vocab, args.spec_len, test_out)

    print("Done.")
    print(f"Input pkl rows: {len(base_df)}")
    print(f"Queue stats: {queue_stats}")
    print(f"Train: matched {len(train_df)} / tgt {len(tgt_train_lines)} -> {train_out}")
    print(f"Val:   matched {len(val_df)} / tgt {len(tgt_val_lines)} -> {val_out}")
    print(f"Test:  matched {len(test_df)} / tgt {len(tgt_test_lines)} -> {test_out}")


if __name__ == "__main__":
    main()
