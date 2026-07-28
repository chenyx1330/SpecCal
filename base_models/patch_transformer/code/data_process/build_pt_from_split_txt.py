import argparse
from pathlib import Path
import sys
from typing import List, Optional, Sequence, Tuple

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


TARGET_X = np.arange(400, 3982, 2, dtype=float)  # 1791 points


def load_nonempty_lines(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def parse_tgt_line(line: str, line_no: int) -> str:
    tokens = line.strip().split()
    if not tokens:
        raise ValueError(f"Line {line_no}: empty smiles")
    return "".join(tokens)


def parse_src_line(line: str, line_no: int) -> Tuple[str, np.ndarray]:
    if "|" not in line:
        raise ValueError(f"Line {line_no}: src must contain 'formula | ir_spec'")

    formula_part, spec_part = line.split("|", 1)
    formula_tokens = formula_part.strip().split()
    if not formula_tokens:
        raise ValueError(f"Line {line_no}: empty formula in src")

    # Input format uses tokenized formula (e.g., "C 6 H 6"); convert to "C6H6".
    formula = "".join(formula_tokens)

    spec_text = spec_part.strip()
    if not spec_text:
        raise ValueError(f"Line {line_no}: empty ir_spec in src")

    spec_text = spec_text.strip("[]")
    spec_text = spec_text.replace(",", " ")
    values = np.fromstring(spec_text, sep=" ", dtype=float)
    if values.size < 2:
        raise ValueError(f"Line {line_no}: invalid ir_spec values")

    return formula, values


def canonicalize_smiles(smiles: str) -> Optional[str]:
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        return None
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def resample_to_1791(values: np.ndarray) -> np.ndarray:
    """Resample common raw grids to 1791 points on 400..3980 step-2."""
    if values.size == TARGET_X.size:
        return values

    # Common source grids in IR datasets.
    if values.size == 1800:
        src_x = np.arange(400, 4000, 2, dtype=float)      # 400..3998
    elif values.size == 1801:
        src_x = np.arange(400, 4002, 2, dtype=float)      # 400..4000
    elif values.size == 3600:
        src_x = np.arange(400, 4000, 1, dtype=float)      # 400..3999
    elif values.size == 3601:
        src_x = np.arange(400, 4001, 1, dtype=float)      # 400..4000
    else:
        # Fallback: treat as uniformly sampled in [400, 3980].
        src_x = np.linspace(TARGET_X[0], TARGET_X[-1], num=values.size, dtype=float)

    return np.interp(TARGET_X, src_x, values)


def normalize_spectrum_values(spec) -> np.ndarray:
    arr = np.asarray(spec, dtype=float).reshape(-1)
    if arr.size < 2:
        raise ValueError(f"Spectrum length must be >= 2, got {arr.size}")
    if not np.isfinite(arr).all():
        raise ValueError("Spectrum contains NaN/Inf")
    return arr


def build_dataframe_from_src_tgt(
    src_lines: Sequence[str],
    tgt_lines: Sequence[str],
    split_name: str,
    show_progress: bool = True,
) -> pd.DataFrame:
    if len(src_lines) != len(tgt_lines):
        raise ValueError(
            f"[{split_name}] src/tgt line count mismatch: {len(src_lines)} vs {len(tgt_lines)}"
        )

    formulas: List[str] = []
    smiles: List[str] = []
    spectra: List[np.ndarray] = []

    iterator = enumerate(zip(src_lines, tgt_lines), start=1)
    if show_progress:
        iterator = enumerate(
            tqdm(zip(src_lines, tgt_lines), total=len(tgt_lines), desc=f"Parsing {split_name}", unit="pair"),
            start=1,
        )

    for i, (src_line, tgt_line) in iterator:
        formula, raw_spec = parse_src_line(src_line, i)

        smi = parse_tgt_line(tgt_line, i)
        can = canonicalize_smiles(smi)
        if can is None:
            raise ValueError(f"[{split_name}] line {i}: invalid smiles in tgt")

        spec_values = normalize_spectrum_values(raw_spec)
        spec_1791 = resample_to_1791(spec_values)
        if spec_1791.size != TARGET_X.size:
            raise ValueError(
                f"[{split_name}] line {i}: resampled ir_spec length is {spec_1791.size}, expected {TARGET_X.size}"
            )

        formulas.append(formula)
        smiles.append(can)
        spectra.append(spec_1791)

    return pd.DataFrame({"formula": formulas, "smiles": smiles, "spectra": spectra})


def build_and_save_dataset(
    df: pd.DataFrame,
    smiles_vocab,
    formula_vocab,
    spec_len: int,
    out_path: Path,
) -> None:
    print(f"Building dataset object -> {out_path.name}")
    dataset = generateDataset(
        data=df,
        smiles_vocab=smiles_vocab,
        spec_len=spec_len,
        formula=True,
        formula_vocab=formula_vocab,
        aug_mode=None,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving -> {out_path}")
    torch.save(dataset, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build train/val/test PT datasets from paired src/tgt txt files. "
            "src format: '{formula} | {ir_spec}', tgt format: tokenized smiles."
        )
    )
    parser.add_argument("--src-train", default='../../../data/my_fine_tune_data/NIST_data/src-train.txt', help="Path to src-train.txt")
    parser.add_argument("--src-val", default='../../../data/my_fine_tune_data/NIST_data/src-val.txt', help="Path to src-val.txt")
    parser.add_argument("--src-test", default='../../../data/my_fine_tune_data/NIST_data/src-test.txt', help="Path to src-test.txt")
    parser.add_argument("--tgt-train", default='../../../data/my_fine_tune_data/NIST_data/tgt-train.txt')
    parser.add_argument("--tgt-val", default='../../../data/my_fine_tune_data/NIST_data/tgt-val.txt')
    parser.add_argument("--tgt-test", default='../../../data/my_fine_tune_data/NIST_data/tgt-test.txt')
    parser.add_argument("--vocab-formula", default='../run/exp1/vocab/vocab_formula.pt', help="Path to vocab_formula.pt")
    parser.add_argument("--vocab-smiles", default='../run/exp1/vocab/vocab_smiles.pt', help="Path to vocab_smiles.pt")
    parser.add_argument("--spec-len", type=int, default=3200, help="Target model spectrum length")
    parser.add_argument("--out-dir", default='../data/NIST_data', help="Output directory for train_set.pt/val_set.pt/test_set.pt")
    parser.add_argument(
        "--save-test-val-alias",
        action="store_true",
        help="Also save test split as test_val.pt (alias of test_set.pt)",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars",
    )
    args = parser.parse_args()

    show_progress = not args.no_progress

    print("Loading tgt split files...")
    src_train_lines = load_nonempty_lines(Path(args.src_train))
    src_val_lines = load_nonempty_lines(Path(args.src_val))
    src_test_lines = load_nonempty_lines(Path(args.src_test))

    tgt_train_lines = load_nonempty_lines(Path(args.tgt_train))
    tgt_val_lines = load_nonempty_lines(Path(args.tgt_val))
    tgt_test_lines = load_nonempty_lines(Path(args.tgt_test))

    print("Building train split dataframe...")
    train_df = build_dataframe_from_src_tgt(src_train_lines, tgt_train_lines, "train", show_progress=show_progress)
    print("Building val split dataframe...")
    val_df = build_dataframe_from_src_tgt(src_val_lines, tgt_val_lines, "val", show_progress=show_progress)
    print("Building test split dataframe...")
    test_df = build_dataframe_from_src_tgt(src_test_lines, tgt_test_lines, "test", show_progress=show_progress)

    formula_vocab = torch.load(args.vocab_formula, map_location="cpu")
    smiles_vocab = torch.load(args.vocab_smiles, map_location="cpu")

    out_dir = Path(args.out_dir)
    train_path = out_dir / "train_set.pt"
    val_path = out_dir / "val_set.pt"
    test_path = out_dir / "test_set.pt"

    build_and_save_dataset(train_df, smiles_vocab, formula_vocab, args.spec_len, train_path)
    build_and_save_dataset(val_df, smiles_vocab, formula_vocab, args.spec_len, val_path)
    build_and_save_dataset(test_df, smiles_vocab, formula_vocab, args.spec_len, test_path)

    if args.save_test_val_alias:
        test_val_path = out_dir / "test_val.pt"
        torch.save(torch.load(test_path, map_location="cpu"), test_val_path)
        print(f"Saved alias: {test_val_path}")

    print("Done.")
    print(f"Train items: {len(train_df)} -> {train_path}")
    print(f"Val items:   {len(val_df)} -> {val_path}")
    print(f"Test items:  {len(test_df)} -> {test_path}")


if __name__ == "__main__":
    main()
