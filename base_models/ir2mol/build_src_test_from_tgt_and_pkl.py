from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import interpolate


def split_formula(formula: str) -> str:
    segments = re.findall(r"[A-Z][a-z]*\d*", formula)
    formula_split = [a for segment in segments for a in re.split(r"(\d+)", segment)]
    formula_split = list(filter(None, formula_split))

    if "".join(formula_split) != formula:
        raise ValueError(
            f"Tokenised formula does not match original: {formula_split} {formula}"
        )
    return " ".join(formula_split)


def infer_orig_x(length: int) -> np.ndarray:
    if length == len(np.arange(400, 3982, 2)):
        return np.arange(400, 3982, 2)
    if length == len(np.arange(400, 4002, 2)):
        return np.arange(400, 4002, 2)
    return np.linspace(400, 3982, length)


def normalize_0_1(spectrum: np.ndarray) -> np.ndarray:
    max_val = float(np.max(spectrum))
    if max_val <= 0:
        return np.zeros_like(spectrum, dtype=np.float64)
    return spectrum.astype(np.float64) / max_val


def detokenize_tgt_smiles(tokenized: str) -> str:
    return "".join(tokenized.strip().split())


def build_lookup(
    df: pd.DataFrame,
    smiles_col: str,
    formula_col: str,
    spectra_col: str,
) -> Dict[str, Tuple[str, np.ndarray]]:
    lookup: Dict[str, Tuple[str, np.ndarray]] = {}
    for _, row in df.iterrows():
        smiles_raw = str(row[smiles_col]).strip()
        key = "".join(smiles_raw.split())

        formula = str(row[formula_col]).strip()
        spectrum = np.asarray(row[spectra_col], dtype=float).reshape(-1)

        if key not in lookup:
            lookup[key] = (formula, spectrum)
    return lookup


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build src_test.txt from tgt-test.txt and pkl by SMILES lookup; "
            "output format: '{formula} | {ir spec}' with 1800 points (400..3998, step=2), normalized to 0..1."
        )
    )
    parser.add_argument("--tgt_test", default='data/my_pretrain_data/test_data/tgt-test.txt', help="Path to tgt-test.txt (tokenized smiles)")
    parser.add_argument("--pkl_path", default='data/ir_data.pkl', help="Path to pkl file")
    parser.add_argument("--out_path", default='data/my_pretrain_data/test_data/src-test_raw1.txt', help="Output src_test.txt path")
    parser.add_argument("--smiles_col", default="smiles", help="SMILES column name in pkl")
    parser.add_argument("--formula_col", default="formula", help="Formula column name in pkl")
    parser.add_argument("--spectra_col", default="spectra", help="Spectrum column name in pkl")
    args = parser.parse_args()

    tgt_path = Path(args.tgt_test)
    pkl_path = Path(args.pkl_path)
    out_path = Path(args.out_path)

    df = pd.read_pickle(pkl_path)
    lookup = build_lookup(df, args.smiles_col, args.formula_col, args.spectra_col)

    target_x = np.arange(400, 4000, 2)  # 1800 points: 400 ... 3998

    out_path.parent.mkdir(parents=True, exist_ok=True)

    missing: List[str] = []
    written = 0

    with tgt_path.open("r", encoding="utf-8") as f_in, out_path.open("w", encoding="utf-8") as f_out:
        for line_no, line in enumerate(f_in, start=1):
            if not line.strip():
                continue

            tgt_smiles = detokenize_tgt_smiles(line)
            item = lookup.get(tgt_smiles)
            if item is None:
                missing.append(tgt_smiles)
                continue

            formula, spectrum_orig = item
            formula_tok = split_formula(formula)

            orig_x = infer_orig_x(len(spectrum_orig))
            intp = interpolate.interp1d(
                orig_x,
                spectrum_orig,
                kind="linear",
                bounds_error=False,
                fill_value="extrapolate",
            )
            spectrum_1800 = intp(target_x)
            spectrum_norm = normalize_0_1(np.asarray(spectrum_1800, dtype=np.float64))

            ir_text = " ".join(f"{v:.6f}" for v in spectrum_norm)
            f_out.write(f"{formula_tok} | {ir_text}\n")
            written += 1

    print(f"Done. wrote {written} lines to {out_path}")
    if missing:
        print(f"Warning: {len(missing)} smiles not found in pkl. First 10:")
        for smi in missing[:10]:
            print(f"  {smi}")


if __name__ == "__main__":
    main()
