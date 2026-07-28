from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np

IR_LEN = 3600

def to_text_number(x: float) -> str:
    return f"{float(x):.10g}"


def load_npy_array(path: Path) -> np.ndarray:
    arr = np.load(path, allow_pickle=True)
    if arr.ndim == 0:
        arr = np.asarray([arr.item()], dtype=object)
    return arr


def convert(
    formula_path: Path,
    ir_path: Path,
    smiles_path: Path,
    out_dir: Path,
) -> None:
    formula_all = load_npy_array(formula_path)
    ir_all = load_npy_array(ir_path)
    smiles_all = load_npy_array(smiles_path)

    n = len(formula_all)
    if len(ir_all) != n or len(smiles_all) != n:
        raise ValueError(
            f"Length mismatch: formula={len(formula_all)}, ir={len(ir_all)}, smiles={len(smiles_all)}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    src_file = out_dir / "src.txt"
    tgt_file = out_dir / "tgt.txt"

    with src_file.open("w", encoding="utf-8") as f_src, tgt_file.open("w", encoding="utf-8") as f_tgt:

        for i in range(n):
            formula_text = str(formula_all[i]).strip()
            spectrum = np.asarray(ir_all[i], dtype=np.float64).reshape(-1)
            if spectrum.size != IR_LEN:
                raise ValueError(
                    f"ir_norm[{i}] length={spectrum.size}, expected {IR_LEN}"
                )

            smiles_text = str(smiles_all[i]).strip()

            spec_text = " ".join(to_text_number(v) for v in spectrum.tolist())
            f_src.write(f"{formula_text} | {spec_text}\n")
            f_tgt.write(f"{smiles_text}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert formula/ir_norm/smiles npy files to src.txt and tgt.txt"
    )
    parser.add_argument("--formula_npy", default='data/my_fine_tune_data/NIST_data/raw_data/formula.npy', help="Path to formula.npy (N,)")
    parser.add_argument("--ir_npy", default='data/my_fine_tune_data/NIST_data/raw_data/ir_norm.npy', help="Path to ir_norm.npy (N, 3600)")
    parser.add_argument("--smiles_npy", default='data/my_fine_tune_data/NIST_data/raw_data/smiles.npy', help="Path to smiles.npy (N,)")
    parser.add_argument("--out_dir", default='data/my_fine_tune_data/NIST_data/raw_data', help="Output directory")
    args = parser.parse_args()

    convert(
        formula_path=Path(args.formula_npy),
        ir_path=Path(args.ir_npy),
        smiles_path=Path(args.smiles_npy),
        out_dir=Path(args.out_dir),
    )

    print(f"Done. Files saved to: {args.out_dir}")
