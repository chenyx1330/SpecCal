import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem


ALLOWED_ELEMENTS = {"H", "C", "N", "O", "S", "P", "F", "Cl", "Br", "I"}
HEAVY_ATOM_MIN = 6
HEAVY_ATOM_MAX = 13
TARGET_X = np.arange(400, 3982, 2, dtype=float)  # 400, 402, ..., 3980 (1791 points)


def parse_formula_counts(formula: str) -> Optional[Dict[str, int]]:
    token_pattern = re.compile(r"([A-Z][a-z]?)(\d*)")
    parts = token_pattern.findall(formula)
    if not parts:
        return None

    reconstructed = "".join(f"{elem}{count_text}" for elem, count_text in parts)
    if reconstructed != formula:
        return None

    counts: Dict[str, int] = {}
    for elem, count_text in parts:
        count = int(count_text) if count_text else 1
        counts[elem] = counts.get(elem, 0) + count
    return counts


def is_formula_allowed(formula: str) -> bool:
    counts = parse_formula_counts(formula)
    if counts is None:
        return False
    return all(elem in ALLOWED_ELEMENTS for elem in counts)


def is_heavy_atom_count_allowed(formula: str) -> bool:
    counts = parse_formula_counts(formula)
    if counts is None:
        return False
    heavy_atom_count = sum(count for elem, count in counts.items() if elem != "H")
    return HEAVY_ATOM_MIN <= heavy_atom_count <= HEAVY_ATOM_MAX


def has_formal_charge(mol: Chem.Mol) -> bool:
    return any(atom.GetFormalCharge() != 0 for atom in mol.GetAtoms())


def has_stereo(smiles: str, mol: Chem.Mol) -> bool:
    # Fast text-level checks first.
    if "@" in smiles or "/" in smiles or "\\" in smiles:
        return True

    # Explicit chiral tags / bond stereo in parsed molecule.
    for atom in mol.GetAtoms():
        if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            return True
    for bond in mol.GetBonds():
        if bond.GetStereo() != Chem.BondStereo.STEREONONE:
            return True
    return False


def parse_src_line(line: str, line_no: int) -> Tuple[str, str]:
    if "|" not in line:
        raise ValueError(f"Line {line_no}: missing '|' separator in src file")
    formula, spec = line.split("|", 1)
    formula = formula.strip()
    spec = spec.strip()
    if not formula:
        raise ValueError(f"Line {line_no}: empty formula")
    if not spec:
        raise ValueError(f"Line {line_no}: empty spectrum")
    return formula, spec


def parse_spectrum(spec_str: str, line_no: int) -> np.ndarray:
    try:
        values = np.asarray([float(x) for x in spec_str.split()], dtype=float)
    except ValueError as exc:
        raise ValueError(f"Line {line_no}: spectrum contains non-numeric value") from exc

    if values.size < 2:
        raise ValueError(f"Line {line_no}: spectrum length must be >= 2")
    if not np.isfinite(values).all():
        raise ValueError(f"Line {line_no}: spectrum contains NaN/Inf")
    return values


def resample_to_target(values: np.ndarray) -> np.ndarray:
    if values.size == TARGET_X.size:
        return values

    # Explicitly support common raw grids from text datasets.
    # 1800 points: 400..3998 (step 2)
    # 1801 points: 400..4000 (step 2)
    # 3600 points: 400..3999 (step 1)
    # 3601 points: 400..4000 (step 1)
    if values.size == 1800:
        print('1800 points detected, assuming grid 400..3998 with step 2')
        src_x = np.arange(400, 4000, 2, dtype=float)
    elif values.size == 1801:
        print('1801 points detected, assuming grid 400..4002 with step 2')
        src_x = np.arange(400, 4002, 2, dtype=float)
    elif values.size == 3600:
        print('3600 points detected, assuming grid 400..3999 with step 1')
        src_x = np.arange(400, 4000, 1, dtype=float)
    elif values.size == 3601:
        print('3601 points detected, assuming grid 400..4000 with step 1')
        src_x = np.arange(400, 4001, 1, dtype=float)
    else:
        src_x = np.linspace(TARGET_X[0], TARGET_X[-1], num=values.size, dtype=float)

    return np.interp(TARGET_X, src_x, values)


def load_nonempty_lines(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def convert_dataset(
    src_lines: Sequence[str],
    tgt_lines: Sequence[str],
    deduplicate_smiles: bool,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    if len(src_lines) != len(tgt_lines):
        raise ValueError(
            f"src/tgt line count mismatch: {len(src_lines)} vs {len(tgt_lines)}"
        )

    stats = {
        "total": len(src_lines),
        "kept": 0,
        "dropped_parse": 0,
        "dropped_formula": 0,
        "dropped_heavy_atom": 0,
        "dropped_invalid_smiles": 0,
        "dropped_charged": 0,
        "dropped_stereo": 0,
        "dropped_dup_smiles": 0,
    }

    rows: List[Dict[str, object]] = []
    seen_smiles = set()

    for idx, (src_line, tgt_line) in enumerate(zip(src_lines, tgt_lines), start=1):
        try:
            formula, spec_str = parse_src_line(src_line, idx)
            spec = parse_spectrum(spec_str, idx)
        except ValueError:
            stats["dropped_parse"] += 1
            continue

        if not is_formula_allowed(formula):
            stats["dropped_formula"] += 1
            continue

        if not is_heavy_atom_count_allowed(formula):
            stats["dropped_heavy_atom"] += 1
            continue

        smiles = tgt_line.strip()
        if not smiles:
            stats["dropped_invalid_smiles"] += 1
            continue

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            stats["dropped_invalid_smiles"] += 1
            continue

        if has_formal_charge(mol):
            stats["dropped_charged"] += 1
            continue

        if has_stereo(smiles, mol):
            stats["dropped_stereo"] += 1
            continue

        can_smiles = Chem.MolToSmiles(mol)
        if deduplicate_smiles and can_smiles in seen_smiles:
            stats["dropped_dup_smiles"] += 1
            continue
        seen_smiles.add(can_smiles)

        rows.append(
            {
                "formula": formula,
                "smiles": can_smiles,
                "spectra": resample_to_target(spec),
            }
        )

    df = pd.DataFrame(rows, columns=["formula", "smiles", "spectra"])
    stats["kept"] = len(df)
    return df, stats


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert paired text source/target files into Patch Transformer training data"
    )
    parser.add_argument("--src-txt", default='../../../data/my_fine_tune_data/NIST_data/raw_data/gas_src.txt', help="src txt path: '{formula} | {IR_spec}'")
    parser.add_argument("--tgt-txt", default='../../../data/my_fine_tune_data/NIST_data/raw_data/gas_tgt.txt', help="tgt txt path: '{smiles}'")
    parser.add_argument("--out-pkl", default='../NIST_data/data.pkl', help="output pkl path for training")
    parser.add_argument("--out-csv", default=None, help="optional output csv path (without spectra)")
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="keep duplicated canonical SMILES (default: deduplicate)",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    src_path = Path(args.src_txt)
    tgt_path = Path(args.tgt_txt)
    out_pkl = Path(args.out_pkl)
    out_csv = Path(args.out_csv) if args.out_csv else out_pkl.with_suffix(".csv")

    src_lines = load_nonempty_lines(src_path)
    tgt_lines = load_nonempty_lines(tgt_path)

    df, stats = convert_dataset(
        src_lines=src_lines,
        tgt_lines=tgt_lines,
        deduplicate_smiles=not args.keep_duplicates,
    )

    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(out_pkl)

    csv_df = df[["formula", "smiles"]].copy()
    csv_df.to_csv(out_csv, index=False)

    print("Conversion complete.")
    print(f"Output pkl: {out_pkl}")
    print(f"Output csv: {out_csv}")
    print("Stats:")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
