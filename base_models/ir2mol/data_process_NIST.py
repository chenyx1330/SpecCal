"""Process gas IR data into train/val/test splits with filtering and tokenization.

Input:
  gas_src.txt lines: "{formula} | {ir_spec}"
  gas_tgt.txt lines: "{smiles}"

Outputs:
  train_src.txt, train_tgt.txt
  val_src.txt, val_tgt.txt
  test_src.txt, test_tgt.txt
  test_src_raw.txt
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

ALLOWED_ELEMENTS = {"C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"}
HEAVY_ATOM_MIN = 6
HEAVY_ATOM_MAX = 13
RAW_MIN_WN = 400
RAW_MAX_WN = 4000
RAW_STEP = 2
TARGET_STEP = 9
TARGET_LEN = 400


def parse_elements(formula: str) -> List[str]:
    """Extract element symbols from a formula string."""
    return re.findall(r"[A-Z][a-z]?", formula)


def parse_formula_counts(formula: str) -> Optional[dict[str, int]]:
    """Parse formula into element counts, e.g. C6H6 -> {"C": 6, "H": 6}."""
    token_pattern = re.compile(r"([A-Z][a-z]?)(\d*)")
    parts = token_pattern.findall(formula)
    if not parts:
        return None

    reconstructed = "".join(f"{elem}{count}" for elem, count in parts)
    if reconstructed != formula:
        return None

    counts: dict[str, int] = {}
    for elem, count_text in parts:
        count = int(count_text) if count_text else 1
        counts[elem] = counts.get(elem, 0) + count
    return counts


def is_allowed_formula(formula: str) -> bool:
    counts = parse_formula_counts(formula)
    if counts is None:
        return False

    if not all(elem in ALLOWED_ELEMENTS for elem in counts):
        return False

    heavy_atom_count = sum(count for elem, count in counts.items() if elem != "H")
    return HEAVY_ATOM_MIN <= heavy_atom_count <= HEAVY_ATOM_MAX


def is_charged_smiles(smiles: str) -> bool:
    """Detect whether SMILES encodes formal charge (commonly inside brackets)."""
    return re.search(r"\[[^\]]*[+-][^\]]*\]", smiles) is not None


def is_stereoisomer_smiles(smiles: str) -> bool:
    """Detect stereochemical annotations in SMILES (chiral or E/Z markers)."""
    return ("@" in smiles) or ("/" in smiles) or ("\\" in smiles)


def tokenize_formula(formula: str) -> str:
    # Character-level tokenization as requested (e.g., CH4 -> C H 4)
    return " ".join(list(formula))


def tokenize_smiles(smiles: str) -> str:
    """Tokenize SMILES into common atom/symbol tokens."""
    pattern = re.compile(
        r"\[[^\]]+\]"  # bracket expressions
        r"|Br|Cl"  # two-letter halogens
        r"|Si|Na|Ca|Li|Al|Fe|Zn|Cu|Mg|Mn|Hg|Ag|Au|Sn|Pb|Pt|Pd|Se|As|I|B|F"  # common elements
        r"|[A-Z]"  # single-letter elements
        r"|[a-z]"  # aromatic atoms
        r"|\d+"  # ring indices
        r"|\(|\)|\.|=|#|-|\\|/|:|@|\+|~|\?"  # bonds and symbols
    )
    tokens = pattern.findall(smiles)
    return " ".join(tokens)


def parse_spec(spec_str: str) -> List[float]:
    if not spec_str.strip():
        return []
    return [float(x) for x in spec_str.strip().split()]


def build_target_indices(raw_len: int) -> List[int]:
    """Map target 400-point grid (step 9) onto raw step-2 indices via nearest index."""
    indices: List[int] = []
    for i in range(TARGET_LEN):
        wn = RAW_MIN_WN + TARGET_STEP * i
        raw_index = int(round((wn - RAW_MIN_WN) / RAW_STEP))
        raw_index = max(0, min(raw_len - 1, raw_index))
        indices.append(raw_index)
    return indices


def resample_spec(raw_spec: Sequence[float]) -> Optional[List[float]]:
    
    expected_raw_len = (RAW_MAX_WN - RAW_MIN_WN) // RAW_STEP
    if len(raw_spec) != expected_raw_len:
        return None
    
    indices = build_target_indices(len(raw_spec))
    return [raw_spec[i] for i in indices]


def normalize_to_0_99(values: Sequence[float]) -> List[int]:
    vmin = min(values)
    vmax = max(values)
    if vmax == vmin:
        return [0 for _ in values]
    scale = 99.0 / (vmax - vmin)
    return [int(round((v - vmin) * scale)) for v in values]


def process_pair(
    formula: str,
    spec_str: str,
    smiles: str,
) -> Optional[Tuple[str, str, str]]:
    """Return (src_processed, tgt_processed, src_raw) or None if filtered."""
    if not is_allowed_formula(formula):
        return None

    if is_charged_smiles(smiles):
        return None

    if is_stereoisomer_smiles(smiles):
        return None

    raw_spec = parse_spec(spec_str) 
    print("raw_spec length: ", len(raw_spec))
    resampled = resample_spec(raw_spec)
    print("resampled length: ", len(resampled) if resampled is not None else "None")
    if resampled is None:
        return None

    normalized = normalize_to_0_99(resampled)

    src_processed = f"{tokenize_formula(formula)} | {' '.join(str(x) for x in normalized)}"
    tgt_processed = tokenize_smiles(smiles)
    src_raw = f"{tokenize_formula(formula)} | {spec_str.strip()}"
    return src_processed, tgt_processed, src_raw


def load_pairs(src_path: Path, tgt_path: Path) -> List[Tuple[str, str, str]]:
    pairs: List[Tuple[str, str, str]] = []
    seen_smiles = set()
    with src_path.open("r", encoding="utf-8") as f_src, tgt_path.open(
        "r", encoding="utf-8"
    ) as f_tgt:
        for src_line, tgt_line in zip(f_src, f_tgt):
            if not src_line.strip() or not tgt_line.strip():
                continue
            parts = [p.strip() for p in src_line.strip().split("|")]
            if len(parts) < 2:
                continue
            formula = parts[0]
            spec_str = parts[1]
            smiles = tgt_line.strip()
            if smiles in seen_smiles:
                continue
            processed = process_pair(formula, spec_str, smiles)
            if processed is None:
                continue
            pairs.append(processed)
            seen_smiles.add(smiles)

    return pairs


def split_indices(n: int, seed: int) -> Tuple[List[int], List[int], List[int]]:
    indices = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(indices)

    n_train = int(n * 8 / 10)
    n_val = int(n * 1 / 10)
    n_test = n - n_train - n_val

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val : n_train + n_val + n_test]
    return train_idx, val_idx, test_idx


def write_split(
    out_dir: Path,
    split_name: str,
    pairs: List[Tuple[str, str, str]],
    indices: Iterable[int],
    write_raw: bool = False,
) -> None:
    src_path = out_dir / f"{split_name}_src.txt"
    tgt_path = out_dir / f"{split_name}_tgt.txt"
    raw_path = out_dir / f"{split_name}_src_raw.txt"

    with src_path.open("w", encoding="utf-8") as f_src, tgt_path.open(
        "w", encoding="utf-8"
    ) as f_tgt:
        for i in indices:
            src_processed, tgt_processed, _ = pairs[i]
            f_src.write(src_processed + "\n")
            f_tgt.write(tgt_processed + "\n")

    if write_raw:
        with raw_path.open("w", encoding="utf-8") as f_raw:
            for i in indices:
                _, _, src_raw = pairs[i]
                f_raw.write(src_raw + "\n")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Process gas IR data.")
    parser.add_argument("--src", default='data/my_fine_tune_data/NIST_kbr_data/raw_data/KBR_src.txt', help="Path to gas_src.txt")
    parser.add_argument("--tgt", default='data/my_fine_tune_data/NIST_kbr_data/raw_data/KBR_tgt.txt', help="Path to gas_tgt.txt")
    parser.add_argument("--out-dir", default='data/my_fine_tune_data/NIST_kbr_data/' , help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    src_path = Path(args.src)
    tgt_path = Path(args.tgt)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = load_pairs(src_path, tgt_path)
    if not pairs:
        print("No valid pairs found after filtering.")
        return

    train_idx, val_idx, test_idx = split_indices(len(pairs), args.seed)

    write_split(out_dir, "train", pairs, train_idx, write_raw=False)
    write_split(out_dir, "val", pairs, val_idx, write_raw=False)
    write_split(out_dir, "test", pairs, test_idx, write_raw=True)

    print(
        f"Total kept: {len(pairs)} | train {len(train_idx)}, val {len(val_idx)}, test {len(test_idx)}"
    )


if __name__ == "__main__":
    main()
