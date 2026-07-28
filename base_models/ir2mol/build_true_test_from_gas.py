from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List


def normalize_smiles(text: str) -> str:
    """Remove all whitespace so tokenized and untokenized SMILES can be matched."""
    return "".join(text.strip().split())


def normalize_tokenized_line(text: str) -> str:
    """Normalize tokenized SMILES spacing to single spaces."""
    return " ".join(text.strip().split())


def tokenize_formula(formula: str) -> str:
    """Tokenize formula like C6H6O2 into space-separated tokens: C 6 H 6 O 2."""
    formula = formula.strip()
    if not formula:
        return formula

    segments = re.findall(r"[A-Z][a-z]*\d*", formula)
    if not segments:
        return formula

    tokens: List[str] = []
    for segment in segments:
        parts = [p for p in re.split(r"(\d+)", segment) if p]
        tokens.extend(parts)
    if "".join(tokens) != formula:
        return formula
    return " ".join(tokens)


def tokenize_formula_in_src_line(src_line: str) -> str:
    """Convert '{formula} | {ir_spec}' to tokenized-formula version."""
    left, sep, right = src_line.partition("|")
    if not sep:
        return src_line.strip()
    formula = tokenize_formula(left.strip())
    return f"{formula} | {right.strip()}"


def load_lines(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def build_first_index_map(gas_tgt_lines: List[str]) -> Dict[str, int]:
    idx_map: Dict[str, int] = {}
    for i, line in enumerate(gas_tgt_lines):
        key = normalize_smiles(line)
        if not key:
            continue
        if key not in idx_map:
            idx_map[key] = i
    return idx_map


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Match tokenized smiles from tgt-test.txt against gas_tgt.txt, "
            "then use the found index to collect paired lines from gas_src.txt."
        )
    )
    parser.add_argument(
        "--tgt_test",
        default='data/my_pretrain_data/data/tgt-test.txt',
        help="Path to tgt-test.txt (SMILES may be tokenized by spaces).",
    )
    parser.add_argument(
        "--gas_tgt",
        default='data/my_fine_tune_data/NIST_data/raw_data/gas_tgt.txt',
        help="Path to gas_tgt.txt (SMILES without tokenization).",
    )
    parser.add_argument(
        "--gas_src",
        default='data/my_fine_tune_data/NIST_data/raw_data/gas_src.txt',
        help="Path to gas_src.txt (format: '{formula} | {ir_spec}').",
    )
    parser.add_argument(
        "--src_test",
        default='data/my_pretrain_data/data/src-test.txt',
        help="Path to src-test.txt used to build final src-test-true by tgt_test index.",
    )
    parser.add_argument(
        "--out_tgt",
        default=None,
        help="Output path for filtered target smiles. Default: <tgt_test_dir>/tgt-test-true.txt",
    )
    parser.add_argument(
        "--out_src_raw",
        default=None,
        help="Output path for gas-matched raw source lines. Default: <tgt_test_dir>/src-test-true_raw.txt",
    )
    parser.add_argument(
        "--out_src",
        default=None,
        help="Output path for final source lines from src_test by tgt index. Default: <tgt_test_dir>/src-test-true.txt",
    )
    args = parser.parse_args()

    tgt_test_path = Path(args.tgt_test)
    gas_tgt_path = Path(args.gas_tgt)
    gas_src_path = Path(args.gas_src)
    src_test_path = Path(args.src_test) if args.src_test else (tgt_test_path.parent / "src-test.txt")

    out_tgt_path = (
        Path(args.out_tgt)
        if args.out_tgt
        else tgt_test_path.parent / "tgt-test-true.txt"
    )
    out_src_raw_path = (
        Path(args.out_src_raw)
        if args.out_src_raw
        else tgt_test_path.parent / "src-test-true_raw.txt"
    )
    out_src_path = (
        Path(args.out_src)
        if args.out_src
        else tgt_test_path.parent / "src-test-true.txt"
    )

    tgt_test_lines = load_lines(tgt_test_path)
    gas_tgt_lines = load_lines(gas_tgt_path)
    gas_src_lines = load_lines(gas_src_path)
    src_test_lines = load_lines(src_test_path)

    if len(gas_tgt_lines) != len(gas_src_lines):
        raise ValueError(
            f"Line count mismatch: gas_tgt has {len(gas_tgt_lines)} lines, "
            f"but gas_src has {len(gas_src_lines)} lines."
        )
    if len(src_test_lines) < len(tgt_test_lines):
        raise ValueError(
            f"Line count mismatch: src_test has {len(src_test_lines)} lines, "
            f"but tgt_test has {len(tgt_test_lines)} lines."
        )

    gas_index_map = build_first_index_map(gas_tgt_lines)

    matched_tgt: List[str] = []
    matched_src_raw: List[str] = []
    matched_src: List[str] = []
    missing: List[str] = []

    for i, line in enumerate(tgt_test_lines):
        key = normalize_smiles(line)
        if not key:
            continue

        idx = gas_index_map.get(key)
        if idx is None:
            missing.append(key)
            continue

        matched_tgt.append(normalize_tokenized_line(line))
        matched_src_raw.append(tokenize_formula_in_src_line(gas_src_lines[idx].strip()))
        matched_src.append(src_test_lines[i].strip())

    out_tgt_path.parent.mkdir(parents=True, exist_ok=True)
    out_src_raw_path.parent.mkdir(parents=True, exist_ok=True)
    out_src_path.parent.mkdir(parents=True, exist_ok=True)

    with out_tgt_path.open("w", encoding="utf-8") as f_tgt:
        for smi in matched_tgt:
            f_tgt.write(f"{smi}\n")

    with out_src_raw_path.open("w", encoding="utf-8") as f_src_raw:
        for src_line in matched_src_raw:
            f_src_raw.write(f"{src_line}\n")

    with out_src_path.open("w", encoding="utf-8") as f_src:
        for src_line in matched_src:
            f_src.write(f"{src_line}\n")

    print("Done.")
    print(f"Input tgt-test lines: {len(tgt_test_lines)}")
    print(f"Matched lines: {len(matched_tgt)}")
    print(f"Missing smiles: {len(missing)}")
    print(f"Wrote target file: {out_tgt_path}")
    print(f"Wrote raw source file: {out_src_raw_path}")
    print(f"Wrote source file: {out_src_path}")
    if missing:
        print("First 10 missing smiles:")
        for smi in missing[:10]:
            print(f"  {smi}")


if __name__ == "__main__":
    main()
