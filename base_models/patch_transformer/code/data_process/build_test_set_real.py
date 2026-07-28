import argparse
from collections import defaultdict
from pathlib import Path
import sys
from typing import DefaultDict, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import torch
from rdkit import Chem

# Make project-local modules importable regardless of current working directory.
CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

# Ensure the class used in torch.load(test_set.pt) can be resolved.
from utils.DatasetDataLoader import generateDataset  # noqa: F401


def canonicalize_smiles(smiles: str) -> Optional[str]:
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        return None
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def load_nonempty_lines(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def decode_token_tensor_to_smiles(token_ids: Iterable[int], itos: Sequence[str]) -> str:
    tokens: List[str] = []
    for idx in token_ids:
        if idx < 0 or idx >= len(itos):
            continue
        tok = itos[idx]
        if tok in ("<s>", "</s>", "<blank>", "<unk>"):
            continue
        tokens.append(tok)
    return "".join(tokens)


def to_list_1d(x) -> List:
    if isinstance(x, list):
        return x
    if torch.is_tensor(x):
        return x.detach().cpu().reshape(-1).tolist()
    if hasattr(x, "tolist"):
        return x.tolist()
    return list(x)


def extract_test_records(test_set_obj, vocab_smiles_path: Optional[str]) -> pd.DataFrame:
    """Extract a normalized DataFrame with columns: formula, ir_spec, smiles."""
    # Case 1: DataFrame-like with explicit smiles column.
    if hasattr(test_set_obj, "columns") and "smiles" in getattr(test_set_obj, "columns"):
        df = test_set_obj.copy().reset_index(drop=True)

        if "smiles" not in df.columns:
            raise ValueError("test_set DataFrame has no 'smiles' column")

        # Choose IR column name.
        if "ir_spec" in df.columns:
            ir_col = "ir_spec"
        elif "spectra" in df.columns:
            ir_col = "spectra"
        else:
            raise ValueError("test_set DataFrame must contain 'ir_spec' or 'spectra'")

        formula_col = "formula" if "formula" in df.columns else None

        # Decode smiles if they are token IDs instead of plain strings.
        sample_smiles = df["smiles"].iloc[0] if len(df) > 0 else ""
        if isinstance(sample_smiles, str):
            decoded_smiles = [str(s).strip() for s in df["smiles"].tolist()]
        else:
            if vocab_smiles_path is None:
                raise ValueError("smiles are token IDs; please provide --vocab-smiles")
            vocab = torch.load(vocab_smiles_path)
            itos = vocab.get_itos()
            decoded_smiles = []
            for item in df["smiles"].tolist():
                ids = [int(v) for v in to_list_1d(item)]
                decoded_smiles.append(decode_token_tensor_to_smiles(ids, itos))

        out = pd.DataFrame(
            {
                "formula": df[formula_col].tolist() if formula_col else ["" for _ in range(len(df))],
                "ir_spec": df[ir_col].tolist(),
                "smiles": decoded_smiles,
            }
        )
        return out

    # Case 2: generateDataset-like object (commonly has smi_list/spec_list/formula_list).
    if hasattr(test_set_obj, "smi_list") and hasattr(test_set_obj, "spec_list"):
        if vocab_smiles_path is None:
            raise ValueError("test_set.pt contains tokenized SMILES (smi_list). Please provide --vocab-smiles")

        vocab = torch.load(vocab_smiles_path)
        itos = vocab.get_itos()

        formulas: List[str] = []
        specs: List[List[float]] = []
        smiles: List[str] = []

        n = len(test_set_obj.smi_list)
        for i in range(n):
            smi_ids = [int(v) for v in to_list_1d(test_set_obj.smi_list[i])]
            smiles.append(decode_token_tensor_to_smiles(smi_ids, itos))

            specs.append([float(v) for v in to_list_1d(test_set_obj.spec_list[i])])

            if hasattr(test_set_obj, "formula_list"):
                # formula_list is often token IDs; without formula vocab keep raw repr.
                formulas.append(" ".join(str(v) for v in to_list_1d(test_set_obj.formula_list[i])))
            else:
                formulas.append("")

        return pd.DataFrame({"formula": formulas, "ir_spec": specs, "smiles": smiles})

    raise ValueError("Unsupported test_set.pt structure: cannot extract records")


def parse_src_line(line: str, line_no: int) -> Tuple[str, str]:
    if "|" not in line:
        raise ValueError(f"Line {line_no}: missing '|' separator in gas_src.txt")
    formula, spec = line.split("|", 1)
    return formula.strip(), spec.strip()


def build_index_queues(tgt_lines: Sequence[str]) -> Dict[str, List[int]]:
    queues: DefaultDict[str, List[int]] = defaultdict(list)
    for i, smi in enumerate(tgt_lines):
        can = canonicalize_smiles(smi.strip())
        if can is None:
            continue
        queues[can].append(i)
    return dict(queues)


def save_test_set_real(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep .pt compatibility with existing workflow.
    if out_path.suffix.lower() == ".pt":
        torch.save(df, out_path)
    elif out_path.suffix.lower() in {".pkl", ".pickle"}:
        df.to_pickle(out_path)
    else:
        # Default to CSV for non-binary extension.
        df.to_csv(out_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build test_set_real by matching smiles from test_set.pt to gas_tgt.txt; "
            "also export matched raw spectra lines from gas_src.txt."
        )
    )
    parser.add_argument("--gas-src", default='../../../data/my_fine_tune_data/NIST_data/raw_data/gas_src.txt', help="Path to gas_src.txt, format: '{formula} | {ir_spec_raw}'")
    parser.add_argument("--gas-tgt", default='../../../data/my_fine_tune_data/NIST_data/raw_data/gas_tgt.txt', help="Path to gas_tgt.txt, one smiles per line")
    parser.add_argument("--test-set", default='../run/exp1/data/test_set_noAug.pt', help="Path to test_set.pt")
    parser.add_argument("--vocab-smiles", default='../run/exp1/vocab/vocab_smiles.pt', help="Path to vocab_smiles.pt for decoding tokenized smiles")
    parser.add_argument("--out-test-set-real", default='../run/exp1/data/test-set-real.pt', help="Output path for filtered matched test set (recommended .pt)")
    parser.add_argument("--out-test-ir-raw", default='../run/exp1/data/test-ir-raw.txt', help="Output txt path for matched raw IR lines")
    args = parser.parse_args()

    gas_src_path = Path(args.gas_src)
    gas_tgt_path = Path(args.gas_tgt)
    test_set_path = Path(args.test_set)
    vocab_smiles_path = Path(args.vocab_smiles)
    out_test_set_real = Path(args.out_test_set_real)
    out_test_ir_raw = Path(args.out_test_ir_raw)

    gas_src_lines = load_nonempty_lines(gas_src_path)
    gas_tgt_lines = load_nonempty_lines(gas_tgt_path)
    if len(gas_src_lines) != len(gas_tgt_lines):
        raise ValueError(
            f"gas_src/gas_tgt line count mismatch: {len(gas_src_lines)} vs {len(gas_tgt_lines)}"
        )

    # Parse src once for strict format checks and fast raw line reconstruction.
    src_pairs = [parse_src_line(line, i + 1) for i, line in enumerate(gas_src_lines)]
    tgt_index_queues = build_index_queues(gas_tgt_lines)

    test_set_obj = torch.load(test_set_path)
    test_df = extract_test_records(test_set_obj, str(vocab_smiles_path))

    matched_rows: List[dict] = []
    matched_raw_lines: List[str] = []

    total = len(test_df)
    matched = 0
    invalid_smiles = 0
    not_found = 0

    for _, row in test_df.iterrows():
        smiles = str(row["smiles"]).strip()
        can = canonicalize_smiles(smiles)
        if can is None:
            invalid_smiles += 1
            continue

        queue = tgt_index_queues.get(can)
        if not queue:
            not_found += 1
            continue

        idx = queue.pop(0)
        matched += 1

        matched_rows.append(
            {
                "formula": row["formula"],
                "ir_spec": row["ir_spec"],
                "smiles": can,
                "gas_index": idx,
            }
        )

        src_formula, src_ir_raw = src_pairs[idx]
        matched_raw_lines.append(f"{src_formula} | {src_ir_raw}")

    matched_df = pd.DataFrame(matched_rows, columns=["formula", "ir_spec", "smiles", "gas_index"])
    save_test_set_real(matched_df, out_test_set_real)

    out_test_ir_raw.parent.mkdir(parents=True, exist_ok=True)
    with out_test_ir_raw.open("w", encoding="utf-8") as f:
        for line in matched_raw_lines:
            f.write(line + "\n")

    print("Done.")
    print(f"Input test items: {total}")
    print(f"Matched: {matched}")
    print(f"Invalid smiles in test_set: {invalid_smiles}")
    print(f"Not found in gas_tgt: {not_found}")
    print(f"Output test_set_real: {out_test_set_real}")
    print(f"Output test_ir_raw.txt: {out_test_ir_raw}")


if __name__ == "__main__":
    main()
