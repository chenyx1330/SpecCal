import argparse
from collections import defaultdict
from pathlib import Path
import sys
from typing import DefaultDict, Dict, Iterable, List, Sequence

import numpy as np
import torch
from rdkit import Chem

# Make project-local modules importable regardless of current working directory.
CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

# Ensure the class used in torch.load(test_set.pt) can be resolved.
from utils.DatasetDataLoader import generateDataset  # noqa: F401


def canonicalize_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return Chem.MolToSmiles(mol)


def parse_src_line(line: str, line_no: int) -> np.ndarray:
    if "|" not in line:
        raise ValueError(f"Line {line_no}: missing '|' separator in src.txt")

    _, spec_str = line.split("|", 1)
    spec_str = spec_str.strip()
    if not spec_str:
        raise ValueError(f"Line {line_no}: empty IR spectrum")

    try:
        values = np.asarray([float(x) for x in spec_str.split()], dtype=float)
    except ValueError as exc:
        raise ValueError(f"Line {line_no}: IR spectrum contains non-numeric value") from exc

    if values.size != 3600:
        raise ValueError(
            f"Line {line_no}: expected 3600 points at resolution 1, got {values.size}"
        )
    return values


def resample_3600_to_1800(values: np.ndarray) -> np.ndarray:
    # Raw data: 3600 points -> interpreted as 400..3999 (step 1).
    # Target data: 1800 points -> 400..3998 (step 2).
    target_x = np.arange(400, 4000, 2, dtype=float)  # 1800 points
    source_x = np.arange(400, 4000, 1, dtype=float)  # 3600 points
    return np.interp(target_x, source_x, values)


def load_nonempty_lines(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def build_index_queues(tgt_lines: Sequence[str]) -> Dict[str, List[int]]:
    queues: DefaultDict[str, List[int]] = defaultdict(list)
    for i, smi in enumerate(tgt_lines):
        smi = smi.strip()
        if not smi:
            continue
        try:
            can = canonicalize_smiles(smi)
        except ValueError:
            continue
        queues[can].append(i)
    return dict(queues)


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


def extract_smiles_from_test_set(test_set_obj, vocab_smiles_path: str = None) -> List[str]:
    # Case 1: test_set.pt is a DataFrame-like object with a smiles column.
    if hasattr(test_set_obj, "columns") and "smiles" in getattr(test_set_obj, "columns"):
        return [str(s).strip() for s in test_set_obj["smiles"].tolist()]

    # Case 2: project's generateDataset object with either .smiles or .smi_list.
    if hasattr(test_set_obj, "smiles"):
        smiles = getattr(test_set_obj, "smiles")
        if isinstance(smiles, list):
            return [str(s).strip() for s in smiles]

    if hasattr(test_set_obj, "smi_list"):
        if vocab_smiles_path is None:
            raise ValueError(
                "test_set.pt contains tokenized SMILES (smi_list). Please provide --vocab-smiles."
            )
        vocab = torch.load(vocab_smiles_path)
        itos = vocab.get_itos()

        smiles: List[str] = []
        for tensor_ids in test_set_obj.smi_list:
            ids = tensor_ids.tolist() if hasattr(tensor_ids, "tolist") else list(tensor_ids)
            smiles.append(decode_token_tensor_to_smiles(ids, itos))
        return smiles

    # Case 3: plain list of dict records.
    if isinstance(test_set_obj, list) and test_set_obj and isinstance(test_set_obj[0], dict):
        if "smiles" in test_set_obj[0]:
            return [str(item["smiles"]).strip() for item in test_set_obj]

    raise ValueError("Unsupported test_set.pt structure: cannot extract SMILES.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Read smiles from test_set.pt, locate corresponding spectra from src/tgt txt, "
            "resample 3600->1800, and write test_ir_raw.txt"
        )
    )
    parser.add_argument("--src-txt", default='../../../data/my_fine_tune_data/NIST_data/raw_data/gas_src.txt', help="Path to src.txt with '{formula} | {IR_spec}'")
    parser.add_argument("--tgt-txt", default='../../../data/my_fine_tune_data/NIST_data/raw_data/gas_tgt.txt', help="Path to tgt.txt with '{smiles}'")
    parser.add_argument("--test-set-pt", default='../run/exp2_fine_tune/data/test_set.pt', help="Path to test_set.pt")
    parser.add_argument(
        "--vocab-smiles",
        default='../run/exp2_fine_tune/vocab/vocab_smiles.pt',
        help="Path to vocab_smiles.pt (required when test_set.pt stores tokenized smiles)",
    )
    parser.add_argument(
        "--out-txt",
        default="../run/exp2_fine_tune/data/test_ir_raw.txt",
        help="Output file path for resampled raw IR spectra",
    )
    args = parser.parse_args()

    src_path = Path(args.src_txt)
    tgt_path = Path(args.tgt_txt)
    test_set_path = Path(args.test_set_pt)
    out_path = Path(args.out_txt)

    src_lines = load_nonempty_lines(src_path)
    tgt_lines = load_nonempty_lines(tgt_path)
    if len(src_lines) != len(tgt_lines):
        raise ValueError(
            f"src/tgt line count mismatch: {len(src_lines)} vs {len(tgt_lines)}"
        )

    # Parse all spectra once and build index queues keyed by canonical smiles.
    spectra_3600: List[np.ndarray] = []
    for i, line in enumerate(src_lines, start=1):
        spectra_3600.append(parse_src_line(line, i))

    index_queues = build_index_queues(tgt_lines)

    test_set_obj = torch.load(test_set_path)
    query_smiles = extract_smiles_from_test_set(test_set_obj, args.vocab_smiles)

    matched = 0
    missing = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for smi in query_smiles:
            try:
                can = canonicalize_smiles(smi)
            except ValueError:
                missing += 1
                continue

            queue = index_queues.get(can)
            if not queue:
                missing += 1
                continue

            idx = queue.pop(0)
            spec_1800 = resample_3600_to_1800(spectra_3600[idx])
            line = " ".join(f"{v:.8g}" for v in spec_1800)
            f.write(line + "\n")
            matched += 1

    print("Done.")
    print(f"Output file: {out_path}")
    print(f"Total test smiles: {len(query_smiles)}")
    print(f"Matched spectra: {matched}")
    print(f"Missing smiles: {missing}")


if __name__ == "__main__":
    main()
