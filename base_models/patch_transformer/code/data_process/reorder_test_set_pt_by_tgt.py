import argparse
import copy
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

# Ensure custom class used in torch.load(test_set.pt) can be resolved.
from utils.DatasetDataLoader import generateDataset  # noqa: F401


def normalize_smiles_text(smiles: str) -> str:
    smiles = str(smiles).strip()
    if not smiles:
        return smiles
    # Support tokenized format like "C O c 1 c c ..." from tgt-test-real.txt.
    if " " in smiles:
        smiles = "".join(smiles.split())
    return smiles


def canonicalize_smiles(smiles: str) -> str:
    smiles = normalize_smiles_text(smiles)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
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


def extract_smiles_from_test_set(test_set_obj, vocab_smiles_path: str = None) -> List[str]:
    # Case 1: DataFrame-like object with smiles column.
    if hasattr(test_set_obj, "columns") and "smiles" in getattr(test_set_obj, "columns"):
        return [str(s).strip() for s in test_set_obj["smiles"].tolist()]

    # Case 2: generateDataset-like object with .smiles list.
    if hasattr(test_set_obj, "smiles"):
        smiles = getattr(test_set_obj, "smiles")
        if isinstance(smiles, list):
            return [str(s).strip() for s in smiles]

    # Case 3: generateDataset-like object with tokenized smiles in .smi_list.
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

    # Case 4: list of dict records with smiles field.
    if isinstance(test_set_obj, list) and test_set_obj and isinstance(test_set_obj[0], dict):
        if "smiles" in test_set_obj[0]:
            return [str(item["smiles"]).strip() for item in test_set_obj]

    raise ValueError("Unsupported test_set.pt structure: cannot extract SMILES.")


def build_index_queues(smiles_list: Sequence[str]) -> Dict[str, List[int]]:
    queues: DefaultDict[str, List[int]] = defaultdict(list)
    for i, smi in enumerate(smiles_list):
        smi = smi.strip()
        if not smi:
            continue
        try:
            can = canonicalize_smiles(smi)
        except ValueError:
            continue
        queues[can].append(i)
    return dict(queues)


def build_reorder_indices(test_smiles: Sequence[str], ref_smiles: Sequence[str]) -> List[int]:
    queues = build_index_queues(test_smiles)
    indices: List[int] = []

    for smi in ref_smiles:
        try:
            can = canonicalize_smiles(smi)
        except ValueError:
            continue
        queue = queues.get(can)
        if queue:
            indices.append(queue.pop(0))

    return indices


def reorder_by_indices(seq_obj, indices: Sequence[int]):
    if isinstance(seq_obj, list):
        return [seq_obj[i] for i in indices]
    if isinstance(seq_obj, tuple):
        return tuple(seq_obj[i] for i in indices)
    if isinstance(seq_obj, np.ndarray):
        return seq_obj[np.asarray(indices, dtype=int)]
    if torch.is_tensor(seq_obj):
        return seq_obj[torch.tensor(indices, dtype=torch.long)]
    return seq_obj


def reorder_dataset_object(test_set_obj, indices: Sequence[int], n_total: int):
    # DataFrame-like object
    if hasattr(test_set_obj, "iloc") and hasattr(test_set_obj, "reset_index"):
        return test_set_obj.iloc[list(indices)].reset_index(drop=True)

    # Plain list/tuple
    if isinstance(test_set_obj, (list, tuple, np.ndarray)) or torch.is_tensor(test_set_obj):
        return reorder_by_indices(test_set_obj, indices)

    # Custom object (e.g. generateDataset): reorder all aligned attributes of length n_total.
    new_obj = copy.deepcopy(test_set_obj)
    if hasattr(new_obj, "__dict__"):
        for key, value in vars(new_obj).items():
            try:
                same_length = len(value) == n_total
            except Exception:
                same_length = False

            if same_length and isinstance(value, (list, tuple, np.ndarray)):
                setattr(new_obj, key, reorder_by_indices(value, indices))
            elif same_length and torch.is_tensor(value):
                setattr(new_obj, key, reorder_by_indices(value, indices))

    return new_obj


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Reorder test_set.pt to follow tgt-test-real.txt order and save a new pt file."
        )
    )
    parser.add_argument("--test-set-pt", default='../run/exp1/my_data/test_set.pt', help="Path to input test_set.pt")
    parser.add_argument(
        "--tgt-test-real-txt",
        default='../../../data/my_pretrain_data/test_data/tgt-test-real.txt',
        help="Path to tgt-test-real.txt used as ordering reference",
    )
    parser.add_argument("--out-pt", default='../run/exp1/my_data/reordered_test_set.pt', help="Path to output reordered pt")
    parser.add_argument(
        "--vocab-smiles",
        default='../run/exp1/vocab/vocab_smiles.pt',
        help="Path to vocab_smiles.pt (required when test_set.pt stores tokenized smiles)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="If enabled, require perfect one-to-one match count with tgt-test-real.txt.",
    )
    args = parser.parse_args()

    test_set_path = Path(args.test_set_pt)
    ref_path = Path(args.tgt_test_real_txt)
    out_path = Path(args.out_pt)

    test_set_obj = torch.load(test_set_path)
    test_smiles = extract_smiles_from_test_set(test_set_obj, args.vocab_smiles)
    ref_smiles = load_nonempty_lines(ref_path)

    indices = build_reorder_indices(test_smiles, ref_smiles)
    matched = len(indices)
    missing = len(ref_smiles) - matched
    leftover = len(test_smiles) - matched

    if args.strict and (missing != 0 or leftover != 0):
        raise ValueError(
            "Strict mode failed: reference and test_set.pt are not perfectly one-to-one matched. "
            f"missing={missing}, leftover={leftover}"
        )

    reordered_obj = reorder_dataset_object(test_set_obj, indices, len(test_smiles))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(reordered_obj, out_path)

    print("Done.")
    print(f"Input test_set.pt: {test_set_path}")
    print(f"Order reference: {ref_path}")
    print(f"Output pt: {out_path}")
    print(f"Reference smiles: {len(ref_smiles)}")
    print(f"Input test smiles: {len(test_smiles)}")
    print(f"Matched and reordered: {matched}")
    print(f"Missing in test_set.pt: {missing}")
    print(f"Unmatched leftovers in test_set.pt: {leftover}")


if __name__ == "__main__":
    main()
