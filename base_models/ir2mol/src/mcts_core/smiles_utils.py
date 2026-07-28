# SpecCal IR2Mol SMILES utilities.

from rdkit import Chem
from typing import List


def is_valid_smiles(smiles: str) -> bool:
    """
    检查 SMILES 是否合法（使用 RDKit）。
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol is not None
    except Exception:
        return False
