from typing import Optional
from rdkit import Chem


def is_valid_smiles(smiles: str) -> bool:
    """Return True if smiles can be parsed by RDKit."""
    try:
        return Chem.MolFromSmiles(smiles) is not None
    except Exception:
        return False


def canonicalize(smiles: str) -> Optional[str]:
    """Return the RDKit canonical SMILES, or None if invalid."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol)
    except Exception:
        return None
