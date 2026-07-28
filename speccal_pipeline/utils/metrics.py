from __future__ import annotations

import re
from pathlib import Path
from typing import Dict


_SMILES_RE = re.compile(
    r"Top\s*1:\s*([0-9.]+),\s*Top\s*5:\s*([0-9.]+),\s*Top\s*10:\s*([0-9.]+)",
    re.IGNORECASE,
)
_SCAFFOLD_RE = re.compile(
    r"Top\s*1\s*Scaffold:\s*([0-9.]+),\s*Top\s*5\s*Scaffold:\s*([0-9.]+),\s*Top\s*10\s*Scaffold:\s*([0-9.]+)",
    re.IGNORECASE,
)


def parse_score_text(text: str) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    match_smiles = _SMILES_RE.search(text)
    if match_smiles:
        metrics["smiles_top1"] = float(match_smiles.group(1))
        metrics["smiles_top5"] = float(match_smiles.group(2))
        metrics["smiles_top10"] = float(match_smiles.group(3))

    match_scaffold = _SCAFFOLD_RE.search(text)
    if match_scaffold:
        metrics["scaffold_top1"] = float(match_scaffold.group(1))
        metrics["scaffold_top5"] = float(match_scaffold.group(2))
        metrics["scaffold_top10"] = float(match_scaffold.group(3))

    return metrics


def parse_score_file(path: Path) -> Dict[str, float]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    return parse_score_text(text)
