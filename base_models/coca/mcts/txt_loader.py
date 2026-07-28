from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class SpectrumRow:
    formula: Optional[str]
    values: List[float]


@dataclass
class TxtBundle:
    src_rows: List[SpectrumRow]
    src_raw_rows: List[SpectrumRow]
    tgt_rows: List[str]


def _parse_spectrum_line(line: str) -> SpectrumRow:
    text = line.strip()
    if not text:
        raise ValueError("Empty line in spectrum txt")

    formula = None
    values_text = text
    if "|" in text:
        left, right = text.split("|", 1)
        formula = left.strip() or None
        values_text = right.strip()

    if not values_text:
        raise ValueError("Spectrum values are empty")

    values = [float(x) for x in values_text.split()]
    return SpectrumRow(formula=formula, values=values)


def load_spectrum_txt(path: str | Path) -> List[SpectrumRow]:
    rows: List[SpectrumRow] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(_parse_spectrum_line(line))
    return rows


def load_plain_txt(path: str | Path) -> List[str]:
    rows: List[str] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if not text:
                continue
            rows.append(text)
    return rows


def load_txt_bundle(
    src_txt: str | Path,
    src_raw_txt: str | Path,
    tgt_txt: str | Path,
) -> TxtBundle:
    return TxtBundle(
        src_rows=load_spectrum_txt(src_txt),
        src_raw_rows=load_spectrum_txt(src_raw_txt),
        tgt_rows=load_plain_txt(tgt_txt),
    )
