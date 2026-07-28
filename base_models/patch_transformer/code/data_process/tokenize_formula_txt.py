import argparse
import re
from pathlib import Path

#对formula进行分词。
def split_formula(formula: str) -> list[str]:
    """Tokenize molecular formula using the same rule as project utils."""
    segments = re.findall(r"[A-Z][a-z]*\d*", formula)
    formula_split = [a for segment in segments for a in re.split(r"(\d+)", segment)]
    formula_split = [x for x in formula_split if x]

    if "".join(formula_split) != formula:
        raise ValueError(
            f"Tokenized formula does not match original: {formula_split} vs {formula}"
        )
    return formula_split


def tokenize_formula_part(raw_formula: str) -> str:
    """Normalize formula (remove spaces) and return space-tokenized formula."""
    compact = "".join(raw_formula.split())
    tokens = split_formula(compact)
    return " ".join(tokens)


def process_file(input_path: Path, output_path: Path) -> tuple[int, int]:
    total = 0
    written = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open("r", encoding="utf-8") as fin, output_path.open(
        "w", encoding="utf-8"
    ) as fout:
        for line_no, raw_line in enumerate(fin, start=1):
            total += 1
            line = raw_line.rstrip("\n")

            if not line.strip():
                fout.write("\n")
                written += 1
                continue

            if "|" not in line:
                raise ValueError(f"Line {line_no}: missing '|' separator")

            formula_part, rest = line.split("|", 1)
            tokenized_formula = tokenize_formula_part(formula_part.strip())

            # Keep RHS exactly as-is except trimming one leading space for formatting.
            rhs = rest.lstrip()
            fout.write(f"{tokenized_formula} | {rhs}\n")
            written += 1

    return total, written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tokenize formula in each line of txt: 'formula | values'."
    )
    parser.add_argument("--input", default='../data/pretrain_data_new/src-test-real_raw.txt', help="Input txt path")
    parser.add_argument("--output", default='../data/pretrain_data_new/src-test_raw.txt', help="Output txt path")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    total, written = process_file(input_path, output_path)
    print(f"Done. Total lines: {total}, written lines: {written}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
