import os
from typing import List

import click
import numpy as np


def read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def write_lines(path: str, lines: List[str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(f"{line}\n")


def sample_indices(total: int, sample_size: int, seed: int) -> np.ndarray:
    if sample_size > total:
        raise ValueError(
            f"sample_size ({sample_size}) cannot be larger than total rows ({total})."
        )

    rng = np.random.default_rng(seed)
    indices = rng.choice(total, size=sample_size, replace=False)
    indices.sort()
    return indices


@click.command()
@click.option("--src_test_raw_path", default='data/my_pretrain_data/data/src-test_raw.txt', help="Path to src-test_raw.txt")
@click.option("--src_test_path", default='data/my_pretrain_data/data/src-test.txt', help="Path to src-test.txt")
@click.option("--tgt_test_path", default='data/my_pretrain_data/data/tgt-test.txt', help="Path to tgt-test.txt")
@click.option("--output_dir", default='data/my_pretrain_data/test_data', help="Output directory for sampled files")
@click.option("--sample_size", default=500, show_default=True, type=int, help="Number of rows to sample")
@click.option("--seed", default=42, show_default=True, type=int, help="Random seed")
def main(
    src_test_raw_path: str,
    src_test_path: str,
    tgt_test_path: str,
    output_dir: str,
    sample_size: int,
    seed: int,
):
    print("Reading input files...")
    src_test_raw_lines = read_lines(src_test_raw_path)
    src_test_lines = read_lines(src_test_path)
    tgt_test_lines = read_lines(tgt_test_path)

    n_raw = len(src_test_raw_lines)
    n_src = len(src_test_lines)
    n_tgt = len(tgt_test_lines)

    if not (n_raw == n_src == n_tgt):
        raise ValueError(
            "Input files must be one-to-one aligned with identical row counts, "
            f"but got src-test_raw={n_raw}, src-test={n_src}, tgt-test={n_tgt}."
        )

    total = n_raw
    if sample_size <= 0:
        raise ValueError(f"sample_size must be > 0, got {sample_size}.")

    print(f"Sampling {sample_size} rows from total {total} rows (seed={seed})...")
    selected = sample_indices(total=total, sample_size=sample_size, seed=seed)

    sampled_src_test_raw = [src_test_raw_lines[i] for i in selected]
    sampled_src_test = [src_test_lines[i] for i in selected]
    sampled_tgt_test = [tgt_test_lines[i] for i in selected]

    os.makedirs(output_dir, exist_ok=True)

    out_src_test_raw = os.path.join(output_dir, "src-test_raw.sampled.txt")
    out_src_test = os.path.join(output_dir, "src-test.sampled.txt")
    out_tgt_test = os.path.join(output_dir, "tgt-test.sampled.txt")

    print("Writing sampled output files...")
    write_lines(out_src_test_raw, sampled_src_test_raw)
    write_lines(out_src_test, sampled_src_test)
    write_lines(out_tgt_test, sampled_tgt_test)

    print("Done.")
    print(f"Saved: {out_src_test_raw}")
    print(f"Saved: {out_src_test}")
    print(f"Saved: {out_tgt_test}")


if __name__ == "__main__":
    main()
