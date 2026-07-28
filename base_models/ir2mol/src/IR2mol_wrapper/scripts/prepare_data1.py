import os
from typing import Dict, List, Optional, Protocol, Sequence, Set, Tuple

import click
import numpy as np
import pandas as pd
import regex as re
import tqdm
from scipy import interpolate
from scipy.ndimage import gaussian_filter1d
from sklearn.model_selection import train_test_split


class AugmentationCallable(Protocol):
    def __call__(self, x: np.ndarray, y: np.ndarray, /) -> List[np.ndarray]:
        ...


def load_data(data_path: str) -> pd.DataFrame:
    return pd.read_pickle(data_path)


def load_lines(path: str) -> List[str]:
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def split_smiles(smile: str) -> str:
    pattern_full = r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"

    regex = re.compile(pattern_full)
    tokens = [token for token in regex.findall(smile)]

    if smile != "".join(tokens):
        raise ValueError(
            "Tokenised smiles does not match original: {} {}".format(tokens, smile)
        )

    return " ".join(tokens)


def split_formula(formula: str) -> str:
    segments = re.findall(r"[A-Z][a-z]*\d*", formula)
    formula_split = [a for segment in segments for a in re.split(r"(\d+)", segment)]
    formula_split = list(filter(None, formula_split))

    if "".join(formula_split) != formula:
        raise ValueError(
            "Tokenised smiles does not match original: {} {}".format(
                formula_split, formula
            )
        )
    return " ".join(formula_split) + " | "


def norm_spectrum(
    spectrum: np.ndarray, bounds: Tuple[int, int] = (0, 99)
) -> np.ndarray:
    spectrum_norm = spectrum / max(spectrum) * bounds[1]
    spectrum_norm_int = spectrum_norm.astype(int)
    spectrum_norm_int = np.clip(spectrum_norm_int, *bounds)

    return spectrum_norm_int


def get_window(option: str, n_tokens: int) -> np.ndarray:
    if option == "full":
        return np.linspace(400, 3980, n_tokens)
    if option == "fingerprint":
        return np.linspace(400, 2000, n_tokens)
    if option == "umir":
        return np.linspace(2000, 3980, n_tokens)
    if option == "merged":
        resolution = (1600 + 500) / n_tokens
        return np.concatenate(
            [
                np.arange(400, 2000, resolution),
                np.arange(2800, 3300 - resolution, resolution),
            ]
        )

    raise KeyError(
        f"{option} not valid. Choose from [full, fingerprint, umir, merged]"
    )


def interpolate_spectrum(
    spectrum: np.ndarray,
    new_x: np.ndarray,
    orig_x: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    if orig_x is None:
        orig_x = np.arange(400, 3982, 2)

    intp = interpolate.interp1d(orig_x, spectrum)

    intp_spectrum = intp(new_x)
    intp_spectrum_norm = norm_spectrum(intp_spectrum)

    return [intp_spectrum_norm]


def augment_smooth(
    spectrum: np.ndarray, new_x: np.ndarray, sigmas: Optional[List[float]] = None
) -> List[np.ndarray]:
    if sigmas is None:
        sigmas = [0.75, 1.25]
    smoothed_spectra = list()
    for sigma in sigmas:
        smooth_spectrum = gaussian_filter1d(spectrum, sigma)
        smoothed_spectra.extend(interpolate_spectrum(smooth_spectrum, new_x))

    return smoothed_spectra


def augment_shift_horizontal(
    spectrum: np.ndarray, new_x: np.ndarray
) -> List[np.ndarray]:
    orig_x = np.arange(400, 3982, 4)
    set1 = spectrum[::2]
    set2 = np.concatenate([spectrum[1::2], np.reshape(set1[-1], 1)])

    aug_spec1 = interpolate_spectrum(set1, new_x, orig_x)[0]
    aug_spec2 = interpolate_spectrum(set2, new_x, orig_x)[0]
    return [aug_spec1, aug_spec2]


def augment_noise(
    spectrum: np.ndarray,
    new_x: np.ndarray,
    n_shifts: int = 2,
    shift_strength: float = 0.05,
) -> List[np.ndarray]:
    shift = max(spectrum) * shift_strength
    noised_spectra_vertical = list()

    for _ in range(n_shifts):
        noise = np.random.normal(0, 0.25, len(spectrum)) * shift
        noised_spectrum = spectrum + noise

        noised_spectrum = interpolate_spectrum(noised_spectrum, new_x)[0]

        noised_spectra_vertical.append(noised_spectrum)

    return noised_spectra_vertical


def prep_data(
    data_df: pd.DataFrame,
    new_x: np.ndarray,
    augmentation: Optional[List[AugmentationCallable]] = None,
    special: str = "N/A",
) -> np.ndarray:
    if augmentation is None:
        augmentation = [interpolate_spectrum]

    spectra, formula, tgt = data_df["spectra"], data_df["formula"], data_df["smiles"]

    data = list()

    for i, spectrum_orig in enumerate(tqdm.tqdm(spectra)):
        formula_temp = split_formula(formula.iloc[i])
        tgt_temp = split_smiles(tgt.iloc[i])

        spectra_list = list()

        for aug in augmentation:
            augmented_spectrum = aug(spectrum_orig, new_x)
            spectra_list.extend(augmented_spectrum)

        for spectrum in spectra_list:
            if special == "N/A":
                data.append([tgt_temp, formula_temp + " ".join(spectrum.astype(str))])
            elif special == "Formula":
                data.append([tgt_temp, formula_temp])
            elif special == "Spectrum":
                data.append([tgt_temp, " ".join(spectrum.astype(str))])

    return np.array(data, dtype=object)


def split_train_test_val_prioritized(
    data: pd.DataFrame,
    prioritized_smiles: Set[str],
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # real_test_set: all rows whose smiles appear in gas_tgt
    real_test_set = data[data["smiles"].isin(prioritized_smiles)].copy()
    remaining = data[~data["smiles"].isin(prioritized_smiles)].copy()

    desired_test_n = max(1, int(round(len(data) * test_size)))
    extra_test_n = max(0, desired_test_n - len(real_test_set))

    if extra_test_n <= 0 or len(remaining) == 0:
        extra_test_set = remaining.iloc[0:0].copy()
        train_val_pool = remaining.copy()
    elif extra_test_n >= len(remaining):
        extra_test_set = remaining.copy()
        train_val_pool = remaining.iloc[0:0].copy()
    else:
        train_val_pool, extra_test_set = train_test_split(
            remaining,
            test_size=extra_test_n,
            random_state=random_state,
            shuffle=True,
        )

    test_set = pd.concat([real_test_set, extra_test_set], axis=0)
    test_set = test_set.sample(frac=1, random_state=random_state) if len(test_set) else test_set

    if len(train_val_pool) <= 1:
        train_set = train_val_pool.copy()
        val_set = train_val_pool.iloc[0:0].copy()
    else:
        train_set, val_set = train_test_split(
            train_val_pool,
            test_size=0.1,
            random_state=random_state,
            shuffle=True,
        )

    return train_set, test_set, val_set, real_test_set


def build_test_real_raw_from_gas(
    gas_tgt: Sequence[str],
    gas_src: Sequence[str],
    valid_smiles: Set[str],
) -> np.ndarray:
    if len(gas_tgt) != len(gas_src):
        raise ValueError(
            f"gas_tgt and gas_src length mismatch: {len(gas_tgt)} vs {len(gas_src)}"
        )

    selected_src = [src for smi, src in zip(gas_tgt, gas_src) if smi in valid_smiles]
    return np.array(selected_src, dtype=object)


def write_pairs(path_src: str, path_tgt: str, data: np.ndarray):
    with open(path_src, "w") as f_src, open(path_tgt, "w") as f_tgt:
        for row in data.tolist() if data.size else []:
            f_tgt.write(f"{row[0]}\n")
            f_src.write(f"{row[1]}\n")


def write_lines(path: str, lines: np.ndarray):
    with open(path, "w") as f:
        for line in lines.tolist() if lines.size else []:
            f.write(f"{line}\n")


def save_data(
    train_data: np.ndarray,
    val_data: np.ndarray,
    test_data: np.ndarray,
    test_real_data: np.ndarray,
    test_real_raw_data: np.ndarray,
    path: str,
):
    write_pairs(os.path.join(path, "src-train.txt"), os.path.join(path, "tgt-train.txt"), train_data)
    write_pairs(os.path.join(path, "src-val.txt"), os.path.join(path, "tgt-val.txt"), val_data)
    write_pairs(os.path.join(path, "src-test.txt"), os.path.join(path, "tgt-test.txt"), test_data)
    write_pairs(
        os.path.join(path, "src-test-real.txt"),
        os.path.join(path, "tgt-test-real.txt"),
        test_real_data,
    )
    write_lines(os.path.join(path, "src-test-real_raw.txt"), test_real_raw_data)


augmentation_options: Dict[str, List[AugmentationCallable]] = {
    "N/A": [interpolate_spectrum],
    "smooth": [interpolate_spectrum, augment_smooth],
    "shift_horizontal": [interpolate_spectrum, augment_shift_horizontal],
    "noise_vertical": [interpolate_spectrum, augment_noise],
    "all": [interpolate_spectrum, augment_smooth, augment_shift_horizontal],
}


@click.command()
@click.option("--data_path", required=True, help="Data path (pkl)")
@click.option("--gas_tgt_path", required=True, help="gas_tgt.txt path (smiles)")
@click.option("--gas_src_path", required=True, help="gas_src.txt path (formula | IR raw)")
@click.option("--output_path", required=True, help="Output folder")
@click.option(
    "--n_tokens", default=400, help="Number of tokens to represent the IR spectrum with"
)
@click.option(
    "--window",
    default="full",
    type=click.Choice(["full", "fingerprint", "umir", "merged"]),
    help="What section of the IR spectrum to use",
)
@click.option(
    "--augmentation",
    default="N/A",
    type=click.Choice(["N/A", "smooth", "shift_horizontal", "noise_vertical", "all"]),
    help="Data augmentation techniques",
)
@click.option(
    "--special", default="N/A", type=click.Choice(["N/A", "Formula", "Spectrum"])
)
@click.option("--test_size", default=0.2, type=float, help="Target fraction for test split")
@click.option("--seed", default=42, type=int, help="Random seed")
def main(
    data_path: str,
    gas_tgt_path: str,
    gas_src_path: str,
    output_path: str,
    n_tokens: int,
    window: str,
    augmentation: str,
    special: str,
    test_size: float,
    seed: int,
):
    data = load_data(data_path)
    gas_tgt = load_lines(gas_tgt_path)
    gas_src = load_lines(gas_src_path)

    gas_tgt_set = set(gas_tgt)

    train_set, test_set, val_set, test_real_set = split_train_test_val_prioritized(
        data,
        prioritized_smiles=gas_tgt_set,
        test_size=test_size,
        random_state=seed,
    )

    window_vals = get_window(window, n_tokens)

    train_data = prep_data(
        train_set,
        window_vals,
        augmentation=augmentation_options[augmentation],
        special=special,
    )
    val_data = prep_data(val_set, window_vals, special=special)
    test_data = prep_data(test_set, window_vals, special=special)
    test_real_data = prep_data(test_real_set, window_vals, special=special)

    # src-test-real_raw is extracted directly from gas_src (no normalization)
    valid_smiles = set(test_real_set["smiles"].tolist())
    test_real_raw_data = build_test_real_raw_from_gas(gas_tgt, gas_src, valid_smiles)

    out_save_path = os.path.join(output_path, "data")
    os.makedirs(out_save_path, exist_ok=True)

    save_data(
        train_data,
        val_data,
        test_data,
        test_real_data,
        test_real_raw_data,
        out_save_path,
    )

    click.echo(f"Total pkl rows: {len(data)}")
    click.echo(f"Matched gas_tgt rows in pkl (test-real): {len(test_real_set)}")
    click.echo(f"Final split sizes - train: {len(train_set)}, val: {len(val_set)}, test: {len(test_set)}")
    click.echo(f"Saved files to: {out_save_path}")


if __name__ == "__main__":
    main()
