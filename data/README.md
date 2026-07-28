# Data Layout

No datasets are distributed with this repository. Download the source datasets yourself and prepare model-specific files with the utilities in `base_models/`.

- NIST Chemistry WebBook: https://webbook.nist.gov/chemistry/
- SynSet (IR2Mol release): https://zenodo.org/records/7928396

The example configurations assume the following optional layout after data preparation:

```text
data/
├── nist/
│   ├── ir2mol/
│   ├── patch_transformer/
│   └── coca/
└── synset/
    ├── ir2mol/
    ├── patch_transformer/
    └── coca/
```

Prepare the model-specific train/validation/test inputs, token vocabularies, and raw spectra required by the corresponding configuration. CoCa uses `split.csv`, `vocab.json`, and an optional aligned `src-test_raw.txt`; Patch Transformer uses serialized `.pt` data and vocabulary files.

The exact locations are configuration values, so another layout is equally valid. Do not commit downloaded datasets or derived tensors to the repository.
