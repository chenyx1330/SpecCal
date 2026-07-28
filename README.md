# SpecCal

SpecCal is a training-free, ambiguity-aware candidate calibration framework for infrared spectrum-based molecular structure reconstruction. It refines the candidate set from a pretrained IR-to-molecule base model at test time, without modifying or retraining that model.

SpecCal combines uncertainty-aware local SMILES expansion, Monte Carlo Tree Search (MCTS), Chemprop-IR spectral-consistency rewards, and Maximal Marginal Relevance (MMR) selection to return candidates that are both spectrum-consistent and structurally diverse.

## Repository Layout

```text
SpecCal_repo/
├── speccal_pipeline/        # Unified runner for IR2Mol and Patch Transformer
├── base_models/
│   ├── ir2mol/              # IR2Mol implementation and SpecCal integration
│   ├── patch_transformer/   # Patch Transformer implementation and SpecCal integration
│   └── coca/                # CoCa implementation, training, and SpecCal integration
├── reward_models/
│   └── chemprop_ir/         # Chemprop-IR runtime used by spectral rewards
├── configs/                 # Portable experiment configurations
├── requirements/            # Environment-specific dependencies
├── data/                    # Dataset layout documentation only
└── checkpoints/             # Checkpoint layout documentation only
```

Datasets, model checkpoints, generated predictions, logs, and visualization or analysis scripts are intentionally not included.

## Method

Given the top candidates from a pretrained base model, SpecCal:

1. initializes the MCTS tree with the base model's top SMILES candidates;
2. selects a promising SMILES node from the current tree with the MCTS selection rule;
3. identifies uncertain token positions in that selected SMILES and locally expands it with the frozen base model;
4. evaluates valid expanded candidates by agreement between observed and Chemprop-IR-predicted spectra, then backpropagates the reward through the tree; and
5. repeats selection, expansion, evaluation, and backpropagation until the search budget is exhausted, then applies MMR to produce the final top-k candidates with spectral consistency and structural diversity.

`reward_mode: chem` is the paper setting. `reward_mode: nochem` is the formula-matching ablation and does not require a Chemprop-IR checkpoint.

## Installation

IR2Mol and CoCa were tested with Python 3.10.

```bash
conda create -n speccal_ir python=3.10
conda activate speccal_ir
pip install -r requirements/ir2mol.txt
pip install -e .
```

Patch Transformer uses its original Python 3.9 environment.

```bash
conda create -n speccal_patch python=3.9
conda activate speccal_patch
pip install -r requirements/patch_transformer.txt
pip install -e .
```

## Data And Checkpoints

Download and prepare datasets locally, then place them under the layouts described in [data/README.md](data/README.md). Place pretrained or trained weights under the paths in [checkpoints/README.md](checkpoints/README.md), or update a copied configuration with your own paths.

- NIST Chemistry WebBook: https://webbook.nist.gov/chemistry/
- SynSet used by IR2Mol: https://zenodo.org/records/7928396

## Chemprop-IR Reward Model

The paper uses a pretrained Chemprop-IR model for spectral-consistency rewards. Its checkpoint is not redistributed. To reproduce `reward_mode: chem`, either obtain an available Chemprop-IR checkpoint and place its `.pt` files under `checkpoints/chemprop_ir/`, or train one using the bundled runtime:

```bash
cd reward_models/chemprop_ir
python src/chemprop_wrapper/chemprop_IR/train.py \
  --data_path /path/to/training_data.csv \
  --dataset_type spectra \
  --save_dir /path/to/checkpoints/chemprop_ir
```

## Running IR2Mol And Patch Transformer

Copy the relevant YAML, replace all paths under `data/` and `checkpoints/`, then select the desired stages.

```bash
cp configs/ir2mol_nist.example.yaml configs/ir2mol_nist.yaml
python -m speccal_pipeline --config configs/ir2mol_nist.yaml --print-summary

cp configs/patch_transformer_nist.example.yaml configs/patch_transformer_nist.yaml
python -m speccal_pipeline --config configs/patch_transformer_nist.yaml --print-summary
```

The YAML configurations share three independently selectable stages:

- `run.train`: train or fine-tune the selected base model;
- `run.test_direct`: run ordinary candidate generation; and
- `run.test_speccal`: calibrate those candidates with SpecCal.

All generated artifacts are written below `outputs/`, which is ignored by Git.

## Running CoCa

Use the included script to train a CoCa base model. It writes only the best validation checkpoint.

```bash
cd base_models/coca
python train.py \
  --split-csv ../../data/nist/coca/split.csv \
  --vocab ../../data/nist/coca/vocab.json \
  --output ../../checkpoints/coca/nist.pt
```

Copy and edit the CoCa JSON, then run its SpecCal calibration entry point from the CoCa directory.

```bash
cp configs/coca_nist.example.json configs/coca_nist.json
cd base_models/coca
python mcts_predict.py --config_json ../../configs/coca_nist.json

cp ../../configs/coca_synset.example.json ../../configs/coca_synset.json
python mcts_predict.py --config_json ../../configs/coca_synset.json
```

## Example Configurations

| File | Base model | Dataset setting |
| --- | --- | --- |
| `configs/ir2mol_nist.example.yaml` | IR2Mol | NIST fine-tuning and evaluation |
| `configs/ir2mol_synset.example.yaml` | IR2Mol | SynSet pretraining and evaluation |
| `configs/patch_transformer_nist.example.yaml` | Patch Transformer | NIST fine-tuning and evaluation |
| `configs/patch_transformer_synset.example.yaml` | Patch Transformer | SynSet pretraining and evaluation |
| `configs/coca_nist.example.json` | CoCa | NIST calibration |
| `configs/coca_synset.example.json` | CoCa | SynSet calibration |

## Citation

```bibtex
@article{anonymous2027speccal,
  title   = {SpecCal: Ambiguity-Aware Candidate Calibration for Infrared Spectrum-Based Molecular Structure Reconstruction},
  author  = {Anonymous},
  journal = {under review},
  year    = {2027}
}
```

## References

This repository includes adapted code from the following projects. Please cite the corresponding papers and repositories when using their base models or reward model.

- IR2Mol: https://github.com/rxn4chemistry/rxn-ir-to-structure
- Patch Transformer: https://wenjin886.github.io/PatchBasedSelfAttention/
- CoCa-pytorch: https://github.com/lucidrains/CoCa-pytorch
- Chemprop-IR: https://github.com/gfm-collab/chemprop-IR

The retained upstream license files are `base_models/ir2mol/LICENSE` and `reward_models/chemprop_ir/LICENSE.txt`.
