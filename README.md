<div align="center">

# SpecCal

**Ambiguity-Aware Candidate Calibration for Infrared Spectrum-Based Molecular Structure Reconstruction**

Yixuan Chen · Bo Liu · Yusen Tan · Guokun Yang · Wenjie Du · Jun Xia

**KDD ’27** · [Paper DOI](https://doi.org/10.1145/3862868.3871702) · [Quick start](#quick-start) · [Citation](#citation)

<p>
  <img src="assets/speccal-hero-v2.webp" width="900" alt="SpecCal workflow showing an observed infrared spectrum, base candidates, Monte Carlo tree search with spectral scoring, and a calibrated top-k shortlist.">
  <br><sub>Concept illustration. Spectra and molecular structures are schematic.</sub>
</p>

</div>

SpecCal refines the candidate molecules proposed by a pretrained infrared (IR) spectrum-to-structure model. At inference time, it uses spectral agreement to rerank existing candidates and search for plausible alternatives. The base model stays frozen throughout calibration.

## How it works

```mermaid
flowchart LR
    A["Observed IR spectrum"] --> B["Base model candidates"]
    B --> C["Monte Carlo tree search"]
    A --> D["Spectral consistency"]
    D --> C
    C --> E["Calibrated top-k candidates"]
```

1. **Generate candidates.** Start from the base model's candidate SMILES.
2. **Explore local edits.** Use Monte Carlo tree search (MCTS) to expand uncertain token positions with the frozen base model.
3. **Score spectral agreement.** Predict the IR spectrum of each valid candidate with Chemprop-IR and compare it with the observed spectrum.
4. **Select the final list.** Use maximal marginal relevance (MMR) to balance spectral consistency with structural diversity.

## Quick start

### 1. Set up the environment

Clone the repository and run the commands below from its root. Use a separate Conda environment for each dependency set. The install snippets use Bash.

```bash
git clone https://github.com/chenyx1330/SpecCal.git
cd SpecCal
```

<details open>
<summary><strong>IR2Mol and CoCa</strong> · Python 3.10</summary>

The current requirements file pins Torch 2.5.1 and TorchAudio 2.2.0, which require different Torch versions. The command below installs the matching TorchAudio 2.5.1 release while keeping the other pins. It also installs <code>tensorboardX</code>, which the bundled Chemprop-IR runtime imports.

```bash
conda create -n speccal-ir python=3.10
conda activate speccal-ir
python -m pip install -r <(sed 's/^torchaudio==2\.2\.0.*/torchaudio==2.5.1/' requirements/ir2mol.txt) tensorboardX
```

</details>

<details>
<summary><strong>Patch Transformer</strong> · Python 3.9</summary>

```bash
conda create -n speccal-patch python=3.9
conda activate speccal-patch
python -m pip install -r requirements/patch_transformer.txt tensorboardX
```

</details>

### 2. Prepare data and checkpoints

Download the source data and prepare the model-specific inputs. Use the example configuration for the exact filenames and split. Keep each test set's spectra, reference structures, and any precomputed predictions in the same sample order.

| Benchmark | Source |
| --- | --- |
| NIST | [NIST Chemistry WebBook](https://webbook.nist.gov/chemistry/) |
| SynSet | [Simulated IR spectra released with IR2Mol](https://zenodo.org/records/7928396) |

The [data layout](data/README.md) describes the expected inputs. The [checkpoint layout](checkpoints/README.md) shows where to place base model weights. Datasets and model checkpoints are prepared locally and are distributed by their respective sources where available.

#### Chemprop-IR checkpoint

For spectral scoring, place your compatible Chemprop-IR checkpoint (`.pt`) directly in `checkpoints/chemprop_ir/`. If you use an ensemble, place its `.pt` files in the same directory. See the upstream project for training code and instructions. [Chemprop-IR](https://github.com/gfm-collab/chemprop-IR)

### 3. Run SpecCal

| Base model | NIST example | SynSet example |
| --- | --- | --- |
| IR2Mol | [YAML](configs/ir2mol_nist.example.yaml) | [YAML](configs/ir2mol_synset.example.yaml) |
| Patch Transformer | [YAML](configs/patch_transformer_nist.example.yaml) | [YAML](configs/patch_transformer_synset.example.yaml) |
| CoCa | [JSON](configs/coca_nist.example.json) | [JSON](configs/coca_synset.example.json) |

#### IR2Mol and Patch Transformer

Copy the corresponding YAML into `configs/` and update its paths for your local inputs and checkpoints. Relative YAML paths are resolved from the configuration directory.

```bash
cp configs/ir2mol_nist.example.yaml configs/ir2mol_nist.yaml
# Edit configs/ir2mol_nist.yaml before running.
python -m speccal_pipeline --config configs/ir2mol_nist.yaml --print-summary
```

For Patch Transformer, use its YAML and activate the `speccal-patch` environment. The example configurations enable both baseline prediction (`run.test_direct`) and SpecCal calibration (`run.test_speccal`). Enable `run.train` when you need to train or fine-tune the base model. For IR2Mol, supplying `ir2mol.speccal.initial_predictions_file` lets you reuse existing base predictions with `run.test_direct: false`.

The runner writes `run_summary.json` under `output_dir`, with paths to the generated predictions and metrics for each enabled evaluation stage.

#### CoCa

Copy and edit the corresponding JSON from the repository root, then launch from `base_models/coca/`. The relative paths inside the JSON assume that working directory.

```bash
cp configs/coca_nist.example.json configs/coca_nist.json
# Edit configs/coca_nist.json before running.
cd base_models/coca
python mcts_predict.py --config_json ../../configs/coca_nist.json
```

The run saves `mcts_run_summary.json` and `metrics.json` under the configured output directory. If you need to train the CoCa base model, run the following from the same directory.

```bash
python train.py \
  --split-csv ../../data/nist/coca/split.csv \
  --vocab ../../data/nist/coca/vocab.json \
  --output ../../checkpoints/coca/nist.pt
```

## Repository structure

| Directory | Contents |
| --- | --- |
| [`speccal_pipeline/`](speccal_pipeline/) | Unified runner and adapters for IR2Mol and Patch Transformer |
| [`base_models/`](base_models/) | Base model code, data preparation utilities, and model-specific SpecCal integrations |
| [`reward_models/chemprop_ir/`](reward_models/chemprop_ir/) | Chemprop-IR runtime used for spectral scoring |
| [`configs/`](configs/) | Examples for the NIST and SynSet settings |
| [`requirements/`](requirements/) | Dependency lists for the model environments |

## Citation

If you use SpecCal in your research, please cite the paper.

```bibtex
@inproceedings{chen2027speccal,
  author    = {Chen, Yixuan and Liu, Bo and Tan, Yusen and Yang, Guokun and Du, Wenjie and Xia, Jun},
  title     = {{SpecCal}: Ambiguity-Aware Candidate Calibration for Infrared Spectrum-Based Molecular Structure Reconstruction},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1},
  year      = {2027},
  publisher = {Association for Computing Machinery},
  isbn      = {979-8-4007-3134-1},
  doi       = {10.1145/3862868.3871702},
  url       = {https://doi.org/10.1145/3862868.3871702}
}
```

### Upstream work

Please also cite the relevant upstream work when using a base model or the spectral reward model.

| Component | Reference | Project |
| --- | --- | --- |
| IR2Mol | [Alberts et al., 2024](https://doi.org/10.1038/s42004-024-01341-w) | [rxn-ir-to-structure](https://github.com/rxn4chemistry/rxn-ir-to-structure) |
| Patch Transformer | [Wu et al., 2025](https://doi.org/10.1021/acs.jpca.4c05665) | [Patch-Based Self-Attention](https://wenjin886.github.io/PatchBasedSelfAttention/) |
| CoCa-based IR-to-structure model | [Zhang and Ha, 2026](https://doi.org/10.1021/acs.jcim.5c01834) | [CoCa-pytorch](https://github.com/lucidrains/CoCa-pytorch) |
| Chemprop-IR | [McGill et al., 2021](https://doi.org/10.1021/acs.jcim.1c00055) | [chemprop-IR](https://github.com/gfm-collab/chemprop-IR) |

## Licensing

SpecCal's original source code does not currently have a repository-wide software license. The paper is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Datasets and model checkpoints are subject to the terms of their providers.

See [Third-party notices](THIRD_PARTY_NOTICES.md) for the licenses and copyright notices of bundled or adapted components. Redistribution terms for code sourced from PatchBasedSelfAttention are pending confirmation.
