# Third-party notices

This file identifies upstream code included or adapted in SpecCal and points to the applicable notices. The research references are listed in the [README](README.md#upstream-work).

| Upstream project | Location in SpecCal | License notice |
| --- | --- | --- |
| [IR2Mol](https://github.com/rxn4chemistry/rxn-ir-to-structure) | [`base_models/ir2mol/`](base_models/ir2mol/) | [MIT](base_models/ir2mol/LICENSE) |
| [Chemprop-IR](https://github.com/gfm-collab/chemprop-IR) | [`reward_models/chemprop_ir/`](reward_models/chemprop_ir/) | [MIT](reward_models/chemprop_ir/LICENSE.txt) |
| [CoCa-pytorch](https://github.com/lucidrains/CoCa-pytorch) | [`base_models/coca/utils/model.py`](base_models/coca/utils/model.py) | [MIT](third_party/licenses/CoCa-pytorch.txt) |
| [vit-pytorch](https://github.com/lucidrains/vit-pytorch) | [`base_models/coca/utils/vit.py`](base_models/coca/utils/vit.py) | [MIT](third_party/licenses/vit-pytorch.txt) |
| [calc-ir-spectra-from-lammps](https://github.com/EfremBraun/calc-ir-spectra-from-lammps) | [`gen_spectrum.py`](base_models/ir2mol/src/IR2mol_wrapper/scripts/gen_spectrum.py) in IR2Mol | [MIT](third_party/licenses/calc-ir-spectra-from-lammps.txt) |
| [SMILES-enumeration](https://github.com/EBjerrum/SMILES-enumeration) and [Keras 1.2.2](https://github.com/keras-team/keras/tree/1.2.2) | [`SmilesEnumerator.py`](base_models/patch_transformer/code/utils/SmilesEnumerator.py) | [SMILES-enumeration MIT](third_party/licenses/SMILES-enumeration.txt) and [Keras 1.2.2 MIT](third_party/licenses/Keras-1.2.2.txt) |

The [PatchBasedSelfAttention repository](https://github.com/wenjin886/PatchBasedSelfAttention) is cited for the Patch Transformer base model. Redistribution terms for the code sourced from that repository have yet to be confirmed. The notices above apply to their respective components.
