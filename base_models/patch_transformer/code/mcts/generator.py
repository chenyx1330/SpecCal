"""
PatchBasedGenerator
===================
Wraps the Patch Transformer encoder-decoder for MCTS use.

Public API:
  encode(spectrum_raw, formula_str)        -> (memory, src_mask)
  beam_search(memory, src_mask, ...)       -> List[str]  (initial candidates)
  resample_and_complete(memory, src_mask,  -> List[dict] (MCTS expansion)
      parent_smiles, num_pos, ...)
  compute_log_prob(memory, src_mask,       -> float      (reward)
      smiles)
"""

import os
import sys
import argparse
import re
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import interpolate

# ---------------------------------------------------------------------------
# Make sure the code root is on sys.path so sibling packages are importable.
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE_ROOT = os.path.dirname(_HERE)
if _CODE_ROOT not in sys.path:
    sys.path.insert(0, _CODE_ROOT)

from model import (              # noqa: E402
    EmbedPatchAttention,
    SpecDirectEmbed,
    make_model_onlySpec,
    make_model_withFormula,
)
from utils.DatasetDataLoader import (  # noqa: E402
    norm_spectrum,
    split_formula,
    split_smiles,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def subsequent_mask(size: int) -> torch.Tensor:
    """Upper-triangular mask (future positions are False)."""
    attn_shape = (1, size, size)
    m = torch.triu(torch.ones(attn_shape), diagonal=1).type(torch.uint8)
    return m == 0


def preprocess_spectrum(spectrum_raw: List[float], spec_len: int) -> np.ndarray:
    """Interpolate a raw variable-length spectrum to *spec_len* uniformly-spaced
    points in [400, 3980] cm⁻¹, then normalise to [0, 99]."""
    orig_x = np.arange(400, 3982, 2)
    new_x = np.linspace(400, 3980, spec_len)
    arr = np.array(spectrum_raw, dtype=np.float64)
    intp = interpolate.interp1d(orig_x, arr, bounds_error=False, fill_value=0.0)
    spec = intp(new_x)
    return norm_spectrum(spec)


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class PatchBasedGenerator:
    """Encoder-decoder wrapper for the Patch Transformer model.

    Parameters
    ----------
    model_path : str
        Path to ``*.pt`` (state-dict) or ``*.tar`` (checkpoint with
        ``model_state_dict`` key).
    vocab_smiles_path : str
        Path to ``vocab_smiles.pt`` saved by ``build_vocab``.
    spec_len : int
        Number of spectral points (must match training config).
    patch_len : int
        Patch length for ``EmbedPatchAttention``.
    spec_mask_len : int
        ``spec_len // patch_len``.
    formula : bool
        Whether to use molecular formula as an additional encoder input.
    vocab_formula_path : str
        Required when ``formula=True``.
    device : str or None
        ``"cuda"`` / ``"cpu"`` / ``None`` (auto-detect).
    """

    def __init__(
        self,
        model_path: str,
        vocab_smiles_path: str,
        spec_len: int = 3200,
        patch_len: int = 64,
        spec_mask_len: int = 50,
        d_model: int = 512,
        num_heads: int = 8,
        layer_num: int = 4,
        d_ff: int = 2048,
        dropout: float = 0.1,
        formula: bool = True,
        vocab_formula_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.spec_len = spec_len
        self.spec_mask_len = spec_mask_len
        self.formula = formula
        self._model_hparams = {
            "spec_len": spec_len,
            "patch_len": patch_len,
            "d_model": d_model,
            "num_heads": num_heads,
            "layer_num": layer_num,
            "d_ff": d_ff,
            "dropout": dropout,
        }

        # ---- Vocabularies ------------------------------------------------
        self.smiles_vocab = torch.load(vocab_smiles_path, map_location="cpu") 
        self.formula_vocab = None
        if formula:
            assert vocab_formula_path, "vocab_formula_path is required when formula=True"
            self.formula_vocab = torch.load(vocab_formula_path, map_location="cpu")

        _stoi = self.smiles_vocab.get_stoi()
        self.bos_idx = _stoi["<s>"]
        self.eos_idx = _stoi["</s>"]
        self.pad_idx = _stoi["<blank>"]
        self.unk_idx = _stoi.get("<unk>", self.pad_idx)
        self.itos = self.smiles_vocab.get_itos()
        self._invalid_token_ids = [
            _stoi[tok]
            for tok in ["<s>", "<unk>", "<blank>", "averyunlikelytoken0", "averyunlikelytoken1"]
            if tok in _stoi
        ]

        # ---- Build model -------------------------------------------------
        self.model = self._build_model(self.formula)

        ckpt = torch.load(model_path, map_location=self.device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif isinstance(ckpt, dict) and "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt

        ckpt_uses_formula = any(k.startswith("src_embed.formula_embed.") for k in state_dict.keys())
        if ckpt_uses_formula and not self.formula:
            if self.formula_vocab is None:
                assert vocab_formula_path, "vocab_formula_path is required for formula checkpoints"
                self.formula_vocab = torch.load(vocab_formula_path, map_location="cpu")
            self.formula = True
            self.model = self._build_model(self.formula)
            print("[Generator] Auto-switched to formula-conditioned architecture based on checkpoint keys.")
        elif (not ckpt_uses_formula) and self.formula:
            self.formula = False
            self.model = self._build_model(self.formula)
            print("[Generator] Auto-switched to only-spec architecture based on checkpoint keys.")

        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        print(f"[Generator] Model loaded from {model_path} on {self.device}")
    #建立模型
    def _build_model(self, use_formula: bool):
        spec_embed = EmbedPatchAttention(
            spec_len=self._model_hparams["spec_len"],
            patch_len=self._model_hparams["patch_len"],
            d_model=self._model_hparams["d_model"],
            src_vocab=100,
        )
        
        #带formula
        if use_formula:
            return make_model_withFormula(
                spec_embed=spec_embed,
                formula_vocab=len(self.formula_vocab),
                tgt_vocab=len(self.smiles_vocab),
                d_model=self._model_hparams["d_model"],
                h=self._model_hparams["num_heads"],
                N=self._model_hparams["layer_num"],
                d_ff=self._model_hparams["d_ff"],
                dropout=self._model_hparams["dropout"],
            )
        return make_model_onlySpec(
            tgt_vocab=len(self.smiles_vocab),
            src_embed=spec_embed,
            d_model=self._model_hparams["d_model"],
            h=self._model_hparams["num_heads"],
            N=self._model_hparams["layer_num"],
            d_ff=self._model_hparams["d_ff"],
            dropout=self._model_hparams["dropout"],
        )

    # ------------------------------------------------------------------
    # Public: encode
    # ------------------------------------------------------------------
    #对ir formula原序列进行encode
    def encode(
        self,
        spectrum_raw: List[float],
        formula_str: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a single spectrum (and optionally formula).

        Returns
        -------
        memory : Tensor [1, src_len, d_model]
        src_mask : Tensor [1, 1, src_len]
        """
        spec_arr = preprocess_spectrum(spectrum_raw, self.spec_len)
        spec_t = torch.tensor(spec_arr, dtype=torch.float).unsqueeze(0).to(self.device)

        with torch.no_grad():
            if self.formula and formula_str:
                f_ids = self._tokenize_formula(formula_str)
                f_t = torch.tensor([f_ids], dtype=torch.long, device=self.device)
                f_mask = (f_t != self.pad_idx).unsqueeze(-2)
                spec_mask = torch.ones(
                    1, 1, self.spec_mask_len, dtype=torch.bool, device=self.device
                )
                src_mask = torch.cat((f_mask, spec_mask), dim=-1)
                memory = self.model.encode(f_t, spec_t, src_mask)
            else:
                src_mask = torch.ones(
                    1, 1, self.spec_mask_len, dtype=torch.bool, device=self.device
                )
                memory = self.model.encode(spec_t, src_mask)

        return memory, src_mask

    def get_logits(
        self,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_tensor: torch.Tensor,
    ) -> torch.Tensor:
        """Get full-sequence logits under teacher forcing.

        Parameters
        ----------
        tgt_tensor : Tensor [1, L]
            Must include BOS and EOS.
        """
        tgt_in = tgt_tensor[:, :-1]
        with torch.no_grad():
            tgt_mask = subsequent_mask(tgt_in.size(1)).to(self.device)
            if self.formula:
                out = self.model.decode(memory, tgt_in, tgt_mask, src_mask)
            else:
                out = self.model.decode(memory, tgt_in, tgt_mask)
            logits = self.model.generator(out)
        return logits

    # ------------------------------------------------------------------
    # Public: resample_and_complete  (MCTS expansion)
    # ------------------------------------------------------------------

    def resample_and_complete(
        self,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        parent_smiles: str,
        formula_str: Optional[str] = None,
        num_pos: int = 1,
        num_sample: int = 2,
        temperature: float = 1.2,
        max_len: int = 60,
        max_extra_tokens: int = 20,
        position_penalty_weight: float = 0.2,
    ) -> List[Dict]:
        """Compatibility wrapper: same behavior as generator_new.resample_and_complete1."""
        return self.resample_and_complete1(
            memory=memory,
            src_mask=src_mask,
            parent_smiles=parent_smiles,
            formula_str=formula_str,
            num_pos=num_pos,
            num_sample=num_sample,
            max_len=max_len,
            temperature=temperature,
            max_extra_tokens=max_extra_tokens,
            position_penalty_weight=position_penalty_weight,
        )

    def resample_and_complete1(
        self,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        parent_smiles: str,
        formula_str: Optional[str] = None,
        num_pos: int = 1,
        num_sample: int = 2,
        max_len: int = 60,
        temperature: float = 1.0,
        max_extra_tokens: int = 20,
        position_penalty_weight: float = 0.2,
    ) -> List[Dict]:
        """Aligned with generator_new.resample_and_complete1.

        1) score = confidence + position_penalty and select lowest num_pos positions.
        2) For each position, sample num_sample unique tokens from position logits.
        3) Autoregressively complete each sampled branch.
        """
        try:
            token_ids = self._tokenize_smiles(parent_smiles)
        except Exception:
            return []
        if len(token_ids) == 0:
            return []

        full_ids = [self.bos_idx] + token_ids + [self.eos_idx]
        tgt_tensor = torch.tensor([full_ids], dtype=torch.long, device=self.device)
        formula_for_mask = self._parse_formula_elements(formula_str)
        disallowed_token_ids = self._get_disallowed_token_ids(formula_for_mask)

        with torch.no_grad():
            logits = self.get_logits(memory, src_mask, tgt_tensor)
            probs = F.softmax(logits, dim=-1)
            confidence = probs.max(dim=-1).values  # [1, L] 置信度， 最大概率

        labels = tgt_tensor[:, 1:]
        pad_mask = labels.eq(self.pad_idx)
        valid_mask = ~pad_mask
        valid_count = int(valid_mask.sum().item())
        if valid_count == 0:
            return []

        rel_pos = torch.arange(confidence.size(1), device=confidence.device, dtype=confidence.dtype)
        if confidence.size(1) > 1:
            rel_pos = rel_pos / float(confidence.size(1) - 1)
        else:
            rel_pos = rel_pos * 0.0

        penalty = float(position_penalty_weight) * rel_pos.unsqueeze(0)
        score = confidence + penalty
        score = score.masked_fill(pad_mask, 1e9)

        pick_pos = min(max(1, int(num_pos)), valid_count)
        sorted_rel_pos = torch.argsort(score[0], descending=False)
        target_positions = [int(idx.item()) + 1 for idx in sorted_rel_pos[:pick_pos]]

        results: List[Dict] = []
        for target_pos in target_positions:
            pos0 = target_pos - 1
            # Reuse teacher-forcing logits already computed above to avoid
            # an extra decode call per selected position.
            logits_at_pos = logits[0, pos0]
            sampled = self._sample_tokens_from_logits(
                logits_at_pos=logits_at_pos,
                num_sample=num_sample,
                temperature=temperature,
                disallowed_token_ids=disallowed_token_ids,
            )
            if sampled is None:
                continue

            sampled_tokens, sampled_probs = sampled
            generated_batch = self._complete_from_tokens_batched(
                memory=memory,
                src_mask=src_mask,
                prefix_ids=full_ids[:target_pos],
                sampled_tokens=[int(tok) for tok in sampled_tokens],
                temperature=temperature,
                max_len=max_len,
                max_extra_tokens=max_extra_tokens,
                disallowed_token_ids=disallowed_token_ids,
            )

            for generated_ids, tok, tok_prob in zip(generated_batch, sampled_tokens, sampled_probs):

                smiles_str, smiles_tok = self._ids_to_smiles(generated_ids)
                results.append(
                    {
                        "smiles": smiles_str,
                        "smiles_tokenized": smiles_tok,
                        "target_pos": target_pos,
                        "sampled_token_id": int(tok),
                        "sampled_token": self.itos[int(tok)],
                        "sampled_token_prob": float(tok_prob),
                        "position_confidence_max_prob": float(confidence[0, pos0].item()),
                        "position_penalty": float(penalty[0, pos0].item()),
                        "position_score": float(score[0, pos0].item()),
                    }
                )

        return results

    def get_position_probabilities(
        self,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        smiles: str,
        top_k: int = 10,
    ) -> List[Dict]:
        """Return per-position probability info under teacher forcing.

        Position index is 1-based on token sequence after BOS.
        """
        token_ids = self._tokenize_smiles(smiles)
        if not token_ids:
            return []

        full_ids = [self.bos_idx] + token_ids + [self.eos_idx]
        tgt_in = torch.tensor([full_ids[:-1]], dtype=torch.long, device=self.device)
        labels = torch.tensor(full_ids[1:], dtype=torch.long, device=self.device)

        with torch.no_grad():
            tgt_mask = subsequent_mask(tgt_in.size(1)).to(self.device)
            if self.formula:
                out = self.model.decode(memory, tgt_in, tgt_mask, src_mask)
            else:
                out = self.model.decode(memory, tgt_in, tgt_mask)
            step_logits = self.model.generator(out)[0]  # [L, V]
            probs = F.softmax(step_logits, dim=-1)

        k = max(1, int(top_k))
        top_probs, top_ids = torch.topk(probs, k=min(k, probs.size(-1)), dim=-1)

        rows: List[Dict] = []
        for pos0 in range(probs.size(0)):
            tgt_id = int(labels[pos0].item())
            topk_list = [
                {
                    "token_id": int(tok_id.item()),
                    "token": self.itos[int(tok_id.item())],
                    "prob": float(tok_prob.item()),
                }
                for tok_prob, tok_id in zip(top_probs[pos0], top_ids[pos0])
            ]
            rows.append(
                {
                    "target_pos": pos0 + 1,
                    "target_token_id": tgt_id,
                    "target_token": self.itos[tgt_id],
                    "target_token_prob": float(probs[pos0, tgt_id].item()),
                    "max_token_id": int(top_ids[pos0, 0].item()),
                    "max_token": self.itos[int(top_ids[pos0, 0].item())],
                    "max_prob": float(top_probs[pos0, 0].item()),
                    "topk": topk_list,
                }
            )

        return rows


    def _sample_tokens_from_logits(
        self,
        logits_at_pos: torch.Tensor,
        num_sample: int,
        temperature: float,
        disallowed_token_ids: Optional[List[int]] = None,
    ) -> Optional[Tuple[List[int], List[float]]]:
        """Sample token ids from one-step logits and return ids with probs."""
        blocked_ids = disallowed_token_ids or []
        if temperature is None or temperature <= 0:
            logits = logits_at_pos.clone()
            if self._invalid_token_ids:
                logits[self._invalid_token_ids] = -1e9
            if blocked_ids:
                logits[blocked_ids] = -1e9
            valid_cnt = int((logits > -1e8).sum().item())
            if valid_cnt <= 0:
                return None
            pick_k = min(int(num_sample), valid_cnt)
            sampled_tensor = torch.argsort(logits, descending=True)[:pick_k]
            probs = F.softmax(logits, dim=-1)
        else:
            temp = max(float(temperature), 1e-6)
            probs = F.softmax(logits_at_pos / temp, dim=-1)
            self._apply_invalid_token_mask(probs)
            if blocked_ids:
                probs[blocked_ids] = 0
            available = int((probs > 0).sum().item())
            if available <= 0:
                return None
            pick_k = min(int(num_sample), available)
            sampled_tensor = torch.multinomial(probs, num_samples=pick_k, replacement=False)

        sampled_ids = [int(x) for x in sampled_tensor.tolist()]
        sampled_probs = [float(probs[x].item()) for x in sampled_ids]
        return sampled_ids, sampled_probs

    def _complete_from_tokens_batched(
        self,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        prefix_ids: List[int],
        sampled_tokens: List[int],
        temperature: float,
        max_len: int,
        max_extra_tokens: int,
        disallowed_token_ids: Optional[List[int]] = None,
    ) -> List[List[int]]:
        """Batch-complete multiple sampled branches from the same prefix."""
        if not sampled_tokens:
            return []
        blocked_ids = disallowed_token_ids or []

        generated_batch: List[List[int]] = [
            list(prefix_ids) + [int(tok)] for tok in sampled_tokens
        ]
        done = [int(tok) == self.eos_idx for tok in sampled_tokens]

        remain_by_len = max(0, int(max_len) - (len(prefix_ids) + 1))
        remain_by_extra = max(0, int(max_extra_tokens))
        decode_steps = min(remain_by_len, remain_by_extra)
        if decode_steps <= 0 or all(done):
            return generated_batch

        batch_size = len(generated_batch)
        if memory.size(0) == 1 and batch_size > 1:
            memory_batch = memory.expand(batch_size, *memory.shape[1:])
        else:
            memory_batch = memory

        if self.formula:
            if src_mask.size(0) == 1 and batch_size > 1:
                src_mask_batch = src_mask.expand(batch_size, *src_mask.shape[1:])
            else:
                src_mask_batch = src_mask

        with torch.no_grad():
            for _ in range(decode_steps):
                if all(done):
                    break

                lengths = [len(seq) for seq in generated_batch]
                max_cur_len = max(lengths)
                ys = torch.full(
                    (batch_size, max_cur_len),
                    fill_value=self.pad_idx,
                    dtype=torch.long,
                    device=self.device,
                )
                for i, seq in enumerate(generated_batch):
                    ys[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)

                tgt_mask = subsequent_mask(ys.size(1)).to(self.device)
                if self.formula:
                    out = self.model.decode(memory_batch, ys, tgt_mask, src_mask_batch)
                else:
                    out = self.model.decode(memory_batch, ys, tgt_mask)

                last_positions = torch.tensor(
                    [l - 1 for l in lengths], dtype=torch.long, device=self.device
                )
                row_idx = torch.arange(batch_size, device=self.device)
                last_hidden = out[row_idx, last_positions]
                next_logits = self.model.generator(last_hidden)

                if temperature is None or temperature <= 0:
                    logits_for_pick = next_logits.clone()
                    if self._invalid_token_ids:
                        logits_for_pick[:, self._invalid_token_ids] = -1e9
                    if blocked_ids:
                        logits_for_pick[:, blocked_ids] = -1e9
                    next_ids = torch.argmax(logits_for_pick, dim=-1).tolist()
                else:
                    temp = max(float(temperature), 1e-6)
                    probs = F.softmax(next_logits / temp, dim=-1)
                    self._apply_invalid_token_mask(probs)
                    if blocked_ids:
                        probs[:, blocked_ids] = 0
                    next_ids = []
                    for i in range(batch_size):
                        if done[i]:
                            next_ids.append(self.eos_idx)
                            continue
                        p = probs[i]
                        if float(p.sum()) <= 0:
                            p = F.softmax(next_logits[i] / temp, dim=-1)
                        next_ids.append(int(torch.multinomial(p, num_samples=1).item()))

                for i, nid in enumerate(next_ids):
                    if done[i]:
                        continue
                    generated_batch[i].append(int(nid))
                    if int(nid) == self.eos_idx:
                        done[i] = True

        return generated_batch

    def _parse_formula_elements(self, formula_str: Optional[str]) -> Optional[Set[str]]:
        """Parse unique element symbols from a molecular formula string."""
        if formula_str is None:
            return None
        compact = "".join(str(formula_str).split())
        if not compact:
            return None
        matches = re.findall(r"([A-Z][a-z]?)\d*", compact)
        if not matches:
            return None
        return set(matches)

    def _token_to_elements(self, token: str) -> Set[str]:
        """Map one SMILES token to the set of chemical elements it may express."""
        simple_map = {
            "B": {"B"},
            "C": {"C"},
            "N": {"N"},
            "O": {"O"},
            "P": {"P"},
            "S": {"S"},
            "F": {"F"},
            "Cl": {"Cl"},
            "Br": {"Br"},
            "I": {"I"},
            "c": {"C"},
            "n": {"N"},
            "o": {"O"},
            "s": {"S"},
            "p": {"P"},
        }
        if token in simple_map:
            return simple_map[token]

        # Parse bracket tokens like [O-], [nH], [18O], [P+].
        if token.startswith("[") and token.endswith("]"):
            inner = token[1:-1]
            elements: Set[str] = set()
            for sym in re.findall(r"Cl|Br|[A-Z][a-z]?|[cnosp]", inner):
                if sym == "c":
                    elements.add("C")
                elif sym == "n":
                    elements.add("N")
                elif sym == "o":
                    elements.add("O")
                elif sym == "s":
                    elements.add("S")
                elif sym == "p":
                    elements.add("P")
                else:
                    elements.add(sym)
            return elements

        return set()

    def _get_disallowed_token_ids(self, allowed_elements: Optional[Set[str]]) -> List[int]:
        """Build token-id mask for elements outside formula constraint."""
        if not allowed_elements:
            return []
        blocked: List[int] = []
        for tok_id, tok in enumerate(self.itos):
            elems = self._token_to_elements(tok)
            if elems and any(elem not in allowed_elements for elem in elems):
                blocked.append(tok_id)
        return blocked

    def _apply_invalid_token_mask(self, probs: torch.Tensor) -> None:
        """Zero out tokens that are always invalid for sampling."""
        for tok_id in self._invalid_token_ids:
            if probs.dim() == 1:
                probs[tok_id] = 0
            else:
                probs[0, tok_id] = 0
    
    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _tokenize_smiles(self, smiles: str) -> List[int]:
        tokens = split_smiles(smiles)
        stoi = self.smiles_vocab.get_stoi()
        return [stoi.get(t, self.unk_idx) for t in tokens]

    def _tokenize_formula(self, formula_str: str) -> List[int]:
        tokens = split_formula(formula_str)
        stoi = self.formula_vocab.get_stoi()
        return [stoi.get(t, self.unk_idx) for t in tokens]

    def _ids_to_smiles(self, ids: List[int]) -> Tuple[str, str]:
        """Convert token IDs (including BOS) to (canonical_str, tokenised_str)."""
        tokens = []
        for idx in ids[1:]:   # skip BOS
            tok = self.itos[idx]
            if tok == "</s>":
                break
            if tok in ("<s>", "<blank>", "<unk>"):
                continue
            tokens.append(tok)
        return "".join(tokens), " ".join(tokens)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Debug PatchBasedGenerator resample_and_complete")
    parser.add_argument("--model_path", default='../run/exp1/model/EPOCH_final.pt', help="Path to trained model checkpoint")
    parser.add_argument("--vocab_smiles_path", default='../run/exp1/vocab/vocab_smiles.pt', help="Path to vocab_smiles.pt")
    parser.add_argument("--vocab_formula_path", default='../run/exp1/vocab/vocab_formula.pt', help="Path to vocab_formula.pt (needed when --formula)")
    parser.add_argument("--formula", action="store_true", help="Use formula-conditioned model")
    parser.add_argument("--test_pt", default='../run/exp1/data/test_set.pt', help="Path to test.pt containing formula/smiles/spectra")
    parser.add_argument("--case_index", type=int, default=0, help="Sample index in test.pt (default first case)")
    parser.add_argument("--spec_len", type=int, default=3200)
    parser.add_argument("--patch_len", type=int, default=64)
    parser.add_argument("--spec_mask_len", type=int, default=50)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--layer_num", type=int, default=4)
    parser.add_argument("--d_ff", type=int, default=2048)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num_pos", type=int, default=1)
    parser.add_argument("--n_samples", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=1.2)
    parser.add_argument("--max_len", type=int, default=60)
    parser.add_argument("--topk_probs", type=int, default=5, help="Top-k probabilities to print for each target position")
    parser.add_argument("--target_pos", type=int, default=1, help="1-based target position for fixed-position resampling")
    args = parser.parse_args()

    if args.formula and not args.vocab_formula_path:
        raise ValueError("--vocab_formula_path is required when --formula is set")

    gen = PatchBasedGenerator(
        model_path=args.model_path,
        vocab_smiles_path=args.vocab_smiles_path,
        spec_len=args.spec_len,
        patch_len=args.patch_len,
        spec_mask_len=args.spec_mask_len,
        d_model=args.d_model,
        num_heads=args.num_heads,
        layer_num=args.layer_num,
        d_ff=args.d_ff,
        dropout=args.dropout,
        formula=args.formula,
        vocab_formula_path=args.vocab_formula_path,
    )

    def _as_list(x):
        if isinstance(x, np.ndarray):
            return x.reshape(-1).tolist()
        if torch.is_tensor(x):
            return x.detach().cpu().reshape(-1).tolist()
        if isinstance(x, list):
            return x
        return list(x)

    def _decode_ids(ids: List[int], itos: List[str]) -> str:
        toks = []
        for idx in ids:
            tok = itos[int(idx)]
            if tok in ("<s>", "</s>", "<blank>", "<unk>"):
                continue
            toks.append(tok)
        return "".join(toks)

    def _decode_formula_ids(ids: List[int], itos: List[str]) -> str:
        toks = []
        for idx in ids:
            tok = itos[int(idx)]
            if tok in ("<s>", "</s>", "<blank>", "<unk>"):
                continue
            toks.append(tok)
        return "".join(toks)

    def _extract_case(test_obj, case_idx: int) -> Tuple[Optional[str], List[float], str]:
        # Case 1: pandas DataFrame-like
        if hasattr(test_obj, "iloc") and hasattr(test_obj, "columns"):
            row = test_obj.iloc[case_idx]
            formula = str(row["formula"]).strip() if "formula" in test_obj.columns else None
            smiles = str(row["smiles"]).strip() if "smiles" in test_obj.columns else None
            spectra = row["spectra"] if "spectra" in test_obj.columns else None
            if smiles is None or spectra is None:
                raise ValueError("DataFrame test.pt must contain 'smiles' and 'spectra' columns")
            return formula, [float(v) for v in _as_list(spectra)], smiles

        # Case 2: generateDataset-like object
        if hasattr(test_obj, "spec_list") and hasattr(test_obj, "smi_list"):
            spec = test_obj.spec_list[case_idx]
            smi_item = test_obj.smi_list[case_idx]
            smi_ids = _as_list(smi_item)
            smiles = _decode_ids([int(x) for x in smi_ids], gen.itos)

            formula = None
            if hasattr(test_obj, "formula_list") and test_obj.formula and gen.formula_vocab is not None:
                f_item = test_obj.formula_list[case_idx]
                f_ids = _as_list(f_item)
                f_itos = gen.formula_vocab.get_itos()
                formula = _decode_formula_ids([int(x) for x in f_ids], f_itos)

            return formula, [float(v) for v in _as_list(spec)], smiles

        # Case 3: list/tuple item
        if isinstance(test_obj, (list, tuple)):
            item = test_obj[case_idx]
            if isinstance(item, dict):
                formula = item.get("formula")
                smiles = item.get("smiles")
                spectra = item.get("spectra")
                if smiles is None or spectra is None:
                    raise ValueError("dict item in test.pt must contain 'smiles' and 'spectra'")
                return (str(formula).strip() if formula is not None else None), [float(v) for v in _as_list(spectra)], str(smiles).strip()

            if isinstance(item, (list, tuple)) and len(item) == 2:
                src, smi_item = item
                formula = None
                spec = src
                if isinstance(src, (list, tuple)) and len(src) == 2:
                    spec, f_item = src
                    if gen.formula_vocab is not None:
                        f_ids = _as_list(f_item)
                        formula = _decode_formula_ids([int(x) for x in f_ids], gen.formula_vocab.get_itos())

                if isinstance(smi_item, str):
                    smiles = smi_item.strip()
                else:
                    smi_ids = _as_list(smi_item)
                    smiles = _decode_ids([int(x) for x in smi_ids], gen.itos)

                return formula, [float(v) for v in _as_list(spec)], smiles

        raise ValueError("Unsupported test.pt structure: cannot extract formula/smiles/spectra")

    test_obj = torch.load(args.test_pt, map_location="cpu")
    formula_str, spectrum_raw, parent_smiles = _extract_case(test_obj, args.case_index)

    if gen.formula and not formula_str:
        raise ValueError("formula model is enabled, but formula is missing in selected test.pt case")

    print("\n=== Loaded Case From test.pt ===")
    print(f"test_pt={args.test_pt}")
    print(f"case_index={args.case_index}")
    print(f"formula={formula_str}")
    print(f"parent_smiles={parent_smiles}")
    print(f"ir_len={len(spectrum_raw)}")

    # If spectrum is already model-length processed data, skip interpolation.
    if len(spectrum_raw) == args.spec_len:
        spec_t = torch.tensor(np.asarray(spectrum_raw), dtype=torch.float).unsqueeze(0).to(gen.device)
        with torch.no_grad():
            if gen.formula:
                f_ids = gen._tokenize_formula(formula_str)
                f_t = torch.tensor([f_ids], dtype=torch.long, device=gen.device)
                f_mask = (f_t != gen.pad_idx).unsqueeze(-2)
                spec_mask = torch.ones(1, 1, gen.spec_mask_len, dtype=torch.bool, device=gen.device)
                src_mask = torch.cat((f_mask, spec_mask), dim=-1)
                memory = gen.model.encode(f_t, spec_t, src_mask)
            else:
                src_mask = torch.ones(1, 1, gen.spec_mask_len, dtype=torch.bool, device=gen.device)
                memory = gen.model.encode(spec_t, src_mask)
    else:
        memory, src_mask = gen.encode(
            spectrum_raw=spectrum_raw,
            formula_str=formula_str,
        )

    proposals = gen.resample_and_complete(
        memory=memory,
        src_mask=src_mask,
        parent_smiles=parent_smiles,
        num_pos=args.num_pos,
        num_sample=args.n_samples,
        temperature=args.temperature,
        max_len=args.max_len,
    )

    pos_probs = gen.get_position_probabilities(
        memory=memory,
        src_mask=src_mask,
        smiles=parent_smiles,
        top_k=args.topk_probs,
    )

    fixed_pos_proposals = gen.resample_at_position_and_complete(
        memory=memory,
        src_mask=src_mask,
        parent_smiles=parent_smiles,
        target_pos=args.target_pos,
        num_sample=args.n_samples,
        temperature=args.temperature,
        max_len=args.max_len,
    )

    print("\n=== Case 1: Per-position Probabilities (teacher forcing) ===")
    print(f"input_smiles={parent_smiles}")
    print(f"positions={len(pos_probs)}")
    for row in pos_probs:
        pos = row["target_pos"]
        print(
            f"[pos={pos}] target={row['target_token']} "
            f"target_prob={row['target_token_prob']:.6f} "
            f"max_token={row['max_token']} "
            f"max_prob={row['max_prob']:.6f}"
        )
        topk_str = ", ".join([f"{x['token']}:{x['prob']:.4f}" for x in row["topk"]])
        print(f"    top{args.topk_probs}={topk_str}")

    print("\n=== Case 2: Fixed-position Resample + AR Completion ===")
    print(f"input_smiles={parent_smiles}")
    print(f"target_pos={args.target_pos}")
    print(f"num_generated={len(fixed_pos_proposals)}")
    for i, item in enumerate(fixed_pos_proposals, start=1):
        print(
            f"[{i}] pos={item['target_pos']} sampled={item['sampled_token']} "
            f"sampled_prob={item['sampled_token_prob']:.6f} smiles={item['smiles']}"
        )
        print(f"    tokenized={item['smiles_tokenized']}")

    print("\n=== Resample Debug Output ===")
    print(f"parent_smiles={parent_smiles}")
    print(f"num_generated={len(proposals)}")
    for i, item in enumerate(proposals, start=1):
        print(
            f"[{i}] pos={item.get('target_pos')} "
            f"max_prob={item.get('position_confidence_max_prob', 0.0):.6f} "
            f"smiles={item['smiles']}"
        )
        print(f"    tokenized={item['smiles_tokenized']}")
