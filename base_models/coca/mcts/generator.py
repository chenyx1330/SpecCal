from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from utils.model import CoCa
from utils.tokenizer import Tokenizer


@dataclass
class EncoderContext:
    image_tokens: torch.Tensor


class SpecToStrucGenerator:
    """Adapter that reuses CoCa CoCa model for MCTS expansion."""

    def __init__(
        self,
        model: CoCa,
        tokenizer: Tokenizer,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device if device is not None else next(model.parameters()).device

        self.pad_id = int(self.tokenizer.pad_token_id)
        self.eos_id = int(self.tokenizer.sep_token_id)
        self.bos_id = int(self.tokenizer.cls_token_id)

        self.invalid_token_ids: List[int] = []
        for token_id in (
            self.tokenizer.unk_token_id,
            self.tokenizer.pad_token_id,
            self.tokenizer.cls_token_id,
        ):
            if token_id is not None:
                self.invalid_token_ids.append(int(token_id))

    def _prepare_spectrum(self, spectrum_values: Sequence[float]) -> torch.Tensor:
        spectrum = torch.as_tensor(spectrum_values, dtype=torch.float32, device=self.device)
        if spectrum.dim() != 1:
            spectrum = spectrum.reshape(-1)

        # Keep preprocessing consistent with utils.dataset.MyDataset in train/test.
        s_min = spectrum.min()
        s_max = spectrum.max()
        denom = s_max - s_min
        if float(denom.item()) > 0.0:
            spectrum = (spectrum - s_min) / denom
        else:
            spectrum = torch.zeros_like(spectrum)

        return spectrum.unsqueeze(0).unsqueeze(0)

    def encode_spectrum(self, spectrum_values: Sequence[float]) -> EncoderContext:
        spectrum = self._prepare_spectrum(spectrum_values)
        with torch.no_grad():
            # Cache raw encoder outputs so model.forward(..., image_tokens=...) follows
            # the same attention-pooling path as the original forward(images=...).
            image_tokens = self.model.img_encoder(spectrum)
        return EncoderContext(image_tokens=image_tokens)

    def generate_initial(
        self,
        spectrum_values: Sequence[float],
        target_smiles: str,
        n_best: int,
        max_len: int,
    ) -> List[str]:
        spectrum = self._prepare_spectrum(spectrum_values)
        labels = self.tokenizer.tokenize(target_smiles, max_length=max_len).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate_autoregressively(
                tokenizer=self.tokenizer,
                spectrum=spectrum,
                smiles=labels,
                max_length=max_len,
                num_attempts=n_best,
            )

        if not outputs:
            return ["INVALID"] * n_best

        pred = outputs[0].get("predicted", [])
        pred = [str(x).strip() for x in pred if str(x).strip()]
        if len(pred) < n_best:
            pred.extend(["INVALID"] * (n_best - len(pred)))
        return pred[:n_best]

    def _get_logits(
        self,
        context: EncoderContext,
        decoder_input_ids: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            logits = self.model.forward(
                tokenizer=self.tokenizer,
                text=decoder_input_ids,
                image_tokens=context.image_tokens,
                return_loss=False,
            )
        return logits

    def _tokenize_smiles(self, smiles: str) -> List[int]:
        token_ids = [self.bos_id]
        for ch in str(smiles):
            token_ids.append(int(self.tokenizer.vocab.get(ch, self.tokenizer.unk_token_id)))
        token_ids.append(self.eos_id)
        return token_ids

    def _decode_ids(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids))

    def _apply_invalid_token_mask(self, probs: torch.Tensor) -> None:
        if probs.dim() == 1:
            for token_id in self.invalid_token_ids:
                probs[token_id] = 0
            return

        for token_id in self.invalid_token_ids:
            probs[0, token_id] = 0

    def _sample_tokens(
        self,
        logits: torch.Tensor,
        n_samples: int,
        temperature: float,
    ) -> torch.Tensor:
        if temperature <= 0:
            logits_pos = logits[0].clone()
            for token_id in self.invalid_token_ids:
                logits_pos[token_id] = -1e9
            valid_alternatives = int((logits_pos > -1e8).sum().item())
            if valid_alternatives <= 0:
                return torch.empty(0, dtype=torch.long, device=logits.device)
            pick_k = min(int(n_samples), valid_alternatives)
            sorted_idx = torch.argsort(logits_pos, descending=True)
            return sorted_idx[:pick_k]

        temp = max(float(temperature), 1e-6)
        probs = F.softmax(logits / temp, dim=-1)
        self._apply_invalid_token_mask(probs)

        available = int((probs[0] > 0).sum().item())
        if available <= 0:
            return torch.empty(0, dtype=torch.long, device=logits.device)

        pick_k = min(int(n_samples), available)
        return torch.multinomial(probs, pick_k, replacement=False)[0]

    def resample_and_complete(
        self,
        memory: EncoderContext,
        src_mask: Optional[torch.Tensor],
        parent_smiles: str,
        formula_str: Optional[str] = None,
        num_pos: int = 1,
        num_sample: int = 2,
        temperature: float = 1.0,
        max_len: int = 128,
        max_extra_tokens: int = 24,
        position_penalty_weight: float = 0.2,
    ) -> List[Dict[str, str]]:
        del src_mask
        del formula_str
        return self.resample_and_complete1(
            context=memory,
            parent_smiles=parent_smiles,
            num_pos=num_pos,
            num_sample=num_sample,
            temperature=temperature,
            max_len=max_len,
            max_extra_tokens=max_extra_tokens,
            position_penalty_weight=position_penalty_weight,
        )

    def resample_and_complete1(
        self,
        context: EncoderContext,
        parent_smiles: str,
        num_pos: int = 1,
        num_sample: int = 2,
        temperature: float = 1.0,
        max_len: int = 128,
        max_extra_tokens: int = 24,
        position_penalty_weight: float = 0.2,
    ) -> List[Dict[str, str]]:
        full_ids = self._tokenize_smiles(parent_smiles)
        if len(full_ids) < 2:
            return []

        tgt_tensor = torch.tensor([full_ids], dtype=torch.long, device=self.device)

        logits = self._get_logits(context, tgt_tensor[:, :-1])
        probs = F.softmax(logits, dim=-1)
        confidence = probs.max(dim=-1).values

        labels = tgt_tensor[:, 1:]
        pad_mask = labels.eq(self.pad_id)
        valid_mask = ~pad_mask
        valid_count = int(valid_mask.sum().item())
        if valid_count <= 0:
            return []

        rel_pos = torch.arange(confidence.size(1), device=self.device, dtype=confidence.dtype)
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

        results: List[Dict[str, str]] = []
        hard_max_len = max(max_len, len(full_ids) + max_extra_tokens)

        for target_pos in target_positions:
            prefix = tgt_tensor[:, :target_pos]
            pos_logits = self._get_logits(context, prefix)[:, -1, :]
            sampled_tokens = self._sample_tokens(
                logits=pos_logits,
                n_samples=num_sample,
                temperature=temperature,
            )
            if int(sampled_tokens.numel()) <= 0:
                continue

            for token in sampled_tokens:
                generated_ids = prefix[0].tolist() + [int(token.item())]
                if int(token.item()) == self.eos_id:
                    results.append(
                        {
                            "ids": generated_ids,
                            "smiles": self._decode_ids(generated_ids),
                        }
                    )
                    continue

                while len(generated_ids) < hard_max_len:
                    dec_ids = torch.tensor([generated_ids], dtype=torch.long, device=self.device)
                    step_logits = self._get_logits(context, dec_ids)[:, -1, :]
                    if temperature <= 0:
                        next_logits = step_logits[0].clone()
                        for token_id in self.invalid_token_ids:
                            next_logits[token_id] = -1e9
                        next_token = int(torch.argmax(next_logits).item())
                    else:
                        temp = max(float(temperature), 1e-6)
                        next_probs = F.softmax(step_logits / temp, dim=-1)
                        self._apply_invalid_token_mask(next_probs)
                        if float(next_probs.sum().item()) <= 0:
                            next_probs = F.softmax(step_logits / temp, dim=-1)
                        next_token = int(torch.multinomial(next_probs, 1).item())

                    generated_ids.append(next_token)
                    if next_token == self.eos_id:
                        break

                results.append(
                    {
                        "ids": generated_ids,
                        "smiles": self._decode_ids(generated_ids),
                    }
                )

        return results
