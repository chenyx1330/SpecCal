import torch
import torch.nn as nn
import torch.nn.functional as F
from onmt.model_builder import build_base_model
import random

class IR2MolGenerator:
    def __init__(self, pt_path, device=None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._load_model(pt_path)
        
    def _load_model(self, pt_path):
        """加载模型权重并初始化相关参数"""
        print(f"Loading checkpoint from {pt_path}...")
        checkpoint = torch.load(pt_path, map_location=self.device, weights_only=False)
        opt = checkpoint['opt']
        self.vocab = checkpoint['vocab']
        
        # 处理词表映射
        self.src_stoi = self.vocab['src'].stoi if hasattr(self.vocab['src'], 'stoi') else {t: i for i, t in enumerate(self.vocab['src'])}
        self.tgt_stoi = self.vocab['tgt'].stoi if hasattr(self.vocab['tgt'], 'stoi') else {t: i for i, t in enumerate(self.vocab['tgt'])}
        self.tgt_itos = self.vocab['tgt'].itos if hasattr(self.vocab['tgt'], 'itos') else self.vocab['tgt']
        
        self.src_pad_id = self.src_stoi.get('<blank>', 1)
        self.tgt_pad_id = self.tgt_stoi.get('<blank>', 1)
        self.eos_id = self.tgt_stoi.get('</s>', 3)
        self.bos_id = self.tgt_stoi.get('<s>', 2)

        # 构建基础模型
        vocabs = {'src': self.src_stoi, 'tgt': self.tgt_stoi}
        self.model = build_base_model(opt, vocabs, torch.cuda.is_available(), checkpoint=checkpoint)
        self.model.to(self.device)
        self.model.eval()
        print("Model loaded and set to eval mode.")

    # --- 工具方法 ---
    def tokenize_src(self, src_str):
        tokens = ['<s>'] + src_str.strip().split() + ['</s>']
        unk_id = self.src_stoi.get('<unk>', self.src_pad_id)
        ids = [self.src_stoi.get(t, unk_id) for t in tokens]
        return torch.tensor([ids]).to(self.device)

    def tokenize_tgt(self, tgt_str):
        tokens = ['<s>'] + tgt_str.strip().split() + ['</s>']
        unk_id = self.tgt_stoi.get('<unk>', self.tgt_pad_id)
        ids = [self.tgt_stoi.get(t, unk_id) for t in tokens]
        return torch.tensor([ids]).to(self.device)

    def detokenize(self, ids, sep=" "):
        """将 ID 序列转回 SMILES 字符串，token间用sep分隔"""
        return sep.join([self.tgt_itos[idx] for idx in ids])

    def _is_editable_token(self, token: str) -> bool:
        if token in {"<s>", "</s>", "<blank>", "<unk>"}:
            return True
        atom_tokens = {
            "C", "N", "O", "S", "P", "F", "Cl", "Br", "I",
            "c", "n", "s", "o",
            "[O-]", "[N+]", "[C@@H]", "[nH]", "[C@H]", "[n+]",
            "[O]", "[N-]", "[PH]", "[O+]", "[S@]", "[S@@]",
            "[C@@]", "[C@]", "[N]", "[C-]",
            "[F]", "[Cl]", "[Br]", "[I]", "[F-]", "[Cl-]", "[Br-]", "[I-]",
        }
        bond_tokens = {"-", "=", "#", "/", "\\"}
        functional_tokens = {
            "[O-]", "[N+]", "[nH]", "[n+]", "[O+]", "[N-]", "[PH]",
            "[S@]", "[S@@]", "[C@@H]", "[C@H]", "[C@@]", "[C@]",
            "[C-]", "[O]", "[N]",
        }
        return token in atom_tokens or token in bond_tokens or token in functional_tokens
    #过滤掉不合法的token
    def _apply_invalid_token_mask(self, probs: torch.Tensor) -> None:
        """Zero out tokens that are always invalid for sampling."""
        invalid_tokens = ["<unk>", "<blank>", "averyunlikelytoken0", "averyunlikelytoken1"]
        for tok in invalid_tokens:
            tok_id = self.tgt_stoi.get(tok)
            if tok_id is not None:
                if probs.dim() == 1:
                    probs[tok_id] = 0
                else:
                    probs[0, tok_id] = 0

    # --- 核心功能 ---
    def get_logits(self, src_tensor, tgt_tensor):
        """获取整个序列的 Logits"""
        src_lens = (src_tensor != self.src_pad_id).sum(dim=1)
        src_in = src_tensor.unsqueeze(2)
        
        enc_out, enc_final_hs, returned_src_lens = self.model.encoder(src_in, src_lens)
        self.model.decoder.init_state(src=src_in, enc_out=enc_out, enc_final_hs=enc_final_hs)
        
        tgt_in = tgt_tensor[:, :-1].unsqueeze(2)  # Teacher forcing: 输入去掉最后一个
        dec_out, _ = self.model.decoder(tgt_in, enc_out=enc_out, src_len=returned_src_lens)
        
        logits = self.model.generator(dec_out)
        return logits

    def find_max_uncertainty_pos(self, src_tensor, tgt_tensor):
        """
        找出序列中预测最不确定的位置 (基于熵)
        返回: (位置索引, 熵值)
        """
        logits = self.get_logits(src_tensor, tgt_tensor)
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1) # (1, seq_len-1)
        
        # 屏蔽掉 pad
        labels = tgt_tensor[:, 1:]
        pad_mask = labels.eq(self.tgt_pad_id)
        entropy = entropy.masked_fill(pad_mask, -1e9)
        
        max_val, max_idx = entropy.max(dim=1)
        # 注意：这里的 max_idx 是相对于 labels (去掉 bos 后) 的索引
        # 在原 tgt_tensor 中实际位置是 max_idx + 1
        return max_idx.item() + 1, max_val.item()

    def resample_and_complete(
        self,
        src_str,
        tgt_str,
        n_samples=2,
        max_len=50,
        temperature=1.0,
        position_penalty_weight=0.2,
    ):
        """
        1. 用置信度(max_prob)选择一个 target_pos：score = confidence + position_penalty
           - confidence 越低越优先
           - 位置越靠后惩罚越大（鼓励选择更靠前位置）
        2. 在该位置采样 n_samples 个与原 token 不同的 token
        3. 对每个采样结果做自回归补全
        """
        src_tensor = self.tokenize_src(src_str)
        tgt_tensor = self.tokenize_tgt(tgt_str)

        # 1) 计算每个位置置信度并加入位置惩罚，选择单个 target_pos
        with torch.no_grad():
            logits = self.get_logits(src_tensor, tgt_tensor)
            probs = F.softmax(logits, dim=-1)
            confidence = probs.max(dim=-1).values  # (1, tgt_len-1)

        labels = tgt_tensor[:, 1:]
        pad_mask = labels.eq(self.tgt_pad_id)
        valid_mask = ~pad_mask
        valid_count = int(valid_mask.sum().item())
        if valid_count == 0:
            return []

        # 相对位置: 0 表示最前，1 表示最后（只在有效位上有意义）
        rel_pos = torch.arange(confidence.size(1), device=confidence.device, dtype=confidence.dtype)
        if confidence.size(1) > 1:
            rel_pos = rel_pos / float(confidence.size(1) - 1)
        else:
            rel_pos = rel_pos * 0.0

        penalty = float(position_penalty_weight) * rel_pos.unsqueeze(0)
        score = confidence + penalty
        score = score.masked_fill(pad_mask, 1e9)

        best_rel_pos = int(score.argmin(dim=1).item())
        target_pos = best_rel_pos + 1  # 映射回 tgt_tensor 的绝对位置
        conf_val = float(confidence[0, best_rel_pos].item())
        pen_val = float(penalty[0, best_rel_pos].item())
        score_val = float(score[0, best_rel_pos].item())
        print(
            f"Selected target_pos={target_pos} "
            f"(confidence={conf_val:.4f}, penalty={pen_val:.4f}, score={score_val:.4f})"
        )

        # 2) 编码器前向
        src_lens = (src_tensor != self.src_pad_id).sum(dim=1)
        src_in = src_tensor.unsqueeze(2)
        enc_out, enc_final_hs, _ = self.model.encoder(src_in, src_lens)

        # 3) 在 target_pos 采样 n_samples 个候选（候选之间互不重复，可包含原 token）
        with torch.no_grad():
            prefix_tgt = tgt_tensor[:, :target_pos].unsqueeze(2)
            self.model.decoder.init_state(src_in, enc_out, enc_final_hs)
            dec_out, _ = self.model.decoder(prefix_tgt, enc_out, src_len=src_lens)

            last_logits = self.model.generator(dec_out[-1])

            if temperature is None or temperature <= 0:
                logits_pos = last_logits[0, :].clone()

                invalid_ids = []
                for tok in ["<unk>", "<blank>", "averyunlikelytoken0", "averyunlikelytoken1"]:
                    tok_id = self.tgt_stoi.get(tok)
                    if tok_id is not None:
                        invalid_ids.append(tok_id)
                if invalid_ids:
                    logits_pos[invalid_ids] = -1e9

                valid_alternatives = int((logits_pos > -1e8).sum().item())
                if valid_alternatives <= 0:
                    return []

                pick_k = min(int(n_samples), valid_alternatives)
                sorted_idx = torch.argsort(logits_pos, descending=True)
                sample_tokens = sorted_idx[:pick_k]
            else:
                temp = max(float(temperature), 1e-6)
                probs_pos = F.softmax(last_logits / temp, dim=-1)
                self._apply_invalid_token_mask(probs_pos)

                available = int((probs_pos[0] > 0).sum().item())
                if available <= 0:
                    return []

                pick_k = min(int(n_samples), available)
                sample_tokens = torch.multinomial(
                    probs_pos,
                    pick_k,
                    replacement=False,
                )[0]

            if int(sample_tokens.numel()) < int(n_samples):
                print(
                    f"Warning: only {int(sample_tokens.numel())} unique tokens available "
                    f"at target_pos={target_pos} (requested {int(n_samples)})."
                )

            print('Sampled tokens:', [self.tgt_itos[t.item()] for t in sample_tokens])

        # 4) 对每个采样结果做自回归补全
        results = []
        for i in range(int(sample_tokens.numel())):
            new_token = sample_tokens[i:i+1]
            generated_ids = torch.cat([tgt_tensor[0, :target_pos], new_token]).tolist()

            if new_token.item() == self.eos_id:
                results.append({
                    "ids": generated_ids,
                    "smiles": self.detokenize(generated_ids, sep=" ")
                })
                continue

            for _ in range(max_len - len(generated_ids)):
                input_ids = torch.tensor([generated_ids]).unsqueeze(2).to(self.device)
                self.model.decoder.init_state(src_in, enc_out, enc_final_hs)
                out, _ = self.model.decoder(input_ids, enc_out, src_len=src_lens)

                next_logits = self.model.generator(out[-1])
                if temperature is None or temperature <= 0:
                    next_token = next_logits[-1, :].argmax(dim=-1).item()
                else:
                    temp = max(float(temperature), 1e-6)
                    logits_step = next_logits[-1, :]
                    next_probs = F.softmax(logits_step / temp, dim=-1)
                    self._apply_invalid_token_mask(next_probs)
                    if float(next_probs.sum()) <= 0:
                        next_probs = F.softmax(logits_step / temp, dim=-1)
                    next_token = torch.multinomial(next_probs, 1).item()

                generated_ids.append(next_token)
                if next_token == self.eos_id:
                    break

            results.append({
                "ids": generated_ids,
                "smiles": self.detokenize(generated_ids, sep=" ")
            })

        return results

    def resample_and_complete1(
        self,
        src_str,
        tgt_str,
        num_pos=1,
        num_sample=2,
        max_len=50,
        temperature=1.0,
        position_penalty_weight=0.2,
    ):
        """
        1. 按 score=confidence+position_penalty 选择置信度最低的 num_pos 个位置。
        2. 每个位置采样 num_sample 个 token（互不重复）。
        3. 对每个采样结果做自回归补全。

        返回候选总数上限约为 num_pos * num_sample（受可采样 token 数量限制）。
        """
        src_tensor = self.tokenize_src(src_str)
        tgt_tensor = self.tokenize_tgt(tgt_str)

        # 1) 计算每个位置置信度与位置惩罚，选出最低的 num_pos 个位置
        with torch.no_grad():
            logits = self.get_logits(src_tensor, tgt_tensor)
            probs = F.softmax(logits, dim=-1)
            confidence = probs.max(dim=-1).values  # (1, tgt_len-1)

        labels = tgt_tensor[:, 1:]
        pad_mask = labels.eq(self.tgt_pad_id)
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

        # 2) 编码器前向（复用）
        src_lens = (src_tensor != self.src_pad_id).sum(dim=1)
        src_in = src_tensor.unsqueeze(2)
        enc_out, enc_final_hs, _ = self.model.encoder(src_in, src_lens)

        results = []
        for target_pos in target_positions:
            rel_idx = target_pos - 1
            conf_val = float(confidence[0, rel_idx].item())
            pen_val = float(penalty[0, rel_idx].item())
            score_val = float(score[0, rel_idx].item())
            print(
                f"Selected target_pos={target_pos} "
                f"(confidence={conf_val:.4f}, penalty={pen_val:.4f}, score={score_val:.4f})"
            )

            # 3) 在 target_pos 采样 num_sample 个候选（候选之间互不重复，可包含原 token）
            with torch.no_grad():
                prefix_tgt = tgt_tensor[:, :target_pos].unsqueeze(2)
                self.model.decoder.init_state(src_in, enc_out, enc_final_hs)
                dec_out, _ = self.model.decoder(prefix_tgt, enc_out, src_len=src_lens)

                last_logits = self.model.generator(dec_out[-1])

                if temperature is None or temperature <= 0:
                    logits_pos = last_logits[0, :].clone()

                    invalid_ids = []
                    for tok in ["<unk>", "<blank>", "averyunlikelytoken0", "averyunlikelytoken1"]:
                        tok_id = self.tgt_stoi.get(tok)
                        if tok_id is not None:
                            invalid_ids.append(tok_id)
                    if invalid_ids:
                        logits_pos[invalid_ids] = -1e9

                    valid_alternatives = int((logits_pos > -1e8).sum().item())
                    if valid_alternatives <= 0:
                        continue

                    pick_k = min(int(num_sample), valid_alternatives)
                    sorted_idx = torch.argsort(logits_pos, descending=True)
                    sample_tokens = sorted_idx[:pick_k]
                else:
                    temp = max(float(temperature), 1e-6)
                    probs_pos = F.softmax(last_logits / temp, dim=-1)
                    self._apply_invalid_token_mask(probs_pos)

                    available = int((probs_pos[0] > 0).sum().item())
                    if available <= 0:
                        continue

                    pick_k = min(int(num_sample), available)
                    sample_tokens = torch.multinomial(
                        probs_pos,
                        pick_k,
                        replacement=False,
                    )[0]

                if int(sample_tokens.numel()) < int(num_sample):
                    print(
                        f"Warning: only {int(sample_tokens.numel())} unique tokens available "
                        f"at target_pos={target_pos} (requested {int(num_sample)})."
                    )

                print('Sampled tokens:', [self.tgt_itos[t.item()] for t in sample_tokens])

            # 4) 对每个采样结果做自回归补全
            for i in range(int(sample_tokens.numel())):
                new_token = sample_tokens[i:i+1]
                generated_ids = torch.cat([tgt_tensor[0, :target_pos], new_token]).tolist()

                if new_token.item() == self.eos_id:
                    results.append({
                        "ids": generated_ids,
                        "smiles": self.detokenize(generated_ids, sep=" "),
                    })
                    continue

                for _ in range(max_len - len(generated_ids)):
                    input_ids = torch.tensor([generated_ids]).unsqueeze(2).to(self.device)
                    self.model.decoder.init_state(src_in, enc_out, enc_final_hs)
                    out, _ = self.model.decoder(input_ids, enc_out, src_len=src_lens)

                    next_logits = self.model.generator(out[-1])
                    if temperature is None or temperature <= 0:
                        next_token = next_logits[-1, :].argmax(dim=-1).item()
                    else:
                        temp = max(float(temperature), 1e-6)
                        logits_step = next_logits[-1, :]
                        next_probs = F.softmax(logits_step / temp, dim=-1)
                        self._apply_invalid_token_mask(next_probs)
                        if float(next_probs.sum()) <= 0:
                            next_probs = F.softmax(logits_step / temp, dim=-1)
                        next_token = torch.multinomial(next_probs, 1).item()

                    generated_ids.append(next_token)
                    if next_token == self.eos_id:
                        break

                results.append({
                    "ids": generated_ids,
                    "smiles": self.detokenize(generated_ids, sep=" "),
                })

        return results

    

# ==========================================
# 使用示例
# ==========================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Load IR2Mol model and print vocab only.")
    parser.add_argument(
        "--model_path",
        type=str,
        default="data/my_pretrain_models/models/ir2mol_model_step_250000.pt",
        help="Path to model checkpoint (.pt)",
    )
    parser.add_argument(
        "--show_src",
        action="store_true",
        help="Also print source vocab (default only prints target vocab)",
    )
    args = parser.parse_args()

    generator = IR2MolGenerator(args.model_path)

    print(f"\n=== Target Vocab (size={len(generator.tgt_itos)}) ===")
    for idx, tok in enumerate(generator.tgt_itos):
        print(f"{idx}\t{tok}")

    if args.show_src:
        src_vocab = sorted(generator.src_stoi.items(), key=lambda kv: kv[1])
        print(f"\n=== Source Vocab (size={len(src_vocab)}) ===")
        for tok, idx in src_vocab:
            print(f"{idx}\t{tok}")
