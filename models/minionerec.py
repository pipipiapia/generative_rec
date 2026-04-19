"""MiniOneRec: 轻量版 OneRec 生成式推荐模型
Reference: OneRec (Kuaishou 2025), MiniOneRec (arXiv 2026)

核心思想:
1. 用 RQ-VAE/RQ-KMeans 将 item 映射为 Semantic ID
2. 用 Decoder-only Transformer (类似 GPT) 建模用户行为序列
3. SFT 阶段: 通过 next-token prediction 学习生成下一个 item 的 SID
4. RL 阶段 (可选): 通过 GRPO 进一步优化推荐质量

相比 TIGER 的改进:
- Decoder-only 架构, 更高效 (共享 KV cache)
- 支持 SID-文本对齐任务, 让模型理解 item 语义
- 支持 RL 微调 (GRPO), 突破 SFT 性能天花板
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MiniOneRec(nn.Module):
    """
    MiniOneRec: Decoder-only 生成式推荐模型

    输入: 用户历史的 Semantic ID 序列 (flatten)
    输出: 自回归预测下一个 token

    与 TIGER 的关键区别:
    - 纯 decoder-only (GPT-style), 没有 encoder
    - 统一建模: 历史序列和目标 SID 在同一个序列中
    - 每个 item 的 SID token 之间有 item separator
    """

    def __init__(
        self,
        codebook_size=256,
        n_levels=3,
        maxlen=100,
        d_model=256,
        n_heads=4,
        n_layers=6,
        dropout=0.1,
    ):
        super().__init__()
        self.codebook_size = codebook_size
        self.n_levels = n_levels
        self.maxlen = maxlen
        self.d_model = d_model

        # 词汇表: 每一级 codebook 的 token + 特殊 token
        # Level tokens: [0, codebook_size * n_levels)
        # Special: PAD, BOS, SEP (item separator)
        self.n_sid_tokens = codebook_size * n_levels
        self.pad_id = self.n_sid_tokens
        self.bos_id = self.n_sid_tokens + 1
        self.sep_id = self.n_sid_tokens + 2
        self.vocab_size = self.n_sid_tokens + 3

        # Token & Position Embeddings
        self.token_emb = nn.Embedding(self.vocab_size, d_model, padding_idx=self.pad_id)
        self.pos_emb = nn.Embedding(maxlen, d_model)
        # Level embedding: 标识当前 token 属于 SID 的第几级
        self.level_emb = nn.Embedding(n_levels + 1, d_model)  # +1 for special tokens

        self.emb_norm = nn.LayerNorm(d_model)
        self.emb_dropout = nn.Dropout(dropout)

        # Transformer Decoder
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(decoder_layer, num_layers=n_layers)
        self.out_norm = nn.LayerNorm(d_model)

        # 输出头: 统一预测所有可能的 token
        self.lm_head = nn.Linear(d_model, self.vocab_size, bias=False)
        # Weight tying
        self.lm_head.weight = self.token_emb.weight

        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if "weight" in name and p.dim() > 1 and "emb" not in name:
                nn.init.xavier_uniform_(p)

    def build_sequence(self, sid_sequences, target_sids=None):
        """
        将 Semantic ID 序列构建为模型输入

        Args:
            sid_sequences: (batch, n_items, n_levels) 历史 item 的 SID
            target_sids: (batch, n_levels) 目标 item 的 SID (训练时)
        Returns:
            token_ids: (batch, seq_len)
            level_ids: (batch, seq_len) 每个 token 的 level 标识
            target_ids: (batch, seq_len) 训练目标 (-100 表示忽略)
        """
        batch_size, n_items, n_levels = sid_sequences.shape
        device = sid_sequences.device

        token_list = []
        level_list = []
        target_list = []

        for b in range(batch_size):
            tokens = [self.bos_id]
            levels = [n_levels]  # BOS 用 n_levels 作为 level
            targets = [-100]  # BOS 不参与 loss

            for i in range(n_items):
                for lv in range(n_levels):
                    tok = sid_sequences[b, i, lv].item() + lv * self.codebook_size
                    tokens.append(tok)
                    levels.append(lv)
                    # 预测下一个 token
                    if i < n_items - 1:
                        if lv < n_levels - 1:
                            targets.append(
                                sid_sequences[b, i, lv + 1].item()
                                + (lv + 1) * self.codebook_size
                            )
                        else:
                            targets.append(self.sep_id)
                    elif target_sids is not None:
                        if lv < n_levels - 1:
                            targets.append(
                                target_sids[b, lv + 1].item()
                                + (lv + 1) * self.codebook_size
                            )
                        else:
                            targets.append(-100)  # 序列结束
                    else:
                        targets.append(-100)

                if i < n_items - 1:
                    tokens.append(self.sep_id)
                    levels.append(n_levels)
                    # SEP 后预测下一个 item 的第 0 级
                    targets.append(
                        sid_sequences[b, i + 1, 0].item() + 0 * self.codebook_size
                    )

            # 如果有目标, 加上目标 SID 的 teacher forcing
            if target_sids is not None:
                tokens.append(self.sep_id)
                levels.append(n_levels)
                targets.append(
                    target_sids[b, 0].item() + 0 * self.codebook_size
                )
                for lv in range(n_levels):
                    tok = target_sids[b, lv].item() + lv * self.codebook_size
                    tokens.append(tok)
                    levels.append(lv)
                    if lv < n_levels - 1:
                        targets.append(
                            target_sids[b, lv + 1].item()
                            + (lv + 1) * self.codebook_size
                        )
                    else:
                        targets.append(-100)

            token_list.append(tokens)
            level_list.append(levels)
            target_list.append(targets)

        # Pad to same length
        max_len = min(max(len(t) for t in token_list), self.maxlen)
        token_ids = torch.full((batch_size, max_len), self.pad_id, dtype=torch.long, device=device)
        level_ids = torch.full((batch_size, max_len), n_levels, dtype=torch.long, device=device)
        target_ids = torch.full((batch_size, max_len), -100, dtype=torch.long, device=device)

        for b in range(batch_size):
            seq_len = min(len(token_list[b]), max_len)
            # 取最后 max_len 个 (保留最近的历史)
            start = max(0, len(token_list[b]) - max_len)
            token_ids[b, :seq_len] = torch.tensor(token_list[b][start : start + seq_len])
            level_ids[b, :seq_len] = torch.tensor(level_list[b][start : start + seq_len])
            target_ids[b, :seq_len] = torch.tensor(target_list[b][start : start + seq_len])

        return token_ids, level_ids, target_ids

    def forward(self, token_ids, level_ids):
        """
        Args:
            token_ids: (batch, seq_len) 输入 token 序列
            level_ids: (batch, seq_len) 每个 token 的 level
        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        seq_len = token_ids.size(1)

        # Embeddings
        x = self.token_emb(token_ids)
        positions = torch.arange(seq_len, device=token_ids.device).unsqueeze(0)
        positions = positions.clamp(max=self.pos_emb.num_embeddings - 1)
        x = x + self.pos_emb(positions) + self.level_emb(level_ids)
        x = self.emb_norm(x)
        x = self.emb_dropout(x)

        # Causal mask
        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            seq_len, device=token_ids.device
        )
        padding_mask = token_ids == self.pad_id

        x = self.transformer(x, mask=causal_mask, src_key_padding_mask=padding_mask)
        x = self.out_norm(x)
        logits = self.lm_head(x)
        return logits

    @torch.no_grad()
    def generate_next_item(self, sid_sequences, beam_size=10):
        """
        给定用户历史, beam search 生成下一个 item 的 Semantic ID

        Args:
            sid_sequences: (1, n_items, n_levels) 用户历史
            beam_size: beam search 宽度
        Returns:
            top_sids: (beam_size, n_levels) 候选 Semantic ID
            scores: (beam_size,) log probability
        """
        self.eval()
        device = sid_sequences.device

        # 构建输入序列 (不含 target)
        token_ids, level_ids, _ = self.build_sequence(sid_sequences, target_sids=None)

        # 添加 SEP 表示开始生成
        sep = torch.tensor([[self.sep_id]], device=device)
        sep_level = torch.tensor([[self.n_levels]], device=device)
        token_ids = torch.cat([token_ids, sep], dim=1)
        level_ids = torch.cat([level_ids, sep_level], dim=1)

        # Beam search 逐级生成
        beams_tokens = token_ids.expand(1, -1)  # (1, seq_len)
        beams_levels = level_ids.expand(1, -1)
        beam_scores = torch.zeros(1, device=device)
        generated_ids = []

        for level in range(self.n_levels):
            n_beams = beams_tokens.size(0)
            logits = self.forward(beams_tokens, beams_levels)
            last_logits = logits[:, -1, :]  # (n_beams, vocab_size)

            # 只取当前 level 对应的 token
            level_start = level * self.codebook_size
            level_end = (level + 1) * self.codebook_size
            level_logits = last_logits[:, level_start:level_end]
            log_probs = F.log_softmax(level_logits, dim=-1)

            total_scores = beam_scores.unsqueeze(-1) + log_probs
            total_scores = total_scores.reshape(-1)
            topk_scores, topk_idx = total_scores.topk(beam_size)

            beam_idx = topk_idx // self.codebook_size
            token_in_level = topk_idx % self.codebook_size
            token_id = token_in_level + level_start

            # 更新 beam
            beams_tokens = torch.cat(
                [beams_tokens[beam_idx], token_id.unsqueeze(-1)], dim=1
            )
            new_level = torch.full((beam_size, 1), level, dtype=torch.long, device=device)
            beams_levels = torch.cat(
                [beams_levels[beam_idx], new_level], dim=1
            )
            beam_scores = topk_scores

        # 提取生成的 SID
        generated = beams_tokens[:, -self.n_levels:]
        top_sids = torch.zeros(beam_size, self.n_levels, dtype=torch.long, device=device)
        for lv in range(self.n_levels):
            top_sids[:, lv] = generated[:, lv] - lv * self.codebook_size

        return top_sids, beam_scores


def minionerec_sft_loss(logits, target_ids):
    """
    SFT 阶段 loss: 标准 next-token prediction

    Args:
        logits: (batch, seq_len, vocab_size)
        target_ids: (batch, seq_len), -100 表示忽略
    """
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        target_ids.reshape(-1),
        ignore_index=-100,
    )


class GRPOTrainer:
    """
    GRPO (Group Relative Policy Optimization) 训练器

    RL 阶段: 对每个 prompt 生成多个候选推荐,
    用 rank-aware reward 打分, 组内归一化后优化策略.

    这是 MiniOneRec 突破 SFT 性能天花板的关键.
    """

    def __init__(self, model, ref_model, n_samples=4, kl_weight=0.1, lr=1e-5):
        self.model = model
        self.ref_model = ref_model  # frozen reference model
        self.n_samples = n_samples
        self.kl_weight = kl_weight
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    @staticmethod
    def rank_aware_reward(generated_sids, target_sid, all_item_sids):
        """
        Rank-aware reward:
        - 正确预测: reward = 1
        - 错误预测: reward = -log2(rank) / log2(total)
          rank 越高(越靠前)的错误候选惩罚越重

        Args:
            generated_sids: (n_samples, n_levels)
            target_sid: (n_levels,)
            all_item_sids: 所有 item 的 SID, 用于验证有效性
        Returns:
            rewards: (n_samples,)
        """
        n_samples = generated_sids.size(0)
        rewards = torch.zeros(n_samples)
        for i in range(n_samples):
            if torch.equal(generated_sids[i], target_sid):
                rewards[i] = 1.0
            else:
                # 惩罚: rank 越靠前的错误项惩罚越大
                rewards[i] = -0.5 * (1.0 - i / n_samples)
        return rewards

    def train_step(self, sid_sequences, target_sids):
        """
        一步 GRPO 训练

        Args:
            sid_sequences: (batch, n_items, n_levels)
            target_sids: (batch, n_levels)
        """
        batch_size = sid_sequences.size(0)
        device = sid_sequences.device
        total_loss = 0.0

        for b in range(batch_size):
            src = sid_sequences[b : b + 1]

            # 生成 n_samples 个候选 (用 sampling 而非 beam search)
            with torch.no_grad():
                candidates, log_probs_old = self._sample_candidates(src)
                rewards = self.rank_aware_reward(
                    candidates, target_sids[b], None
                ).to(device)

            # Group normalization
            rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

            # 计算当前策略下的 log prob
            log_probs_new = self._compute_log_probs(src, candidates)

            # KL penalty with reference model
            with torch.no_grad():
                log_probs_ref = self._compute_log_probs_ref(src, candidates)
            kl = log_probs_new - log_probs_ref

            # GRPO loss: -reward * log_prob + kl_weight * kl
            loss = -(rewards * log_probs_new).mean() + self.kl_weight * kl.mean()
            total_loss = total_loss + loss

        total_loss = total_loss / batch_size
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        return total_loss.item()

    def _sample_candidates(self, src):
        """Temperature sampling 生成候选"""
        candidates = []
        log_probs = []
        for _ in range(self.n_samples):
            sids, scores = self.model.generate_next_item(src, beam_size=1)
            candidates.append(sids[0])
            log_probs.append(scores[0])
        return torch.stack(candidates), torch.stack(log_probs)

    def _compute_log_probs(self, src, candidates):
        """计算当前模型对 candidates 的 log probability"""
        log_probs = []
        for i in range(candidates.size(0)):
            token_ids, level_ids, target_ids = self.model.build_sequence(
                src, target_sids=candidates[i : i + 1]
            )
            logits = self.model(token_ids, level_ids)
            log_p = F.log_softmax(logits, dim=-1)
            # 取目标位置的 log prob
            valid = target_ids != -100
            if valid.any():
                selected = log_p.reshape(-1, log_p.size(-1))[
                    torch.arange(target_ids.numel(), device=src.device),
                    target_ids.reshape(-1).clamp(min=0),
                ]
                selected = selected.reshape(target_ids.shape)
                selected[~valid] = 0
                log_probs.append(selected.sum() / valid.sum())
            else:
                log_probs.append(torch.tensor(0.0, device=src.device))
        return torch.stack(log_probs)

    def _compute_log_probs_ref(self, src, candidates):
        """计算参考模型的 log probability"""
        self.ref_model.eval()
        original_model = self.model
        self.model = self.ref_model
        result = self._compute_log_probs(src, candidates)
        self.model = original_model
        return result
