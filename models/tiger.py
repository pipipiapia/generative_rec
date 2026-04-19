"""TIGER: Transformer Index for GEnerative Recommenders
Paper: https://arxiv.org/abs/2305.05065 (Rajput et al., NeurIPS 2023)

核心思想:
1. 用 RQ-VAE 将每个 item 映射为 Semantic ID (离散 token 序列)
2. 用 Transformer encoder-decoder, 输入用户历史的 Semantic ID 序列,
   自回归地生成下一个 item 的 Semantic ID
3. 通过 beam search 检索多个候选 item

这是生成式推荐的里程碑工作, 首次将推荐检索转化为生成任务.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class TIGERModel(nn.Module):
    """
    TIGER 推荐模型

    架构: Transformer Encoder-Decoder
    - Encoder: 编码用户历史行为序列 (Semantic ID 序列)
    - Decoder: 自回归生成下一个 item 的 Semantic ID tuple

    输入: 用户过去交互的 item 的 Semantic ID 序列
          e.g., [(1,5,3), (2,4,6), (1,4,6)] -> flatten -> [1,5,3,2,4,6,1,4,6]
    输出: 下一个 item 的 Semantic ID, 逐级生成 (c1, c2, ..., cL)
    """

    def __init__(
        self,
        codebook_size=256,
        n_levels=3,
        maxlen=50,
        d_model=256,
        n_heads=4,
        n_enc_layers=3,
        n_dec_layers=3,
        dropout=0.1,
    ):
        super().__init__()
        self.codebook_size = codebook_size
        self.n_levels = n_levels
        self.maxlen = maxlen
        self.d_model = d_model

        # 词汇表: codebook_size * n_levels 个不同 token + 特殊 token
        # 每一级的 token 用不同的 offset 区分
        # level 0: [0, codebook_size), level 1: [codebook_size, 2*codebook_size), ...
        self.vocab_size = codebook_size * n_levels + 3  # +BOS, EOS, PAD
        self.pad_id = self.vocab_size - 3
        self.bos_id = self.vocab_size - 2
        self.eos_id = self.vocab_size - 1

        # Embeddings
        self.token_emb = nn.Embedding(self.vocab_size, d_model, padding_idx=self.pad_id)
        self.enc_pos_emb = nn.Embedding(maxlen * n_levels, d_model)
        self.dec_pos_emb = nn.Embedding(n_levels + 1, d_model)  # decoder 最多生成 n_levels 个 token

        # Transformer
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=n_heads,
            num_encoder_layers=n_enc_layers,
            num_decoder_layers=n_dec_layers,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        # Output projection: 每一级预测对应 codebook 的 index
        self.level_heads = nn.ModuleList(
            [nn.Linear(d_model, codebook_size) for _ in range(n_levels)]
        )

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode_sid_to_tokens(self, semantic_ids):
        """
        将 Semantic ID 转换为 token ID
        semantic_ids: (batch, seq_len, n_levels), 每级的值在 [0, codebook_size)
        返回: (batch, seq_len * n_levels) flatten 后的 token 序列
        """
        batch, seq_len, n_levels = semantic_ids.shape
        # 每一级加上 offset
        offsets = torch.arange(n_levels, device=semantic_ids.device) * self.codebook_size
        tokens = semantic_ids + offsets.unsqueeze(0).unsqueeze(0)
        return tokens.reshape(batch, seq_len * n_levels)

    def forward(self, src_sids, tgt_sids):
        """
        训练时的 forward

        Args:
            src_sids: (batch, src_len, n_levels) 用户历史 item 的 Semantic ID
            tgt_sids: (batch, n_levels) 目标 item 的 Semantic ID
        Returns:
            logits: list of (batch, codebook_size), 每一级的预测 logits
        """
        # Encode source sequence
        src_tokens = self.encode_sid_to_tokens(src_sids)  # (batch, src_len * n_levels)
        batch_size, src_seq_len = src_tokens.shape

        src_emb = self.token_emb(src_tokens)
        src_positions = torch.arange(src_seq_len, device=src_tokens.device).unsqueeze(0)
        src_positions = src_positions.clamp(max=self.enc_pos_emb.num_embeddings - 1)
        src_emb = src_emb + self.enc_pos_emb(src_positions)

        # Source padding mask
        src_pad_mask = src_tokens == self.pad_id

        # Decode target: teacher forcing, 逐级生成
        # Decoder input: [BOS, c1, c2, ...] (shifted right)
        tgt_tokens = torch.zeros(batch_size, self.n_levels + 1, dtype=torch.long, device=src_tokens.device)
        tgt_tokens[:, 0] = self.bos_id
        for level in range(self.n_levels):
            tgt_tokens[:, level + 1] = tgt_sids[:, level] + level * self.codebook_size

        # Decoder input: 去掉最后一个 (teacher forcing)
        dec_input = tgt_tokens[:, :-1]  # (batch, n_levels)
        dec_emb = self.token_emb(dec_input)
        dec_positions = torch.arange(self.n_levels, device=dec_input.device).unsqueeze(0)
        dec_emb = dec_emb + self.dec_pos_emb(dec_positions)

        # Causal mask for decoder
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(
            self.n_levels, device=dec_input.device
        )

        # Transformer forward
        output = self.transformer(
            src=src_emb,
            tgt=dec_emb,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_pad_mask,
        )  # (batch, n_levels, d_model)

        # 每一级用对应的 head 预测
        logits = []
        for level in range(self.n_levels):
            logits.append(self.level_heads[level](output[:, level, :]))

        return logits

    @torch.no_grad()
    def generate(self, src_sids, beam_size=10):
        """
        Beam search 生成下一个 item 的 Semantic ID

        Args:
            src_sids: (1, src_len, n_levels) 单个用户的历史
            beam_size: beam search 宽度
        Returns:
            top_ids: (beam_size, n_levels) 得分最高的候选 Semantic ID
            scores: (beam_size,) 对应的 log probability
        """
        self.eval()
        device = src_sids.device

        # Encode source
        src_tokens = self.encode_sid_to_tokens(src_sids)
        src_emb = self.token_emb(src_tokens)
        src_positions = torch.arange(src_tokens.size(1), device=device).unsqueeze(0)
        src_positions = src_positions.clamp(max=self.enc_pos_emb.num_embeddings - 1)
        src_emb = src_emb + self.enc_pos_emb(src_positions)
        src_pad_mask = src_tokens == self.pad_id

        # 获取 encoder output
        memory = self.transformer.encoder(
            src_emb,
            src_key_padding_mask=src_pad_mask,
        )

        # Beam search: 逐级生成
        # Start with BOS
        beams = torch.full((1, 1), self.bos_id, dtype=torch.long, device=device)
        beam_scores = torch.zeros(1, device=device)

        for level in range(self.n_levels):
            n_beams = beams.size(0)
            # Expand memory for beam
            mem = memory.expand(n_beams, -1, -1)
            src_mask = src_pad_mask.expand(n_beams, -1)

            dec_emb = self.token_emb(beams)
            dec_pos = torch.arange(beams.size(1), device=device).unsqueeze(0)
            dec_emb = dec_emb + self.dec_pos_emb(dec_pos)

            tgt_mask = nn.Transformer.generate_square_subsequent_mask(
                beams.size(1), device=device
            )

            output = self.transformer.decoder(
                dec_emb, mem,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=src_mask,
            )

            # 取最后一个位置的输出, 用对应 level 的 head
            last_hidden = output[:, -1, :]  # (n_beams, d_model)
            logits = self.level_heads[level](last_hidden)  # (n_beams, codebook_size)
            log_probs = F.log_softmax(logits, dim=-1)

            # 展开所有候选
            total_scores = beam_scores.unsqueeze(-1) + log_probs  # (n_beams, codebook_size)
            total_scores = total_scores.reshape(-1)

            # 取 top beam_size
            topk_scores, topk_indices = total_scores.topk(beam_size)
            beam_idx = topk_indices // self.codebook_size
            token_idx = topk_indices % self.codebook_size

            # 更新 beams
            token_id = token_idx + level * self.codebook_size
            beams = torch.cat(
                [beams[beam_idx], token_id.unsqueeze(-1)], dim=-1
            )
            beam_scores = topk_scores

        # 提取 Semantic ID (去掉 BOS, 减去 offset)
        sid_tokens = beams[:, 1:]  # (beam_size, n_levels)
        top_ids = torch.zeros_like(sid_tokens)
        for level in range(self.n_levels):
            top_ids[:, level] = sid_tokens[:, level] - level * self.codebook_size

        return top_ids, beam_scores


def tiger_loss(logits, target_sids):
    """
    TIGER 训练 loss: 每一级的 cross entropy 之和

    Args:
        logits: list of (batch, codebook_size), 长度为 n_levels
        target_sids: (batch, n_levels), 目标 Semantic ID
    """
    total_loss = 0.0
    for level, level_logits in enumerate(logits):
        total_loss = total_loss + F.cross_entropy(level_logits, target_sids[:, level])
    return total_loss / len(logits)
