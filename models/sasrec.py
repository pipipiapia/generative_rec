"""SASRec: Self-Attentive Sequential Recommendation
Paper: https://arxiv.org/abs/1808.09781 (Kang & McAuley, ICDM 2018)
"""

import torch
import torch.nn as nn


class SASRec(nn.Module):
    """
    SASRec 模型: 用 causal Transformer 建模用户行为序列,
    预测下一个交互的 item (生成式序列推荐).
    """

    def __init__(
        self, n_items, maxlen=50, hidden_dim=64, n_heads=2, n_layers=2, dropout=0.2
    ):
        super().__init__()
        self.n_items = n_items
        self.maxlen = maxlen
        self.hidden_dim = hidden_dim

        # +1 for padding idx 0
        self.item_emb = nn.Embedding(n_items + 1, hidden_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(maxlen, hidden_dim)
        self.emb_dropout = nn.Dropout(dropout)
        self.emb_norm = nn.LayerNorm(hidden_dim)

        # Transformer encoder layers (causal attention)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.out_norm = nn.LayerNorm(hidden_dim)
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.item_emb.weight[1:])  # skip padding
        nn.init.xavier_uniform_(self.pos_emb.weight)

    def forward(self, seq):
        """
        Args:
            seq: (batch, maxlen) item id 序列, 0 为 padding
        Returns:
            logits: (batch, maxlen, n_items+1) 每个位置预测下一个 item
        """
        batch_size, seq_len = seq.shape
        positions = torch.arange(seq_len, device=seq.device).unsqueeze(0)

        x = self.item_emb(seq) + self.pos_emb(positions)
        x = self.emb_norm(x)
        x = self.emb_dropout(x)

        # Causal mask: 只能看到当前和之前的 item
        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            seq_len, device=seq.device
        )
        # Padding mask
        padding_mask = seq == 0  # (batch, seq_len)

        x = self.transformer(x, mask=causal_mask, src_key_padding_mask=padding_mask)
        x = self.out_norm(x)

        # 预测: 用 item embedding 做内积
        logits = x @ self.item_emb.weight.T  # (batch, seq_len, n_items+1)
        return logits

    def predict(self, seq, candidates=None):
        """推理时预测下一个 item 的得分"""
        self.eval()
        with torch.no_grad():
            logits = self.forward(seq)
            # 取序列最后一个有效位置的输出
            scores = logits[:, -1, :]  # (batch, n_items+1)
            scores[:, 0] = -float("inf")  # 排除 padding
            if candidates is not None:
                mask = torch.full_like(scores, -float("inf"))
                mask.scatter_(1, candidates, scores.gather(1, candidates))
                scores = mask
        return scores
