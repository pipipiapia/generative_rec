"""RQ-VAE: Residual-Quantized Variational AutoEncoder
用于生成 item 的 Semantic ID (语义ID)

核心思想: 将 item 的内容特征(文本embedding)通过多级残差量化,
压缩为一组离散 token 序列, 作为 item 的唯一标识.
相似 item 会共享前缀 token, 形成层次化语义结构.

Reference: TIGER (NeurIPS 2023), OneRec (Kuaishou 2025)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualQuantizer(nn.Module):
    """多级残差向量量化器"""

    def __init__(self, n_levels=3, codebook_size=256, embed_dim=256):
        super().__init__()
        self.n_levels = n_levels
        self.codebook_size = codebook_size
        self.embed_dim = embed_dim

        # 每一级有独立的 codebook
        self.codebooks = nn.ParameterList(
            [
                nn.Parameter(torch.randn(codebook_size, embed_dim) * 0.01)
                for _ in range(n_levels)
            ]
        )

    def init_codebooks_with_kmeans(self, data, n_iters=20):
        """用 K-Means 初始化 codebook, 防止 codebook collapse"""
        residual = data.detach().clone()
        for level in range(self.n_levels):
            # 简易 K-Means
            indices = torch.randperm(residual.size(0))[: self.codebook_size]
            centroids = residual[indices].clone()

            for _ in range(n_iters):
                dists = torch.cdist(residual, centroids)
                assignments = dists.argmin(dim=-1)
                for k in range(self.codebook_size):
                    mask = assignments == k
                    if mask.sum() > 0:
                        centroids[k] = residual[mask].mean(dim=0)

            self.codebooks[level].data.copy_(centroids)
            # 计算残差
            quantized = centroids[assignments]
            residual = residual - quantized

    def quantize(self, z):
        """
        对 latent vector z 进行多级残差量化
        Returns:
            indices: (batch, n_levels) 每一级的 codebook index (即 Semantic ID)
            quantized: (batch, embed_dim) 量化后的向量
            commit_loss: commitment loss
        """
        batch_size = z.size(0)
        residual = z
        indices_list = []
        quantized_sum = torch.zeros_like(z)
        commit_loss = 0.0

        for level in range(self.n_levels):
            codebook = self.codebooks[level]  # (codebook_size, embed_dim)
            # 找到最近的 codebook entry
            dists = torch.cdist(residual.unsqueeze(0), codebook.unsqueeze(0)).squeeze(0)
            idx = dists.argmin(dim=-1)  # (batch,)
            indices_list.append(idx)

            # 量化
            quantized = codebook[idx]  # (batch, embed_dim)
            quantized_sum = quantized_sum + quantized

            # Commitment loss: 让 encoder 输出靠近 codebook
            commit_loss = commit_loss + F.mse_loss(residual, quantized.detach())

            # Straight-through estimator: 梯度直通
            quantized_st = residual + (quantized - residual).detach()
            residual = residual - quantized_st

        indices = torch.stack(indices_list, dim=-1)  # (batch, n_levels)
        return indices, quantized_sum, commit_loss


class RQVAE(nn.Module):
    """
    RQ-VAE 完整模型

    流程:
    1. Encoder: item embedding -> latent z
    2. Residual Quantization: z -> semantic ID (离散 token 序列)
    3. Decoder: quantized z -> 重建 item embedding

    训练后, 每个 item 获得一个 Semantic ID = (c1, c2, ..., cL),
    其中 ci 是第 i 级 codebook 的 index.
    """

    def __init__(
        self,
        input_dim=768,
        hidden_dim=512,
        latent_dim=256,
        n_levels=3,
        codebook_size=256,
        commitment_weight=0.25,
    ):
        super().__init__()
        self.commitment_weight = commitment_weight

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

        # Residual Quantizer
        self.quantizer = ResidualQuantizer(
            n_levels=n_levels, codebook_size=codebook_size, embed_dim=latent_dim
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z_q):
        return self.decoder(z_q)

    def forward(self, x):
        """
        Args:
            x: (batch, input_dim) item 的内容 embedding
        Returns:
            recon: (batch, input_dim) 重建的 embedding
            indices: (batch, n_levels) Semantic ID
            loss_dict: 包含各项 loss
        """
        z = self.encode(x)
        indices, z_q, commit_loss = self.quantizer.quantize(z)

        # Straight-through for decoder
        z_q_st = z + (z_q - z).detach()
        recon = self.decode(z_q_st)

        # Reconstruction loss
        recon_loss = F.mse_loss(recon, x)

        # Total loss
        total_loss = recon_loss + self.commitment_weight * commit_loss

        return recon, indices, {
            "total": total_loss,
            "recon": recon_loss,
            "commit": commit_loss,
        }

    @torch.no_grad()
    def get_semantic_ids(self, x):
        """推理: 获取 item 的 Semantic ID"""
        z = self.encode(x)
        indices, _, _ = self.quantizer.quantize(z)
        return indices

    def get_codebook_usage(self):
        """统计 codebook 使用率, 用于监控 codebook collapse"""
        return {
            f"level_{i}": cb.data.norm(dim=-1).gt(0).float().mean().item()
            for i, cb in enumerate(self.quantizer.codebooks)
        }
