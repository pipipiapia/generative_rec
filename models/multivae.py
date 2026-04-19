"""Multi-VAE: Variational Autoencoders for Collaborative Filtering
Paper: https://arxiv.org/abs/1802.05814 (Liang et al., WWW 2018)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiVAE(nn.Module):
    """
    Multi-VAE 模型
    编码器: input -> hidden -> (mu, logvar)
    解码器: z -> hidden -> output (重建用户交互向量)
    """

    def __init__(self, n_items, hidden_dim=600, latent_dim=200, dropout=0.5):
        super().__init__()
        self.n_items = n_items
        self.dropout = nn.Dropout(dropout)

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(n_items, hidden_dim),
            nn.Tanh(),
        )
        self.mu_layer = nn.Linear(hidden_dim, latent_dim)
        self.logvar_layer = nn.Linear(hidden_dim, latent_dim)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, n_items),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def encode(self, x):
        h = self.encoder(self.dropout(x))
        mu = self.mu_layer(h)
        logvar = self.logvar_layer(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z)
        return logits, mu, logvar


def vae_loss(logits, x, mu, logvar, beta=1.0):
    """
    ELBO loss = 重建损失 + beta * KL散度
    beta < 1 时为 beta-VAE, 训练更稳定
    """
    # 重建损失: multinomial log-likelihood
    log_softmax = F.log_softmax(logits, dim=-1)
    recon_loss = -torch.sum(log_softmax * x, dim=-1).mean()

    # KL 散度
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()

    return recon_loss + beta * kl_loss, recon_loss, kl_loss
