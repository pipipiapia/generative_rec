"""Multi-VAE 训练脚本"""

import argparse
import os
import sys
import time

import numpy as np
import torch
from scipy import sparse
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.multivae import MultiVAE, vae_loss
from utils.metrics import recall_at_k, ndcg_at_k

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "processed")


def load_data():
    train = sparse.load_npz(os.path.join(DATA_DIR, "vae_train.npz"))
    valid_tr = sparse.load_npz(os.path.join(DATA_DIR, "vae_valid_tr.npz"))
    valid_te = sparse.load_npz(os.path.join(DATA_DIR, "vae_valid_te.npz"))
    test_tr = sparse.load_npz(os.path.join(DATA_DIR, "vae_test_tr.npz"))
    test_te = sparse.load_npz(os.path.join(DATA_DIR, "vae_test_te.npz"))
    meta = np.load(os.path.join(DATA_DIR, "meta.npz"))
    n_items = int(meta["n_items"])
    return train, valid_tr, valid_te, test_tr, test_te, n_items


def sparse_to_tensor(sp_mat, device):
    """将 scipy sparse matrix 转为 dense torch tensor"""
    return torch.FloatTensor(sp_mat.toarray()).to(device)


def get_user_indices(sp_mat):
    """获取有交互的用户索引"""
    return np.array(sorted(set(sp_mat.nonzero()[0])))


def evaluate(model, data_tr, data_te, device, batch_size=512, k=20):
    model.eval()
    users = get_user_indices(data_te)
    all_scores = []
    with torch.no_grad():
        for start in range(0, len(users), batch_size):
            batch_users = users[start : start + batch_size]
            x = sparse_to_tensor(data_tr[batch_users], device)
            logits, _, _ = model(x)
            # 排除训练中已有的 item
            logits[x > 0] = -float("inf")
            all_scores.append(logits.cpu().numpy())

    scores = np.vstack(all_scores)
    # 构建对应的 ground truth
    gt = data_te[users]

    r = recall_at_k(scores, gt, k)
    n = ndcg_at_k(scores, gt, k)
    return r, n


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_data, valid_tr, valid_te, test_tr, test_te, n_items = load_data()
    train_users = get_user_indices(train_data)
    print(f"Training users: {len(train_users)}, Items: {n_items}")

    model = MultiVAE(
        n_items=n_items,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0)
    writer = SummaryWriter()

    # Beta annealing: 从 0 线性增长到 beta_max
    total_steps = args.epochs * (len(train_users) // args.batch_size + 1)
    anneal_steps = int(total_steps * 0.2)

    best_ndcg = 0
    step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        np.random.shuffle(train_users)
        epoch_loss = 0
        n_batches = 0

        for start in range(0, len(train_users), args.batch_size):
            batch_users = train_users[start : start + args.batch_size]
            x = sparse_to_tensor(train_data[batch_users], device)

            # Normalize input
            x_normalized = x / (x.sum(dim=1, keepdim=True) + 1e-8)

            logits, mu, logvar = model(x_normalized)

            # Beta annealing
            beta = min(args.beta, args.beta * step / anneal_steps) if anneal_steps > 0 else args.beta
            loss, recon, kl = vae_loss(logits, x, mu, logvar, beta)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1
            step += 1

        avg_loss = epoch_loss / n_batches
        writer.add_scalar("train/loss", avg_loss, epoch)

        if epoch % args.eval_every == 0:
            r20, n20 = evaluate(model, valid_tr, valid_te, device, k=20)
            print(
                f"Epoch {epoch:3d} | Loss: {avg_loss:.4f} | "
                f"Valid Recall@20: {r20:.4f} | Valid NDCG@20: {n20:.4f}"
            )
            writer.add_scalar("valid/recall@20", r20, epoch)
            writer.add_scalar("valid/ndcg@20", n20, epoch)

            if n20 > best_ndcg:
                best_ndcg = n20
                torch.save(model.state_dict(), "best_multivae.pt")

    # Test
    model.load_state_dict(torch.load("best_multivae.pt", weights_only=True))
    r20, n20 = evaluate(model, test_tr, test_te, device, k=20)
    print(f"\nTest Recall@20: {r20:.4f} | Test NDCG@20: {n20:.4f}")
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Multi-VAE")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_dim", type=int, default=600)
    parser.add_argument("--latent_dim", type=int, default=200)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=0.2)
    parser.add_argument("--eval_every", type=int, default=5)
    args = parser.parse_args()
    train(args)
