"""TIGER + RQ-VAE 完整训练流程

Step 1: 训练 RQ-VAE, 为每个 item 生成 Semantic ID
Step 2: 训练 TIGER 推荐模型, 根据用户历史自回归生成下一个 item 的 Semantic ID
"""

import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.rqvae import RQVAE
from models.tiger import TIGERModel, tiger_loss

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "processed")


# ====== Step 1: Train RQ-VAE ======


def train_rqvae(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[RQ-VAE] Device: {device}")

    emb_path = os.path.join(DATA_DIR, f"{args.dataset}_item_embs.npy")
    item_embs = np.load(emb_path)
    n_items, input_dim = item_embs.shape
    print(f"[RQ-VAE] Items: {n_items}, Embedding dim: {input_dim}")

    emb_tensor = torch.FloatTensor(item_embs).to(device)

    model = RQVAE(
        input_dim=input_dim,
        hidden_dim=args.rq_hidden_dim,
        latent_dim=args.rq_latent_dim,
        n_levels=args.n_levels,
        codebook_size=args.codebook_size,
    ).to(device)

    # K-Means 初始化 codebook
    print("[RQ-VAE] Initializing codebooks with K-Means ...")
    with torch.no_grad():
        z_all = model.encode(emb_tensor)
        model.quantizer.init_codebooks_with_kmeans(z_all)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.rq_lr)

    # Training
    dataset = torch.utils.data.TensorDataset(emb_tensor)
    dataloader = DataLoader(dataset, batch_size=args.rq_batch_size, shuffle=True)

    for epoch in range(1, args.rq_epochs + 1):
        model.train()
        total_loss = 0
        for (batch,) in dataloader:
            recon, indices, losses = model(batch)
            optimizer.zero_grad()
            losses["total"].backward()
            optimizer.step()
            total_loss += losses["total"].item()

        if epoch % 10 == 0 or epoch == 1:
            avg = total_loss / len(dataloader)
            print(f"  Epoch {epoch:3d} | Loss: {avg:.4f} | Recon: {losses['recon']:.4f} | Commit: {losses['commit']:.4f}")

    # 生成所有 item 的 Semantic ID
    model.eval()
    with torch.no_grad():
        all_sids = model.get_semantic_ids(emb_tensor)  # (n_items, n_levels)

    sid_path = os.path.join(DATA_DIR, f"{args.dataset}_semantic_ids.npy")
    np.save(sid_path, all_sids.cpu().numpy())
    print(f"[RQ-VAE] Saved Semantic IDs to {sid_path}, shape: {all_sids.shape}")

    # 统计 Semantic ID 冲突
    sid_strings = [tuple(s.tolist()) for s in all_sids]
    n_unique = len(set(sid_strings))
    print(f"[RQ-VAE] Unique SIDs: {n_unique}/{n_items} (collision rate: {1 - n_unique / n_items:.2%})")

    torch.save(model.state_dict(), f"rqvae_{args.dataset}.pt")
    return all_sids.cpu().numpy()


# ====== Step 2: Train TIGER ======


class TIGERDataset(Dataset):
    """TIGER 训练数据集: 用户序列 -> 目标 item 的 Semantic ID"""

    def __init__(self, seqs, item_sids, maxlen=20, n_levels=3):
        self.samples = []
        self.n_levels = n_levels
        self.maxlen = maxlen

        for seq in seqs:
            if len(seq) < 3:
                continue
            for i in range(2, len(seq)):
                # 历史: seq[:i], 目标: seq[i]
                hist = seq[max(0, i - maxlen) : i]
                target = seq[i]
                hist_sids = [item_sids[item] for item in hist]
                target_sid = item_sids[target]
                self.samples.append((hist_sids, target_sid))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        hist_sids, target_sid = self.samples[idx]
        # Pad history
        pad_len = self.maxlen - len(hist_sids)
        if pad_len > 0:
            hist_sids = [[0] * self.n_levels] * pad_len + hist_sids
        hist_sids = hist_sids[-self.maxlen:]
        return torch.LongTensor(hist_sids), torch.LongTensor(target_sid)


def evaluate_tiger(model, seqs, item_sids, device, maxlen=20, k=10):
    """评估: Hit@K, 检查 beam search 生成的候选是否包含目标"""
    model.eval()
    # 构建 SID -> item 映射
    sid_to_item = {}
    for item_id, sid in enumerate(item_sids):
        key = tuple(sid.tolist()) if isinstance(sid, np.ndarray) else tuple(sid)
        sid_to_item[key] = item_id

    hits = 0
    total = 0
    eval_seqs = seqs[:1000]  # 评估前 1000 个用户

    for seq in eval_seqs:
        if len(seq) < 3:
            continue
        hist = seq[:-1][-maxlen:]
        target = seq[-1]

        hist_sids = np.array([item_sids[i] for i in hist])
        src = torch.LongTensor(hist_sids).unsqueeze(0).to(device)

        with torch.no_grad():
            top_sids, scores = model.generate(src, beam_size=k)

        # 检查目标是否在候选中
        target_sid = tuple(item_sids[target].tolist())
        for candidate in top_sids:
            if tuple(candidate.cpu().tolist()) == target_sid:
                hits += 1
                break
        total += 1

    return hits / total if total > 0 else 0.0


def train_tiger(args, item_sids):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[TIGER] Device: {device}")

    # 加载用户序列
    seq_path = os.path.join(DATA_DIR, f"{args.dataset}_seqs.txt")
    seqs = []
    with open(seq_path, "r") as f:
        for line in f:
            items = list(map(int, line.strip().split()))
            if len(items) >= 3:
                seqs.append(items)
    print(f"[TIGER] Sequences: {len(seqs)}")

    dataset = TIGERDataset(seqs, item_sids, maxlen=args.maxlen, n_levels=args.n_levels)
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    print(f"[TIGER] Training samples: {len(dataset)}")

    model = TIGERModel(
        codebook_size=args.codebook_size,
        n_levels=args.n_levels,
        maxlen=args.maxlen,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_enc_layers=args.n_layers,
        n_dec_layers=args.n_layers,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_hit = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0
        n_batches = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch}", leave=False)
        for src_sids, tgt_sids in pbar:
            src_sids = src_sids.to(device)
            tgt_sids = tgt_sids.to(device)

            logits = model(src_sids, tgt_sids)
            loss = tiger_loss(logits, tgt_sids)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = epoch_loss / n_batches

        if epoch % args.eval_every == 0:
            hit10 = evaluate_tiger(model, seqs, item_sids, device, args.maxlen, k=10)
            print(f"Epoch {epoch:3d} | Loss: {avg_loss:.4f} | Hit@10: {hit10:.4f}")
            if hit10 > best_hit:
                best_hit = hit10
                torch.save(model.state_dict(), f"tiger_{args.dataset}.pt")
        else:
            print(f"Epoch {epoch:3d} | Loss: {avg_loss:.4f}")

    print(f"\n[TIGER] Best Hit@10: {best_hit:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TIGER (RQ-VAE + Generative Retrieval)")
    # Dataset
    parser.add_argument("--dataset", type=str, default="beauty")
    # RQ-VAE
    parser.add_argument("--rq_epochs", type=int, default=100)
    parser.add_argument("--rq_batch_size", type=int, default=256)
    parser.add_argument("--rq_lr", type=float, default=1e-3)
    parser.add_argument("--rq_hidden_dim", type=int, default=256)
    parser.add_argument("--rq_latent_dim", type=int, default=128)
    parser.add_argument("--n_levels", type=int, default=3)
    parser.add_argument("--codebook_size", type=int, default=256)
    # TIGER
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--maxlen", type=int, default=20)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--n_layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--eval_every", type=int, default=10)

    args = parser.parse_args()

    # Step 1: Train RQ-VAE
    sid_path = os.path.join(DATA_DIR, f"{args.dataset}_semantic_ids.npy")
    if os.path.exists(sid_path):
        print(f"Loading existing Semantic IDs from {sid_path}")
        item_sids = np.load(sid_path)
    else:
        item_sids = train_rqvae(args)

    # Step 2: Train TIGER
    train_tiger(args, item_sids)
