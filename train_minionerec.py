"""MiniOneRec 完整训练流程

Step 1: 训练 RQ-VAE (如果尚未训练), 生成 Semantic ID
Step 2: SFT 阶段 — Decoder-only Transformer 学习生成下一个 item 的 SID
Step 3: RL 阶段 (可选) — GRPO 进一步优化
"""

import argparse
import copy
import os
import sys

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.rqvae import RQVAE
from models.minionerec import MiniOneRec, minionerec_sft_loss, GRPOTrainer

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "processed")


class MiniOneRecDataset(Dataset):
    """MiniOneRec 训练数据: 用户历史 SID 序列 + 目标 SID"""

    def __init__(self, seqs, item_sids, max_items=20, n_levels=3):
        self.samples = []
        self.n_levels = n_levels
        self.max_items = max_items

        for seq in seqs:
            if len(seq) < 3:
                continue
            for i in range(2, len(seq)):
                hist = seq[max(0, i - max_items) : i]
                target = seq[i]
                hist_sids = [item_sids[item].tolist() for item in hist]
                target_sid = item_sids[target].tolist()
                self.samples.append((hist_sids, target_sid))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        hist_sids, target_sid = self.samples[idx]
        # Pad
        pad_len = self.max_items - len(hist_sids)
        if pad_len > 0:
            hist_sids = [[0] * self.n_levels] * pad_len + hist_sids
        hist_sids = hist_sids[-self.max_items:]
        return torch.LongTensor(hist_sids), torch.LongTensor(target_sid)


def collate_fn_minionerec(batch, model):
    """自定义 collate: 将 batch 转换为模型输入格式"""
    hist_sids, target_sids = zip(*batch)
    hist_sids = torch.stack(hist_sids)
    target_sids = torch.stack(target_sids)
    token_ids, level_ids, target_ids = model.build_sequence(hist_sids, target_sids)
    return token_ids, level_ids, target_ids


def train_sft(args, item_sids):
    """SFT 阶段: 标准 next-token prediction"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[MiniOneRec SFT] Device: {device}")

    # 加载序列
    seq_path = os.path.join(DATA_DIR, f"{args.dataset}_seqs.txt")
    seqs = []
    with open(seq_path, "r") as f:
        for line in f:
            items = list(map(int, line.strip().split()))
            if len(items) >= 3:
                seqs.append(items)
    print(f"[MiniOneRec] Sequences: {len(seqs)}")

    dataset = MiniOneRecDataset(seqs, item_sids, max_items=args.max_items, n_levels=args.n_levels)
    print(f"[MiniOneRec] Training samples: {len(dataset)}")

    model = MiniOneRec(
        codebook_size=args.codebook_size,
        n_levels=args.n_levels,
        maxlen=args.maxlen,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # 手动 batch 处理 (因为 build_sequence 需要模型信息)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0
        n_batches = 0

        pbar = tqdm(dataloader, desc=f"SFT Epoch {epoch}", leave=False)
        for hist_sids, target_sids in pbar:
            hist_sids = hist_sids.to(device)
            target_sids = target_sids.to(device)

            token_ids, level_ids, target_ids = model.build_sequence(hist_sids, target_sids)
            logits = model(token_ids, level_ids)
            loss = minionerec_sft_loss(logits, target_ids)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = epoch_loss / n_batches
        print(f"SFT Epoch {epoch:3d} | Loss: {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), f"minionerec_sft_{args.dataset}.pt")

    print(f"[MiniOneRec SFT] Best loss: {best_loss:.4f}")
    return model


def train_rl(args, model, item_sids):
    """RL 阶段 (可选): GRPO 微调"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[MiniOneRec RL/GRPO] Device: {device}")

    # 冻结参考模型
    ref_model = copy.deepcopy(model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    trainer = GRPOTrainer(
        model=model,
        ref_model=ref_model,
        n_samples=args.rl_n_samples,
        kl_weight=args.rl_kl_weight,
        lr=args.rl_lr,
    )

    # 加载序列
    seq_path = os.path.join(DATA_DIR, f"{args.dataset}_seqs.txt")
    seqs = []
    with open(seq_path, "r") as f:
        for line in f:
            items = list(map(int, line.strip().split()))
            if len(items) >= 3:
                seqs.append(items)

    # 随机采样训练
    import random

    for epoch in range(1, args.rl_epochs + 1):
        model.train()
        epoch_loss = 0
        n_steps = min(args.rl_steps_per_epoch, len(seqs))

        batch_seqs = random.sample(seqs, n_steps)
        for seq in tqdm(batch_seqs, desc=f"RL Epoch {epoch}", leave=False):
            hist = seq[:-1][-args.max_items:]
            target = seq[-1]

            hist_sids = np.array([item_sids[i].tolist() for i in hist])
            target_sid = item_sids[target]

            sid_tensor = torch.LongTensor(hist_sids).unsqueeze(0).to(device)
            tgt_tensor = torch.LongTensor(target_sid).unsqueeze(0).to(device)

            loss = trainer.train_step(sid_tensor, tgt_tensor)
            epoch_loss += loss

        avg_loss = epoch_loss / n_steps
        print(f"RL Epoch {epoch:3d} | Loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), f"minionerec_rl_{args.dataset}.pt")
    print("[MiniOneRec RL] Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MiniOneRec")
    # Dataset
    parser.add_argument("--dataset", type=str, default="beauty")
    # RQ-VAE
    parser.add_argument("--n_levels", type=int, default=3)
    parser.add_argument("--codebook_size", type=int, default=256)
    # MiniOneRec
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--max_items", type=int, default=20, help="max items in history")
    parser.add_argument("--maxlen", type=int, default=200, help="max token sequence length")
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    # RL (optional)
    parser.add_argument("--do_rl", action="store_true", help="是否进行 GRPO RL 微调")
    parser.add_argument("--rl_epochs", type=int, default=5)
    parser.add_argument("--rl_steps_per_epoch", type=int, default=500)
    parser.add_argument("--rl_n_samples", type=int, default=4)
    parser.add_argument("--rl_kl_weight", type=float, default=0.1)
    parser.add_argument("--rl_lr", type=float, default=1e-5)

    args = parser.parse_args()

    # Load Semantic IDs
    sid_path = os.path.join(DATA_DIR, f"{args.dataset}_semantic_ids.npy")
    if not os.path.exists(sid_path):
        print(f"Semantic IDs not found. Please run train_tiger.py first to train RQ-VAE.")
        print(f"  python train_tiger.py --dataset {args.dataset}")
        sys.exit(1)

    item_sids = np.load(sid_path)
    print(f"Loaded Semantic IDs: {item_sids.shape}")

    # SFT
    model = train_sft(args, item_sids)

    # RL (optional)
    if args.do_rl:
        train_rl(args, model, item_sids)
