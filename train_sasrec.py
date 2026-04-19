"""SASRec 训练脚本"""

import argparse
import os
import sys
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.sasrec import SASRec

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "processed")


class SASRecDataset(Dataset):
    """SASRec 训练数据集: 每个用户的序列, 最后一个为 test, 倒数第二个为 valid"""

    def __init__(self, seqs, n_items, maxlen, mode="train"):
        self.seqs = seqs
        self.n_items = n_items
        self.maxlen = maxlen
        self.mode = mode

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        seq = self.seqs[idx]
        if len(seq) < 3:
            # 序列太短, 跳过
            seq = seq * 3  # repeat

        if self.mode == "train":
            # 训练: 用 seq[:-2], target 是 seq[1:-1] (teacher forcing)
            input_seq = seq[:-2]
            target_seq = seq[1:-1]
        elif self.mode == "valid":
            input_seq = seq[:-1]
            target_seq = seq[1:]
        else:  # test
            input_seq = seq[:]
            target_seq = seq[1:] + [0]  # padding last

        # 截断和 padding
        input_seq = input_seq[-self.maxlen :]
        target_seq = target_seq[-self.maxlen :]

        pad_len = self.maxlen - len(input_seq)
        # item ids 从 1 开始, 0 为 padding
        input_ids = [0] * pad_len + [x + 1 for x in input_seq]
        target_ids = [0] * pad_len + [x + 1 for x in target_seq]

        return torch.LongTensor(input_ids), torch.LongTensor(target_ids)


def load_sequences():
    meta = np.load(os.path.join(DATA_DIR, "meta.npz"))
    n_items = int(meta["n_items"])

    seqs = []
    with open(os.path.join(DATA_DIR, "sasrec_data.txt"), "r") as f:
        for line in f:
            items = list(map(int, line.strip().split()))
            if len(items) >= 3:
                seqs.append(items)
    return seqs, n_items


def evaluate_sasrec(model, seqs, n_items, maxlen, device, k=20, mode="valid"):
    model.eval()
    recalls, ndcgs = [], []

    with torch.no_grad():
        for seq in seqs:
            if len(seq) < 3:
                continue

            if mode == "valid":
                input_seq = seq[:-2]
                target = seq[-2]
            else:
                input_seq = seq[:-1]
                target = seq[-1]

            input_seq = input_seq[-maxlen:]
            pad_len = maxlen - len(input_seq)
            input_ids = [0] * pad_len + [x + 1 for x in input_seq]

            x = torch.LongTensor([input_ids]).to(device)
            scores = model.predict(x).squeeze(0)  # (n_items+1,)
            scores = scores.cpu().numpy()

            target_id = target + 1  # +1 因为 0 是 padding

            # 随机采样 100 个负样本 + 1 个正样本 进行评估 (标准做法)
            neg_items = random.sample(
                [i for i in range(1, n_items + 1) if i != target_id], min(100, n_items - 1)
            )
            candidates = [target_id] + neg_items
            cand_scores = scores[candidates]

            rank = np.sum(cand_scores > cand_scores[0]) + 1
            recalls.append(1.0 if rank <= k else 0.0)
            ndcgs.append(1.0 / np.log2(rank + 1) if rank <= k else 0.0)

    return np.mean(recalls), np.mean(ndcgs)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    seqs, n_items = load_sequences()
    print(f"Sequences: {len(seqs)}, Items: {n_items}")

    dataset = SASRecDataset(seqs, n_items, args.maxlen, mode="train")
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=0
    )

    model = SASRec(
        n_items=n_items,
        maxlen=args.maxlen,
        hidden_dim=args.hidden_dim,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98))
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # ignore padding
    writer = SummaryWriter()

    best_ndcg = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0
        n_batches = 0

        for input_ids, target_ids in dataloader:
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)

            logits = model(input_ids)  # (batch, maxlen, n_items+1)
            # Reshape for cross entropy
            loss = criterion(logits.view(-1, n_items + 1), target_ids.view(-1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        writer.add_scalar("train/loss", avg_loss, epoch)

        if epoch % args.eval_every == 0:
            # 随机采样 5000 个用户评估 (加速)
            eval_seqs = random.sample(seqs, min(5000, len(seqs)))
            r10, n10 = evaluate_sasrec(
                model, eval_seqs, n_items, args.maxlen, device, k=10, mode="valid"
            )
            print(
                f"Epoch {epoch:3d} | Loss: {avg_loss:.4f} | "
                f"Valid Hit@10: {r10:.4f} | Valid NDCG@10: {n10:.4f}"
            )
            writer.add_scalar("valid/hit@10", r10, epoch)
            writer.add_scalar("valid/ndcg@10", n10, epoch)

            if n10 > best_ndcg:
                best_ndcg = n10
                torch.save(model.state_dict(), "best_sasrec.pt")

    # Test
    model.load_state_dict(torch.load("best_sasrec.pt", weights_only=True))
    eval_seqs = random.sample(seqs, min(5000, len(seqs)))
    r10, n10 = evaluate_sasrec(
        model, eval_seqs, n_items, args.maxlen, device, k=10, mode="test"
    )
    print(f"\nTest Hit@10: {r10:.4f} | Test NDCG@10: {n10:.4f}")
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SASRec")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--maxlen", type=int, default=50)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--n_heads", type=int, default=2)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--eval_every", type=int, default=10)
    args = parser.parse_args()
    train(args)
