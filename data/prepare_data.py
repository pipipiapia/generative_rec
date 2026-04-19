"""数据下载与预处理脚本 — MovieLens-20M"""

import os
import sys
import zipfile
import urllib.request
import numpy as np
import pandas as pd
from scipy import sparse

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(DATA_DIR, "ml-20m")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

ML20M_URL = "https://files.grouplens.org/datasets/movielens/ml-20m.zip"
ML20M_ZIP = os.path.join(DATA_DIR, "ml-20m.zip")


def download():
    if os.path.exists(RAW_DIR):
        print("Raw data already exists, skipping download.")
        return
    print(f"Downloading MovieLens-20M from {ML20M_URL} ...")
    urllib.request.urlretrieve(ML20M_URL, ML20M_ZIP)
    print("Extracting ...")
    with zipfile.ZipFile(ML20M_ZIP, "r") as zf:
        zf.extractall(DATA_DIR)
    os.remove(ML20M_ZIP)
    print("Done.")


def preprocess(min_items=5, min_users=0, test_ratio=0.2):
    """
    处理流程:
    1. 过滤评分 >= 3.5 的交互 (隐式反馈)
    2. 过滤交互数 < min_items 的用户
    3. 对 Multi-VAE: 按用户随机划分 train/valid/test
    4. 对 SASRec: 按时间排序, 最后一个交互为 test, 倒数第二个为 valid
    """
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    print("Loading ratings ...")
    df = pd.read_csv(os.path.join(RAW_DIR, "ratings.csv"))
    # 隐式反馈: 只保留评分 >= 3.5
    df = df[df["rating"] >= 3.5]

    # 过滤低活跃用户
    user_counts = df["userId"].value_counts()
    active_users = user_counts[user_counts >= min_items].index
    df = df[df["userId"].isin(active_users)]

    # 重新编号
    user_map = {u: i for i, u in enumerate(sorted(df["userId"].unique()))}
    item_map = {m: i for i, m in enumerate(sorted(df["movieId"].unique()))}
    df["uid"] = df["userId"].map(user_map)
    df["iid"] = df["movieId"].map(item_map)

    n_users = len(user_map)
    n_items = len(item_map)
    print(f"Users: {n_users}, Items: {n_items}, Interactions: {len(df)}")

    # === Multi-VAE 数据: 随机划分 ===
    print("Preparing Multi-VAE splits ...")
    np.random.seed(42)
    user_ids = np.arange(n_users)
    np.random.shuffle(user_ids)

    n_test = int(n_users * test_ratio)
    n_valid = n_test
    n_train = n_users - n_test - n_valid

    train_users = set(user_ids[:n_train])
    valid_users = set(user_ids[n_train : n_train + n_valid])
    test_users = set(user_ids[n_train + n_valid :])

    def build_sparse(user_set, hold_out=True):
        sub = df[df["uid"].isin(user_set)].copy()
        if not hold_out:
            rows = sub["uid"].values
            cols = sub["iid"].values
            mat = sparse.csr_matrix(
                (np.ones(len(rows)), (rows, cols)), shape=(n_users, n_items)
            )
            return mat, None

        train_rows, train_cols = [], []
        test_rows, test_cols = [], []
        for uid, group in sub.groupby("uid"):
            items = group["iid"].values
            np.random.shuffle(items)
            n_ho = max(1, int(len(items) * 0.2))
            test_rows.extend([uid] * n_ho)
            test_cols.extend(items[:n_ho])
            train_rows.extend([uid] * (len(items) - n_ho))
            train_cols.extend(items[n_ho:])

        tr = sparse.csr_matrix(
            (np.ones(len(train_rows)), (train_rows, train_cols)),
            shape=(n_users, n_items),
        )
        te = sparse.csr_matrix(
            (np.ones(len(test_rows)), (test_rows, test_cols)),
            shape=(n_users, n_items),
        )
        return tr, te

    train_data, _ = build_sparse(train_users, hold_out=False)
    valid_tr, valid_te = build_sparse(valid_users, hold_out=True)
    test_tr, test_te = build_sparse(test_users, hold_out=True)

    sparse.save_npz(os.path.join(PROCESSED_DIR, "vae_train.npz"), train_data)
    sparse.save_npz(os.path.join(PROCESSED_DIR, "vae_valid_tr.npz"), valid_tr)
    sparse.save_npz(os.path.join(PROCESSED_DIR, "vae_valid_te.npz"), valid_te)
    sparse.save_npz(os.path.join(PROCESSED_DIR, "vae_test_tr.npz"), test_tr)
    sparse.save_npz(os.path.join(PROCESSED_DIR, "vae_test_te.npz"), test_te)

    # === SASRec 数据: 按时间排序 ===
    print("Preparing SASRec splits ...")
    df_sorted = df.sort_values(["uid", "timestamp"])
    user_seqs = df_sorted.groupby("uid")["iid"].apply(list).to_dict()

    with open(os.path.join(PROCESSED_DIR, "sasrec_data.txt"), "w") as f:
        for uid in range(n_users):
            seq = user_seqs.get(uid, [])
            f.write(" ".join(map(str, seq)) + "\n")

    # 保存元信息
    np.savez(
        os.path.join(PROCESSED_DIR, "meta.npz"), n_users=n_users, n_items=n_items
    )
    print("All data prepared.")


if __name__ == "__main__":
    download()
    preprocess()
