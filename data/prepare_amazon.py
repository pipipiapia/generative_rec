"""Amazon Review 数据预处理 (适用于 TIGER / MiniOneRec)

下载 Amazon Review 数据集 (Beauty / Toys / Sports),
生成用户行为序列, 并用 Sentence Transformer 提取 item 文本 embedding,
作为 RQ-VAE 训练的输入.
"""

import os
import gzip
import json
import urllib.request
from collections import defaultdict

import numpy as np
import torch

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

# Amazon Review 2018 数据集 URL (5-core)
URLS = {
    "beauty": "https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_v2/categoryFilesSmall/All_Beauty.json.gz",
    "toys": "https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_v2/categoryFilesSmall/Toys_and_Games.json.gz",
    "sports": "https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_v2/categoryFilesSmall/Sports_and_Outdoors.json.gz",
}

META_URLS = {
    "beauty": "https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_v2/metaFiles2/meta_All_Beauty.json.gz",
    "toys": "https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_v2/metaFiles2/meta_Toys_and_Games.json.gz",
    "sports": "https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_v2/metaFiles2/meta_Sports_and_Outdoors.json.gz",
}


def download_file(url, path):
    if os.path.exists(path):
        print(f"  {os.path.basename(path)} already exists, skipping.")
        return
    print(f"  Downloading {url} ...")
    urllib.request.urlretrieve(url, path)


def load_jsonl_gz(path):
    data = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data


def prepare_amazon(dataset="beauty", min_items=5):
    """
    处理 Amazon 数据:
    1. 下载交互数据和 item 元数据
    2. 过滤低活跃用户 (< min_items 交互)
    3. 按时间排序生成用户行为序列
    4. 生成 item 文本描述 (用于 Sentence Transformer encoding)
    """
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    raw_dir = os.path.join(DATA_DIR, f"amazon_{dataset}")
    os.makedirs(raw_dir, exist_ok=True)

    # 下载
    review_path = os.path.join(raw_dir, "reviews.json.gz")
    meta_path = os.path.join(raw_dir, "meta.json.gz")
    download_file(URLS[dataset], review_path)
    download_file(META_URLS[dataset], meta_path)

    # 加载交互
    print("Loading reviews ...")
    reviews = load_jsonl_gz(review_path)
    user_items = defaultdict(list)
    for r in reviews:
        uid = r.get("reviewerID", "")
        iid = r.get("asin", "")
        ts = r.get("unixReviewTime", 0)
        if uid and iid:
            user_items[uid].append((ts, iid))

    # 过滤
    user_items = {u: sorted(items) for u, items in user_items.items() if len(items) >= min_items}
    all_items = set()
    for items in user_items.values():
        for _, iid in items:
            all_items.add(iid)

    # 编号
    item_map = {iid: idx for idx, iid in enumerate(sorted(all_items))}
    user_map = {uid: idx for idx, uid in enumerate(sorted(user_items.keys()))}
    n_users = len(user_map)
    n_items = len(item_map)
    print(f"Users: {n_users}, Items: {n_items}")

    # 生成用户序列
    user_seqs = {}
    for uid, items in user_items.items():
        user_seqs[user_map[uid]] = [item_map[iid] for _, iid in items]

    # 保存序列
    with open(os.path.join(PROCESSED_DIR, f"{dataset}_seqs.txt"), "w") as f:
        for uid in range(n_users):
            seq = user_seqs.get(uid, [])
            f.write(" ".join(map(str, seq)) + "\n")

    # 加载元数据, 构建 item 文本
    print("Loading item metadata ...")
    meta = load_jsonl_gz(meta_path)
    item_texts = {}
    for m in meta:
        asin = m.get("asin", "")
        if asin in item_map:
            title = m.get("title", "")
            brand = m.get("brand", "")
            category = ", ".join(m.get("category", [])[:3]) if m.get("category") else ""
            desc = m.get("description", "")
            if isinstance(desc, list):
                desc = " ".join(desc)
            text = f"title: {title}. brand: {brand}. category: {category}. {desc[:200]}"
            item_texts[item_map[asin]] = text

    # 填补缺失
    for idx in range(n_items):
        if idx not in item_texts:
            item_texts[idx] = f"item_{idx}"

    # 保存 item 文本
    with open(os.path.join(PROCESSED_DIR, f"{dataset}_item_texts.txt"), "w", encoding="utf-8") as f:
        for idx in range(n_items):
            f.write(item_texts[idx].replace("\n", " ").replace("\r", "") + "\n")

    # 保存元信息
    np.savez(
        os.path.join(PROCESSED_DIR, f"{dataset}_meta.npz"),
        n_users=n_users,
        n_items=n_items,
    )
    print(f"Amazon {dataset} data prepared.")
    return n_users, n_items


def generate_item_embeddings(dataset="beauty", model_name="all-MiniLM-L6-v2"):
    """
    用 Sentence Transformer 将 item 文本编码为 embedding

    如果没有安装 sentence-transformers, 会用随机 embedding 代替 (用于测试)
    """
    text_path = os.path.join(PROCESSED_DIR, f"{dataset}_item_texts.txt")
    emb_path = os.path.join(PROCESSED_DIR, f"{dataset}_item_embs.npy")

    if os.path.exists(emb_path):
        print(f"Embeddings already exist: {emb_path}")
        return np.load(emb_path)

    with open(text_path, "r", encoding="utf-8") as f:
        texts = [line.strip() for line in f]

    try:
        from sentence_transformers import SentenceTransformer

        print(f"Encoding {len(texts)} items with {model_name} ...")
        model = SentenceTransformer(model_name)
        embeddings = model.encode(texts, batch_size=256, show_progress_bar=True)
    except ImportError:
        print("sentence-transformers not installed, using random embeddings for testing.")
        embeddings = np.random.randn(len(texts), 384).astype(np.float32)

    np.save(emb_path, embeddings)
    print(f"Saved embeddings to {emb_path}, shape: {embeddings.shape}")
    return embeddings


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="beauty", choices=["beauty", "toys", "sports"])
    parser.add_argument("--min_items", type=int, default=5)
    args = parser.parse_args()

    prepare_amazon(args.dataset, args.min_items)
    generate_item_embeddings(args.dataset)
