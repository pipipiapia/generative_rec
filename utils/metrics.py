"""评估指标: Recall@K, NDCG@K"""

import numpy as np


def recall_at_k(scores, ground_truth, k=20):
    """
    Args:
        scores: (n_users, n_items) 预测分数
        ground_truth: (n_users, n_items) sparse matrix, 真实交互
    """
    topk = np.argpartition(-scores, k, axis=1)[:, :k]
    recalls = []
    for i in range(scores.shape[0]):
        gt = set(ground_truth[i].nonzero()[1]) if hasattr(ground_truth[i], 'nonzero') else set()
        if len(gt) == 0:
            continue
        hits = len(set(topk[i]) & gt)
        recalls.append(hits / min(k, len(gt)))
    return np.mean(recalls) if recalls else 0.0


def ndcg_at_k(scores, ground_truth, k=20):
    """Normalized Discounted Cumulative Gain@K"""
    topk_indices = np.argpartition(-scores, k, axis=1)[:, :k]
    # 对 topk 内部排序
    ndcgs = []
    for i in range(scores.shape[0]):
        gt = set(ground_truth[i].nonzero()[1]) if hasattr(ground_truth[i], 'nonzero') else set()
        if len(gt) == 0:
            continue
        row_scores = scores[i, topk_indices[i]]
        sorted_idx = topk_indices[i][np.argsort(-row_scores)]

        dcg = 0.0
        for rank, idx in enumerate(sorted_idx):
            if idx in gt:
                dcg += 1.0 / np.log2(rank + 2)
        # ideal DCG
        n_rel = min(len(gt), k)
        idcg = sum(1.0 / np.log2(r + 2) for r in range(n_rel))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
    return np.mean(ndcgs) if ndcgs else 0.0
