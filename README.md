# Generative Recommendation Models

经典生成式推荐模型的 PyTorch 实现，支持 GPU 训练。

## 模型

- **Multi-VAE**: Variational Autoencoders for Collaborative Filtering (WWW 2018)
- **SASRec**: Self-Attentive Sequential Recommendation (ICDM 2018)

## 环境要求

- Python 3.11+
- PyTorch 2.0+ (CUDA)
- NVIDIA GPU

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 下载并预处理 MovieLens-20M 数据
python data/prepare_data.py

# 训练 Multi-VAE
python train_multivae.py --epochs 50 --lr 1e-3 --batch_size 512

# 训练 SASRec
python train_sasrec.py --epochs 200 --lr 1e-3 --batch_size 128 --maxlen 50
```

## 数据集

默认使用 MovieLens-20M，脚本会自动下载。

## 评估指标

- Recall@K
- NDCG@K
