# Generative Recommendation Models

生成式推荐模型的 PyTorch 实现，支持 GPU 训练。

## 模型

### 生成式检索 (最新范式)
- **TIGER** (NeurIPS 2023): RQ-VAE Semantic ID + Transformer Encoder-Decoder 自回归生成
- **MiniOneRec** (基于 OneRec, 快手 2025): Decoder-only 生成式推荐 + SFT + GRPO RL
- **RQ-VAE**: 残差量化变分自编码器, 将 item 映射为层次化 Semantic ID

### 经典生成式推荐
- **Multi-VAE** (WWW 2018): 变分自编码器协同过滤
- **SASRec** (ICDM 2018): 自注意力序列推荐

## 环境要求

- Python 3.11+, PyTorch 2.0+ (CUDA), NVIDIA GPU

## 快速开始

### TIGER (推荐)
```bash
# 1. 下载 Amazon Beauty 数据并生成 item embedding
python data/prepare_amazon.py --dataset beauty

# 2. 训练 RQ-VAE + TIGER (一个脚本搞定)
python train_tiger.py --dataset beauty --epochs 100
```

### MiniOneRec
```bash
# 先确保已训练 RQ-VAE (运行 train_tiger.py 会自动训练)

# SFT 阶段
python train_minionerec.py --dataset beauty --epochs 50

# SFT + RL (GRPO)
python train_minionerec.py --dataset beauty --epochs 50 --do_rl
```

### 经典模型
```bash
python data/prepare_data.py          # MovieLens-20M
python train_multivae.py --epochs 50
python train_sasrec.py --epochs 200
```

## 数据集

- **Amazon Review** (Beauty/Toys/Sports): TIGER, MiniOneRec 使用
- **MovieLens-20M**: Multi-VAE, SASRec 使用

## 评估指标

- Hit@K, Recall@K, NDCG@K
