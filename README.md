# Transformer Sentiment Analysis

**Transformer 情感分析实验 | LSTM → Transformer on Sentiment140**

将任务三的 LSTM 情感分析项目核心架构迁移至 Transformer Encoder，并完成 **Original LSTM / Improved BiLSTM / Transformer 三模型对比实验**。针对 Transformer 实施 Warmup + 余弦退火、标签平滑、混合精度训练（AMP）等优化策略，并记录了从"无法收敛"到稳定训练的完整调试过程。

Migrate the LSTM sentiment pipeline to a Transformer Encoder and run a three-model comparison: Original LSTM / Improved BiLSTM / Transformer, with Warmup + cosine annealing, label smoothing, and mixed-precision training — including a full debugging log of the "failing to converge" problem.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 核心内容 | Highlights

- **架构迁移**：自注意力 + 正弦位置编码 + 4 层 Encoder + 平均池化（忽略 padding）
- **三模型对比**：Original LSTM / Improved BiLSTM / Transformer 全维度量化分析
- **优化策略**：Warmup + 余弦退火、标签平滑、AMP 混合精度、梯度裁剪、Padding Mask、Xavier 初始化
- **调试记录**：完整记录 Warmup 调度器未调用、学习率过高导致训练崩溃等典型陷阱
- **完整报告**：[transformer_report.md](transformer_report.md) 含逐 epoch 数据与深度分析

## 快速开始 | Quick Start

```bash
pip install -r requirements.txt
```

### 数据准备

脚本从 `data/` 目录读取以下文件（需自行下载）：

- `data/training.1600000.processed.noemoticon.csv`：[Sentiment140](https://www.kaggle.com/datasets/kazanova/sentiment140) 原始数据集
- `data/train-processed.csv`：预处理后的训练数据（首次运行自动生成）
- `data/glove.6B.300d.txt`：[GloVe 6B 300d](https://nlp.stanford.edu/projects/glove/) 预训练词向量（约 800MB）

### 运行

```bash
python transformer_sentiment.py
```

训练、对比表格与图表产物输出到 `results/` 目录。

## 项目结构 | Project Structure

```
├── transformer_sentiment.py     # 三模型对比主脚本（Original LSTM / BiLSTM / Transformer）
├── improved_lstm_sentiment.py   # LSTM 版对比脚本（独立复现）
├── transformer_report.md        # 完整实验报告（含逐 epoch 数据）
├── results/
│   ├── three_model_training_curves.png   # 三模型训练曲线对比
│   ├── three_model_lr_comparison.png     # 学习率调度对比
│   ├── three_model_structure_comparison.png
│   ├── three_model_performance_bar.png   # 综合性能柱状图
│   ├── three_model_comparison.json       # 三模型量化对比数据
│   ├── transformer_history.json
│   ├── improved_lstm_history.json
│   └── original_lstm_history.json
└── requirements.txt
```

## 实验结果 | Results

| 指标 | Original LSTM | Improved BiLSTM | Transformer |
|------|:---:|:---:|:---:|
| 测试准确率 | 50.00% | **80.22%** | 78.65% |
| 测试损失 | 0.6931 | 0.5732 | **0.5488** |
| 可训练参数量 | 6.16M | 6.87M | 8.22M |
| 训练总时间 | 92.5s | 152.8s | 263.1s |

BiLSTM 在 20 万条数据子集上准确率最高；Transformer 的测试损失更低（标签平滑带来的校准改善），且在大数据量下扩展潜力更大。

> 注：模型权重（`.pt`）体积较大未入库，训练脚本可自行复现。

## 开源协议 | License

本项目基于 [MIT License](LICENSE) 开源。
