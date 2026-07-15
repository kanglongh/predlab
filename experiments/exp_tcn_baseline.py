"""
TCN (Temporal Convolutional Network) Baseline · IMS RUL
========================================================

背景:
    - LSTM (2.8k 参数) 在 5-fold TSCV 崩到 66h, hold-out 90% = 7.23h
    - MAMBA 装不上 (Windows + CUDA 13 环境不兼容)
    - TCN 是学界 RUL 论文另一主流架构 (Bai et al. 2018), 纯 PyTorch, 参数效率高

TCN 架构原理:
    - Dilated Causal Convolution: 增加 receptive field 但不用递归
    - 参数效率优于 LSTM (无门控参数)
    - 训练可并行, 快

模型设计 (小容量, 跟 LSTM/传统方法容量可比):
    Input:  (batch, 10, 120)              # 10 段 × 120 维 (视为长度 10 的序列)
    → Transpose to (batch, 120, 10)        # Conv1d 输入格式
    → Conv1d(120, 16, kernel=3, dilation=1) + ReLU
    → Conv1d(16, 8, kernel=3, dilation=2) + ReLU
    → GlobalAvgPool → (batch, 8)
    → Linear(8, 1)

    参数量估计: 120*16*3 + 16 + 16*8*3 + 8 + 8 + 1 ≈ 6193
    (跟 LSTM 2.8k 有点差距, 但仍是"小容量"级别)

评估:
    - 协议 A: 5-fold TimeSeriesSplit (跟 LSTM 完全一致)
    - 协议 B: hold-out 90/10 (学界主流)
    - 报告 MAE ± std (3 runs 平均)
"""
from __future__ import annotations
import os, sys, pickle
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / 'data' / 'ims_cache'

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')


class SmallTCN(nn.Module):
    """
    小容量 TCN.

    参数量: ~6k
    """
    def __init__(self, input_dim=120, hidden1=16, hidden2=8, kernel=3):
        super().__init__()
        # Dilated causal conv: 有效感受野 = 1 + 2*(kernel-1)*sum(dilations) = 1 + 2*2*3 = 13
        # 我们输入 seq_len=10, 所以 dilation=[1, 2] 覆盖 seq_len 足够
        self.conv1 = nn.Conv1d(input_dim, hidden1, kernel_size=kernel,
                               padding=(kernel-1) * 1, dilation=1)
        self.conv2 = nn.Conv1d(hidden1, hidden2, kernel_size=kernel,
                               padding=(kernel-1) * 2, dilation=2)
        self.dropout = nn.Dropout(0.1)
        self.output = nn.Linear(hidden2, 1)

    def forward(self, x):
        # x: (batch, 10, 120) → transpose 到 (batch, 120, 10)
        x = x.transpose(1, 2)
        # Conv1d 输出 (batch, 16, seq_len+padding)
        out = torch.relu(self.conv1(x))
        # 裁掉 causal padding 部分
        seq_len = 10
        out = out[:, :, :seq_len]  # keep 10
        out = self.dropout(out)
        out = torch.relu(self.conv2(out))
        out = out[:, :, :seq_len]
        # Global average pool
        out = out.mean(dim=2)  # (batch, hidden2)
        # 输出
        rul = self.output(out).squeeze(-1)
        return rul


def train_tcn(X_tr, y_tr, X_te, y_te, epochs=50, batch_size=64, lr=1e-3):
    model = SmallTCN().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.L1Loss()

    tr_ds = TensorDataset(X_tr, y_tr)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(epochs):
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(X_te.to(DEVICE)).cpu().numpy()
    return mean_absolute_error(y_te.numpy(), preds)


def main():
    print(f'\n=== TCN Baseline · IMS RUL ===\n')

    b1 = np.load(CACHE / 'ims_cfd_bearing1.npy').astype(np.float32)  # (984, 10, 120)
    with open(CACHE / 'ims_time_index.pkl', 'rb') as f:
        idx = pickle.load(f)
    t, n = idx['timestamps'], idx['n_files']
    ttf = np.array([(t[-1] - t[i]).total_seconds() / 3600 for i in range(n)], dtype=np.float32)

    X = torch.from_numpy(b1)
    y = torch.from_numpy(ttf)

    X_mean = X.reshape(-1, 120).mean(0)
    X_std = X.reshape(-1, 120).std(0) + 1e-8
    X = (X - X_mean) / X_std

    # 参数量
    model = SmallTCN().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'TCN 参数量: {n_params} (~{n_params/1000:.1f}k)')

    # ============================================================
    # 协议 A: 5-fold TSCV (跟 LSTM 一致)
    # ============================================================
    print(f'\n--- 协议 A · 5-fold TimeSeriesSplit ---')
    tss = TimeSeriesSplit(n_splits=5, test_size=max(len(X) // 6, 5))
    fold_maes_tscv = []
    print(f'{"fold":<6}{"n_train":<10}{"n_test":<10}{"MAE (h)":<15}')
    for fold, (tr_idx, te_idx) in enumerate(tss.split(X)):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]

        # 3 次跑平均
        maes = []
        for run in range(3):
            torch.manual_seed(42 + run)
            mae = train_tcn(X_tr, y_tr, X_te, y_te, epochs=50)
            maes.append(mae)
        avg_mae = np.mean(maes)
        fold_maes_tscv.append(avg_mae)
        print(f'{fold+1:<6}{len(tr_idx):<10}{len(te_idx):<10}{avg_mae:<15.3f}')
    print(f'5-fold 平均: {np.mean(fold_maes_tscv):.2f}h ± {np.std(fold_maes_tscv):.2f}h')

    # ============================================================
    # 协议 B: hold-out 90/10, 80/20, 70/30
    # ============================================================
    print(f'\n--- 协议 B · Hold-out ---')
    holdout_results = {}
    for train_ratio in [0.9, 0.8, 0.7, 0.5]:
        split = int(len(X) * train_ratio)
        X_tr, X_te = X[:split], X[split:]
        y_tr, y_te = y[:split], y[split:]

        maes = []
        for run in range(3):
            torch.manual_seed(42 + run)
            mae = train_tcn(X_tr, y_tr, X_te, y_te, epochs=50)
            maes.append(mae)
        holdout_results[train_ratio] = (np.mean(maes), np.std(maes))
        print(f'  train_ratio={train_ratio}: TCN MAE = {np.mean(maes):.2f}h ± {np.std(maes):.2f}h')

    # ============================================================
    # 汇总
    # ============================================================
    print(f'\n=== 综合对比 ===\n')
    print(f'  {"方法":<25}{"5-fold TSCV":<25}{"hold-out 90/10"}')
    print(f'  {"-"*25}{"-"*25}{"-"*25}')
    print(f'  {"band[29] 单维 (~3 params)":<25}{"0.53h ± 0.66h":<25}{"0.45h"}')
    print(f'  {"trend+PHI 5 维":<25}{"3.19h ± 1.39h":<25}{"3.34h"}')
    print(f'  {"LSTM (2.8k params)":<25}{"66.33h ± 37.93h":<25}{"7.23h ± 0.15h"}')
    print(f'  {"TCN (~6k params)":<25}{f"{np.mean(fold_maes_tscv):.2f}h ± {np.std(fold_maes_tscv):.2f}h":<25}'
          f'{holdout_results[0.9][0]:.2f}h ± {holdout_results[0.9][1]:.2f}h')


if __name__ == '__main__':
    main()
