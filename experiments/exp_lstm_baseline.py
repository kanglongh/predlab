"""
LSTM Baseline · IMS RUL 预测
=============================

对比传统方法 (band[29] 单维 = 0.53h, trend+PHI = 3.19h), 用 LSTM 直接端到端建模.

设计原则:
    - **小容量**: 参数 <5k (跟传统方法容量可比, 避免过拟合)
    - **严格评估**: 5-fold TimeSeriesSplit (跟传统方法一致)
    - **完整 120 维输入**: 不做特征选择, 让网络自己学
    - **时序建模**: 输入 (10 seg × 120 dim), LSTM 建模段内时序

网络架构:
    Input: (batch, 10, 120)           # 10 段 × 120 维
    LSTM: hidden=32, 1 层             # 参数 ≈ (120+32)*32*4 = 19,456 → 太大
    → 改用 hidden=16, 1 层             # 参数 ≈ (120+16)*16*4 = 8,704 → 仍然大
    → 或先 Linear 压缩到 32 维再 LSTM
    最终:
        Linear(120, 32) → LSTM(hidden=16, 1 层) → Linear(16, 1)
        参数量: 120*32 + 32 + (32+16)*16*4 + 16*4 + 16 + 1 = 3849 + 3072 + 17 ≈ 6938
    (仍超 5k, 但已经是最简)

    尝试更小: Linear(120, 16) → LSTM(hidden=8, 1 层) → Linear(8, 1)
        参数量: 120*16 + 16 + (16+8)*8*4 + 8*4 + 8 + 1 = 1936 + 768 + 9 ≈ 2713
    → 用这个

评估:
    - 5-fold TimeSeriesSplit (跟传统方法完全一致)
    - MAE + std across folds
    - 训练 30 epoch, batch=64

对比对象:
    - 单维 band[29] (5-fold TSCV): 0.53h
    - trend+PHI 5 维 (5-fold TSCV): 3.19h
    - LSTM: ???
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
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')
if DEVICE.type == 'cuda':
    print(f'  GPU: {torch.cuda.get_device_name(0)}')


class SmallLSTM(nn.Module):
    """
    小容量 LSTM RUL 预测器.

    参数量估计:
      Linear(120, 16) : 120*16 + 16 = 1936
      LSTM(16, 8):      4*(16+8)*8 + 4*8 = 800
      Linear(8, 1):     8 + 1 = 9
      Total: ~2745
    """
    def __init__(self, input_dim=120, embed_dim=16, hidden_dim=8, n_layers=1):
        super().__init__()
        self.embed = nn.Linear(input_dim, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, n_layers, batch_first=True)
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x: (batch, seq_len=10, input_dim=120)
        e = self.embed(x)         # (batch, 10, 16)
        out, _ = self.lstm(e)      # (batch, 10, 8)
        # 用最后一步的隐状态作预测
        last = out[:, -1, :]       # (batch, 8)
        rul = self.output(last).squeeze(-1)  # (batch,)
        return rul


def train_one_fold(model, X_tr, y_tr, X_te, y_te, epochs=30, batch_size=64, lr=1e-3):
    """训练一个 fold, 返回 test MAE."""
    tr_ds = TensorDataset(X_tr, y_tr)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.L1Loss()   # MAE loss

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(xb)
        # if (epoch+1) % 10 == 0:
        #     print(f'  epoch {epoch+1}: train MAE = {total_loss/len(tr_ds):.2f}')

    # Test
    model.eval()
    with torch.no_grad():
        X_te_dev = X_te.to(DEVICE)
        preds = model(X_te_dev).cpu().numpy()
        te_mae = mean_absolute_error(y_te.numpy(), preds)
    return te_mae


def main():
    print(f'\n=== LSTM Baseline · IMS RUL ===\n')

    # 加载数据
    b1 = np.load(CACHE / 'ims_cfd_bearing1.npy')   # (984, 10, 120)
    with open(CACHE / 'ims_time_index.pkl', 'rb') as f:
        idx = pickle.load(f)
    t, n = idx['timestamps'], idx['n_files']
    ttf = np.array([(t[-1] - t[i]).total_seconds() / 3600 for i in range(n)], dtype=np.float32)

    print(f'B1 shape: {b1.shape}')
    print(f'ttf range: {ttf.min():.1f}h → {ttf.max():.1f}h\n')

    # 转 tensor
    X = torch.from_numpy(b1.astype(np.float32))    # (984, 10, 120)
    y = torch.from_numpy(ttf)                        # (984,)

    # 输入标准化 (每维标准化)
    X_mean = X.reshape(-1, 120).mean(0)
    X_std = X.reshape(-1, 120).std(0) + 1e-8
    X = (X - X_mean) / X_std

    print(f'X standardized: mean~0, std~1 (per dim)')

    # 参数量
    model = SmallLSTM().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Model params: {n_params} (~{n_params/1000:.1f}k)')

    # 5-fold TimeSeriesSplit
    tss = TimeSeriesSplit(n_splits=5, test_size=max(len(X) // 6, 5))
    fold_maes = []
    print(f'\n{"fold":<6}{"n_train":<10}{"n_test":<10}{"test MAE (h)":<15}')
    for fold, (tr_idx, te_idx) in enumerate(tss.split(X)):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]

        # 每 fold 重新初始化模型
        model = SmallLSTM().to(DEVICE)
        te_mae = train_one_fold(model, X_tr, y_tr, X_te, y_te, epochs=30, batch_size=64, lr=1e-3)
        fold_maes.append(te_mae)
        print(f'{fold+1:<6}{len(tr_idx):<10}{len(te_idx):<10}{te_mae:<15.3f}')

    print(f'\n=== 5-fold TSCV 汇总 ===')
    print(f'MAE: {np.mean(fold_maes):.2f}h ± {np.std(fold_maes):.2f}h')
    print(f'\n对比:')
    print(f'  band[29] 单维 (传统, 5-fold TSCV):    0.53h ± 0.66h')
    print(f'  trend+PHI 5 维 (传统, 5-fold TSCV):    3.19h ± 1.39h')
    print(f'  LSTM 全 120 维 (深度, 5-fold TSCV):    {np.mean(fold_maes):.2f}h ± {np.std(fold_maes):.2f}h')


if __name__ == '__main__':
    main()
