"""
Hold-out 90/10 协议下 LSTM + 传统方法对比
==========================================

背景: 5-fold TimeSeriesSplit 协议下 LSTM 崩 (66h), band[29] 单维极好 (0.53h).
      但学界 RUL 论文用的是 hold-out 大部分数据训 (前 70-90%), 完全不同的协议.

      本实验用 hold-out 90/10 (前 90% 训, 后 10% 测) 复现学界主流协议,
      看 LSTM 和传统方法在此协议下的表现.

对比:
    协议 A · 5-fold TSCV (今晚主协议):
        LSTM: 66.33h
        band[29] 单维: 0.53h
        trend+PHI: 3.19h

    协议 B · hold-out 90/10 (学界主流, 本实验):
        LSTM: ???
        band[29] 单维: ???
        trend+PHI: ???
"""
from __future__ import annotations
import os, sys, pickle
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / 'data' / 'ims_cache'

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class SmallLSTM(nn.Module):
    def __init__(self, input_dim=120, embed_dim=16, hidden_dim=8, n_layers=1):
        super().__init__()
        self.embed = nn.Linear(input_dim, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, n_layers, batch_first=True)
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        e = self.embed(x)
        out, _ = self.lstm(e)
        last = out[:, -1, :]
        return self.output(last).squeeze(-1)


def train_lstm(X_tr, y_tr, X_te, y_te, epochs=50):
    model = SmallLSTM().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.L1Loss()

    tr_ds = TensorDataset(X_tr, y_tr)
    tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True)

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

    model.eval()
    with torch.no_grad():
        preds = model(X_te.to(DEVICE)).cpu().numpy()
    return mean_absolute_error(y_te.numpy(), preds)


def hi_l2(X, m, s):
    return np.linalg.norm((X - m) / (s + 1e-10), axis=1)


def cusum_seq(hi, ref):
    c = np.zeros_like(hi)
    for i in range(len(hi)):
        c[i] = max(0, (c[i-1] if i > 0 else 0) + max(0, hi[i] - ref))
    return c


def eval_traditional_holdout(bs, ttf, n, phi, train_ratio):
    """传统方法 hold-out 评估: 前 train_ratio 训, 后剩下的测."""
    bx = np.vstack([bs[i][:100].reshape(-1, 120) for i in [1, 2, 3]])
    if len(phi) == 1:
        bx_sub = bx[:, phi].ravel()
        bm, bs0 = float(bx_sub.mean()), float(bx_sub.std()) + 1e-10
        b1_hi = np.array([np.abs((bs[0][i][:, phi[0]] - bm) / bs0).mean() for i in range(n)])
        hp_list = []
        for b in [1, 2, 3]:
            for i in range(100):
                hp_list.append(np.abs((bs[b][i][:, phi[0]] - bm) / bs0).mean())
        hp = np.array(hp_list)
    else:
        bx_sub = bx[:, phi]
        bm, bs0 = bx_sub.mean(0), bx_sub.std(0) + 1e-10
        b1_hi = np.array([hi_l2(bs[0][i][:, phi], bm, bs0).mean() for i in range(n)])
        hp = np.concatenate([
            np.array([hi_l2(bs[b][i][:, phi], bm, bs0).mean() for i in range(100)])
            for b in [1, 2, 3]
        ])

    thr = hp.mean() + 3 * hp.std()
    alerts = np.where(b1_hi > thr)[0]
    if len(alerts) == 0:
        return -1
    a0 = int(alerts[0])
    cus = cusum_seq(b1_hi, hp.mean())
    X = cus[a0:].reshape(-1, 1)
    y = ttf[a0:]
    split = int(len(X) * train_ratio)
    if split < 5 or len(X) - split < 3:
        return -1
    lr = LinearRegression().fit(X[:split], y[:split])
    return mean_absolute_error(y[split:], lr.predict(X[split:]))


def main():
    print(f'=== Hold-out 90/10 + 70/30 协议对比 (LSTM + 传统方法) ===\n')

    b1 = np.load(CACHE / 'ims_cfd_bearing1.npy')
    bs = [np.load(CACHE / f'ims_cfd_bearing{i+1}.npy') for i in range(4)]
    with open(CACHE / 'ims_time_index.pkl', 'rb') as f:
        idx = pickle.load(f)
    t, n = idx['timestamps'], idx['n_files']
    ttf = np.array([(t[-1] - t[i]).total_seconds() / 3600 for i in range(n)], dtype=np.float32)

    print(f'数据: B1 (984, 10, 120), ttf 0-{ttf.max():.1f}h\n')

    # ============================================================
    # LSTM 部分
    # ============================================================
    X = torch.from_numpy(b1.astype(np.float32))
    y = torch.from_numpy(ttf)

    X_mean = X.reshape(-1, 120).mean(0)
    X_std = X.reshape(-1, 120).std(0) + 1e-8
    X = (X - X_mean) / X_std

    print(f'--- LSTM 部分 ---')
    for train_ratio in [0.9, 0.8, 0.7, 0.5]:
        split = int(len(X) * train_ratio)
        X_tr, X_te = X[:split], X[split:]
        y_tr, y_te = y[:split], y[split:]

        # 多次跑取平均 (LSTM 训练有随机性)
        maes = []
        for run in range(3):
            torch.manual_seed(42 + run)
            mae = train_lstm(X_tr, y_tr, X_te, y_te, epochs=50)
            maes.append(mae)
        print(f'  train_ratio={train_ratio}, n_tr={split}, n_te={len(X)-split}, '
              f'LSTM MAE = {np.mean(maes):.2f}h ± {np.std(maes):.2f}h (3 runs)')

    # ============================================================
    # 传统方法部分 (band[29] 单维 + trend+PHI 5 维)
    # ============================================================
    print(f'\n--- 传统方法部分 ---')
    print(f'\n[band[29] 单维]')
    for train_ratio in [0.9, 0.8, 0.7, 0.5]:
        mae = eval_traditional_holdout(bs, ttf, n, [56], train_ratio)
        print(f'  train_ratio={train_ratio}, MAE = {mae:.2f}h')

    print(f'\n[trend+PHI 5 维: (30, 53, 54, 110, 52)]')
    phi_trend = [30, 53, 54, 110, 52]
    for train_ratio in [0.9, 0.8, 0.7, 0.5]:
        mae = eval_traditional_holdout(bs, ttf, n, phi_trend, train_ratio)
        print(f'  train_ratio={train_ratio}, MAE = {mae:.2f}h')

    print(f'\n=== 综合对比 ===')
    print(f'  协议 A · 5-fold TimeSeriesSplit:')
    print(f'    LSTM (2.8k 参数):        66.33h ± 37.93h')
    print(f'    band[29] 单维:            0.53h ± 0.66h')
    print(f'    trend+PHI 5 维:          3.19h ± 1.39h')
    print(f'  协议 B · hold-out (刚跑):')
    print(f'    上面表格')


if __name__ == '__main__':
    main()
