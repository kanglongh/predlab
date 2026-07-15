"""
生成主 README 需要的核心图 · 2 张
================================

图 1 · 5×3 对比矩阵 (5 方法 × 3 协议)
图 2 · Online RUL 曲线 (11 个 t=k 点的预测 vs 真实)

保存到 outputs/figures/
"""
from __future__ import annotations
import os, sys, pickle
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'outputs' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['axes.unicode_minus'] = False
try:
    import matplotlib.font_manager as fm
    for name in ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']:
        if any(name in f.name for f in fm.fontManager.ttflist):
            matplotlib.rcParams['font.family'] = name
            break
except Exception:
    pass


def figure1_comparison_matrix():
    """图 1 · 5 方法 × 3 协议 · 参数效率对比矩阵"""

    methods = ['band[29]\n单维', 'trend+PHI\n5维', 'Online\n自适应', 'LSTM', 'TCN']
    n_params = [3, 15, 15, 2777, 6177]

    # MAE 矩阵 (行: 方法, 列: 协议)
    protocols = ['5-fold TSCV', 'Hold-out 90/10', '严格 Online']
    mae_matrix = np.array([
        [0.53,   0.45,   np.nan],   # band[29] 单维
        [3.19,   3.34,   np.nan],   # trend+PHI
        [np.nan, np.nan, 3.46],     # Online 自适应
        [66.33,  7.23,   np.nan],   # LSTM
        [25.67,  24.10,  np.nan],   # TCN
    ])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5),
                                    gridspec_kw={'width_ratios': [2.5, 1]})

    # ==================== 左图 · MAE 热图 ====================
    # 对数尺度上色, 因为 0.5h 和 66h 差 100+ 倍
    mae_log = np.log10(mae_matrix + 0.1)  # 加 0.1 避免 log(0)
    vmin, vmax = np.log10(0.1), np.log10(70)

    im = ax1.imshow(mae_log, cmap='RdYlGn_r', vmin=vmin, vmax=vmax, aspect='auto')

    # 数字标注
    for i in range(len(methods)):
        for j in range(len(protocols)):
            val = mae_matrix[i, j]
            if not np.isnan(val):
                # 白字/黑字自适应
                color = 'white' if mae_log[i, j] > (vmin + vmax) / 2 else 'black'
                ax1.text(j, i, f'{val:.2f}h',
                         ha='center', va='center',
                         color=color, fontsize=13, fontweight='bold')
            else:
                ax1.text(j, i, '—', ha='center', va='center',
                         color='gray', fontsize=13)

    ax1.set_xticks(range(len(protocols)))
    ax1.set_xticklabels(protocols, fontsize=11)
    ax1.set_yticks(range(len(methods)))
    ax1.set_yticklabels(methods, fontsize=10.5)
    ax1.set_title('MAE (h) · 5 方法 × 3 评估协议', fontsize=13, pad=12)

    # 颜色 bar
    cbar = plt.colorbar(im, ax=ax1, fraction=0.04, pad=0.02)
    cbar.set_label('log10(MAE + 0.1)', fontsize=9)

    # ==================== 右图 · 参数量 bar ====================
    y_pos = range(len(methods))
    colors_bar = ['#2ca02c', '#2ca02c', '#2ca02c', '#d62728', '#d62728']
    ax2.barh(y_pos, n_params, color=colors_bar, alpha=0.7, log=True)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])  # 跟左图共享
    ax2.set_xlabel('参数量 (log 刻度)', fontsize=11)
    ax2.set_title('参数量对比', fontsize=13, pad=12)
    ax2.set_xscale('log')
    ax2.set_xlim(1, 10000)
    ax2.invert_yaxis()

    # 标注每个 bar
    for i, n in enumerate(n_params):
        if n < 100:
            label = f'{n} params'
        elif n < 10000:
            label = f'{n/1000:.1f}k'
        ax2.text(n * 1.3, i, label, va='center', fontsize=10)

    ax2.grid(axis='x', alpha=0.3, which='both')

    plt.suptitle('Predlab · 5 方法 × 3 协议 · 完整对比矩阵',
                 fontsize=14, y=1.02, fontweight='bold')
    plt.tight_layout()

    fp = OUT / 'fig1_comparison_matrix.png'
    plt.savefig(fp, dpi=130, bbox_inches='tight')
    plt.close()
    print(f'  → {fp}')


def figure2_online_rul_curve():
    """图 2 · Online RUL 曲线 (11 个 t=k 点)"""

    # 数据 (从 exp_beta_online_rul 输出)
    k_values = [200, 300, 400, 500, 600, 700, 750, 800, 850, 900, 950]
    ttf_true = [130.5, 113.8, 97.17, 80.50, 63.83, 47.17, 38.83, 30.50, 22.17, 13.83, 5.50]
    rul_pred = [None, None, 96.65, 80.66, 63.66, 44.99, 34.57, 27.04, 16.39, 7.82, -3.07]
    alert_idx = [None, None, 254, 254, 536, 536, 536, 551, 546, 537, 537]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True,
                                    gridspec_kw={'height_ratios': [3, 1]})

    # ==================== 上图 · RUL 预测 vs 真实 ====================
    # 参考线 · 真实 ttf
    ax1.plot(k_values, ttf_true, 'o-', color='#2ca02c', linewidth=2, markersize=10,
             label='真实 RUL (Ground Truth)', zorder=3)

    # 预测点
    valid_k = [k for k, p in zip(k_values, rul_pred) if p is not None]
    valid_pred = [p for p in rul_pred if p is not None]
    ax1.plot(valid_k, valid_pred, 's-', color='#d62728', linewidth=2, markersize=10,
             label='Predlab Online 预测', zorder=3)

    # 未报警点标注
    for k, p in zip(k_values, rul_pred):
        if p is None:
            i = k_values.index(k)
            ax1.plot(k, ttf_true[i], 'x', color='gray', markersize=12, markeredgewidth=2)
            ax1.text(k, ttf_true[i] + 5, 'No\nAlert', ha='center', fontsize=8, color='gray')

    # 误差填充
    for k, p, t in zip(k_values, rul_pred, ttf_true):
        if p is not None:
            ax1.plot([k, k], [p, t], '--', color='gray', alpha=0.4)

    ax1.set_ylabel('RUL (h)', fontsize=12)
    ax1.set_title('Predlab Online RUL 预测 · 每 t=k 严格 online 评估',
                  fontsize=13, pad=10)
    ax1.legend(fontsize=10, loc='upper right')
    ax1.grid(alpha=0.3)
    ax1.axhline(0, color='k', linewidth=0.5, alpha=0.5)

    # 标注中期最优
    ax1.annotate('MAE 0.16h\n(中期最优)',
                 xy=(500, 80.5), xytext=(560, 105),
                 fontsize=9, color='darkred',
                 arrowprops=dict(arrowstyle='->', color='darkred', alpha=0.6))

    # ==================== 下图 · 报警状态 ====================
    alert_status = [0 if a is None else 1 for a in alert_idx]
    colors_alert = ['#cccccc' if a is None else '#ff7f0e' for a in alert_idx]

    ax2.bar(k_values, [1]*len(k_values), width=30, color=colors_alert, alpha=0.7)
    ax2.set_ylim(0, 1.5)
    ax2.set_yticks([])
    ax2.set_xlabel('t=k (评估时刻, IMS file 索引)', fontsize=11)

    # 报警状态标注
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#cccccc', alpha=0.7, label='未报警'),
        Patch(facecolor='#ff7f0e', alpha=0.7, label='已报警'),
    ]
    ax2.legend(handles=legend_elements, loc='center right', fontsize=9)
    ax2.set_title('报警状态', fontsize=10, pad=5)

    plt.suptitle('严格 online 协议 · 11 个测试点 · 9 个成功预测 · 平均 MAE 3.46h',
                 fontsize=12, y=0.995, fontweight='bold')
    plt.tight_layout()

    fp = OUT / 'fig2_online_rul_curve.png'
    plt.savefig(fp, dpi=130, bbox_inches='tight')
    plt.close()
    print(f'  → {fp}')


if __name__ == '__main__':
    print('生成 README 核心图...\n')
    print('[1/2] 图 1 · 5×3 对比矩阵')
    figure1_comparison_matrix()
    print()
    print('[2/2] 图 2 · Online RUL 曲线')
    figure2_online_rul_curve()
    print()
    print(f'完成 · 图保存在 {OUT}')
