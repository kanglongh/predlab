"""
Online 误报修复 · 参数扫描
==========================

问题: exp_online_false_alarm 显示 B2/3/4 在 online 协议下 66.7% 误报.

假设: 主要是 3σ 阈值 + persistence_k=5 太宽松, 让健康 bearing 的自然波动
      被 CUSUM 累积成假警报.

修复尝试 · 4 组配置扫描:
    v0 (基线): σ=3, persist=5           # 当前 exp_beta_online_rul.py 配置
    v1 (严格阈值): σ=4, persist=5
    v2 (强 persistence): σ=3, persist=10
    v3 (双严格): σ=4, persist=15

评估:
    对每种配置, 分别测 B1 (故障, 应该报警) 和 B2/3/4 (健康, 不应报警).
    目标: 找到能保持 B1 报警 + 减少 B2/3/4 误报的配置.
"""
from __future__ import annotations
import sys, pickle, json
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / 'data' / 'ims_cache'
OUT = ROOT / 'outputs'


def hi_l2(X_sub, m, s):
    return np.linalg.norm((X_sub - m) / (s + 1e-10), axis=1)


def cusum_seq(hi, ref):
    c = np.zeros_like(hi)
    for i in range(len(hi)):
        c[i] = max(0, (c[i-1] if i > 0 else 0) + max(0, hi[i] - ref))
    return c


def welch_t_online(early_flat, recent_flat):
    m_e, m_r = early_flat.mean(0), recent_flat.mean(0)
    v_e, v_r = early_flat.var(0), recent_flat.var(0)
    n_e, n_r = early_flat.shape[0], recent_flat.shape[0]
    se = np.sqrt(v_e / n_e + v_r / n_r) + 1e-10
    return np.abs((m_r - m_e) / se)


def online_at_k(bearing_data, k, baseline_size=100, top_k_dims=5,
                sigma_thr=3.0, persist_k=5):
    """给定 (σ, persist) 配置, 在 t=k 检查是否报警."""
    baseline_data = bearing_data[:baseline_size].reshape(-1, 120)
    bm = baseline_data.mean(0)
    bs = baseline_data.std(0) + 1e-10

    early = baseline_data
    recent_start = max(baseline_size, k - 100)
    if k > recent_start + 10:
        recent = bearing_data[recent_start:k].reshape(-1, 120)
    else:
        recent = bearing_data[baseline_size:k].reshape(-1, 120) if k > baseline_size else early

    if recent.shape[0] < 10:
        return None

    scores = welch_t_online(early, recent)
    phi = np.argsort(scores)[::-1][:top_k_dims]

    bm_sub = bm[phi]
    bs_sub = bs[phi]
    hi = np.array([hi_l2(bearing_data[i][:, phi], bm_sub, bs_sub).mean() for i in range(k)])

    hi_baseline = hi[:baseline_size]
    thr = hi_baseline.mean() + sigma_thr * hi_baseline.std()

    above = hi > thr
    alert_at = None
    for i in range(baseline_size, k - persist_k + 1):
        if above[i:i+persist_k].all():
            alert_at = i + persist_k - 1
            break

    return alert_at


def main():
    print(f'=== Online 误报修复参数扫描 ===\n')

    bs = [np.load(CACHE / f'ims_cfd_bearing{i+1}.npy') for i in range(4)]
    with open(CACHE / 'ims_time_index.pkl', 'rb') as f:
        idx = pickle.load(f)
    t, n = idx['timestamps'], idx['n_files']
    ttf = np.array([(t[-1] - t[i]).total_seconds() / 3600 for i in range(n)])

    k_values = [200, 300, 400, 500, 600, 700, 750, 800, 850, 900, 950]

    configs = [
        {'name': 'v0 基线',     'sigma': 3.0, 'persist': 5},
        {'name': 'v1 严阈值',   'sigma': 4.0, 'persist': 5},
        {'name': 'v2 强 persist', 'sigma': 3.0, 'persist': 10},
        {'name': 'v3 双严',     'sigma': 4.0, 'persist': 15},
        {'name': 'v4 极严',     'sigma': 5.0, 'persist': 20},
    ]

    print(f'{"配置":<20}{"B1 首次报警":<18}{"B1 报警提前":<15}'
          f'{"B2 误报数":<12}{"B3 误报数":<12}{"B4 误报数":<12}{"综合"}')
    print('-' * 120)

    for cfg in configs:
        sigma = cfg['sigma']
        persist = cfg['persist']

        # B1 报警时刻 (取最大的 k 时刻的报警, 相当于事后看)
        b1_alerts = []
        for k in k_values:
            a = online_at_k(bs[0], k, sigma_thr=sigma, persist_k=persist)
            if a is not None:
                b1_alerts.append(a)
        b1_first = min(b1_alerts) if b1_alerts else None
        b1_lead = ttf[b1_first] if b1_first is not None else 0

        # B2/3/4 各自的误报数
        false_alarms = []
        for b_idx in [1, 2, 3]:
            fa_count = 0
            for k in k_values:
                a = online_at_k(bs[b_idx], k, sigma_thr=sigma, persist_k=persist)
                if a is not None:
                    fa_count += 1
            false_alarms.append(fa_count)

        # 综合判决
        if b1_first is None:
            judge = '❌ B1 未报警'
        elif sum(false_alarms) == 0:
            judge = '✅ 完美: B1 报警 + 0 误报'
        elif sum(false_alarms) <= 3:
            judge = '⚠️ 少量误报'
        else:
            judge = '❌ 大量误报'

        b1_report = f'idx {b1_first}' if b1_first else '未报警'
        print(f'{cfg["name"]:<20}{b1_report:<18}{b1_lead:<15.1f}'
              f'{false_alarms[0]:<12}{false_alarms[1]:<12}{false_alarms[2]:<12}{judge}')

    print('\n=== 目标 ===')
    print('  找到 "B1 保持报警 (提前 40h+) + B2/3/4 零误报或极少" 的配置.')


if __name__ == '__main__':
    main()
