"""
Online 误报修复 · 方向 A · 跨 bearing 对照 baseline
====================================================

假设:
    健康 bearing 之间应该 "长得差不多". 外部干扰 / 载荷突变会同时影响所有
    bearing, 通过跨 bearing 对比可以消除.

修复:
    不用"该 bearing 自己的前 100 file"作 baseline, 改用"其他所有 bearing
    的当前时段" 作对照参照.

    对 bearing_i 在 t=k 时:
        - baseline_ref = 其他 3 个 bearing 在 t=k-100:k 时段的均值
        - HI(bearing_i, t) = ||X_i(t) - baseline_ref(t)|| / std_ref(t)
    若 bearing_i 显著偏离其他 bearing → 说明它异常, 报警

    这样"环境干扰"(所有 bearing 同时变化)会被消除, 只有真正的差异被识别.

评估:
    - B1: 应报警 (它跟 B2/3/4 显著不同)
    - B2/3/4: 应不报警 (它们跟其他健康 bearing 相似)
"""
from __future__ import annotations
import sys, pickle
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / 'data' / 'ims_cache'
OUT = ROOT / 'outputs'


def cusum_seq(hi, ref):
    c = np.zeros_like(hi)
    for i in range(len(hi)):
        c[i] = max(0, (c[i-1] if i > 0 else 0) + max(0, hi[i] - ref))
    return c


def cross_bearing_online_at_k(bearings, target_idx, k,
                              baseline_size=100, window=100,
                              top_k_dims=5,
                              sigma_thr=3.0, persist_k=5):
    """
    跨 bearing 对照的 online 报警检查.

    Args:
        bearings: list of (n_file, n_seg, 120), 全 4 个 bearing
        target_idx: 0=B1, 1=B2, 2=B3, 3=B4
        k: 当前时刻

    Returns:
        alert_at (int or None): 首次报警 idx
    """
    n_bearings = len(bearings)
    other_indices = [i for i in range(n_bearings) if i != target_idx]

    target = bearings[target_idx]

    # 阶段 1: 建立 baseline (前 100 file, 用 target 自己的前 100)
    # 因为初始阶段所有 bearing 都是健康的, target 自己的前 100 就够
    baseline_data = target[:baseline_size].reshape(-1, 120)
    bm = baseline_data.mean(0)
    bs = baseline_data.std(0) + 1e-10

    # 阶段 2: 选维 —— 用 "target vs 其他 bearing 的当前时段" 的最大差异维
    # 参照: 其他 bearing 在 recent 时段的数据
    recent_start = max(baseline_size, k - window)
    if k <= recent_start + 10:
        return None

    target_recent = target[recent_start:k].reshape(-1, 120)
    others_recent = np.vstack([bearings[o][recent_start:k].reshape(-1, 120) for o in other_indices])

    # Welch t: target_recent vs others_recent
    m_t, m_o = target_recent.mean(0), others_recent.mean(0)
    v_t, v_o = target_recent.var(0), others_recent.var(0)
    n_t, n_o = target_recent.shape[0], others_recent.shape[0]
    se = np.sqrt(v_t / n_t + v_o / n_o) + 1e-10
    scores = np.abs((m_t - m_o) / se)
    phi = np.argsort(scores)[::-1][:top_k_dims]

    # 阶段 3: 计算 HI 用**跨 bearing baseline**
    # HI(bearing_i, t) = ||target[i][:, phi] - others_recent.mean[phi]|| / others_recent.std[phi]
    others_baseline_mean = others_recent.mean(0)[phi]
    others_baseline_std = others_recent.std(0)[phi] + 1e-10

    hi = np.array([
        np.linalg.norm((target[i][:, phi] - others_baseline_mean) / others_baseline_std, axis=1).mean()
        for i in range(k)
    ])

    # 阈值: 用 target 前 baseline_size 的 HI 值算 (跟原方法一样, 保持对照)
    hi_baseline = hi[:baseline_size]
    thr = hi_baseline.mean() + sigma_thr * hi_baseline.std()

    # 报警检查
    above = hi > thr
    for i in range(baseline_size, k - persist_k + 1):
        if above[i:i+persist_k].all():
            return i + persist_k - 1

    return None


def main():
    print(f'=== 方向 A · 跨 bearing 对照 baseline ===\n')

    bearings = [np.load(CACHE / f'ims_cfd_bearing{i+1}.npy') for i in range(4)]
    with open(CACHE / 'ims_time_index.pkl', 'rb') as f:
        idx = pickle.load(f)
    t, n = idx['timestamps'], idx['n_files']
    ttf = np.array([(t[-1] - t[i]).total_seconds() / 3600 for i in range(n)])

    k_values = [200, 300, 400, 500, 600, 700, 750, 800, 850, 900, 950]

    # 测试所有 4 个 bearing
    print(f'{"Bearing":<10}{"是否故障":<10}{"11 个 t=k 报警数":<20}'
          f'{"首次报警 idx":<15}{"报警提前":<12}{"判决"}')
    print('-' * 110)

    all_results = {}
    for b_idx in range(4):
        bearing_name = f'B{b_idx+1}'
        is_faulty = (b_idx == 0)

        alerts = []
        for k in k_values:
            a = cross_bearing_online_at_k(bearings, b_idx, k)
            alerts.append(a)

        n_alerts = sum(1 for a in alerts if a is not None)
        first_alert = None
        for a in alerts:
            if a is not None:
                first_alert = a if first_alert is None else min(first_alert, a)

        lead_h = ttf[first_alert] if first_alert else 0

        # 判决
        if is_faulty:
            if first_alert is not None and lead_h >= 40:
                judge = f'✅ 故障 bearing 正确检测 (提前 {lead_h:.1f}h)'
            elif first_alert is not None:
                judge = f'⚠️ 故障 bearing 报警但提前量不足 ({lead_h:.1f}h)'
            else:
                judge = '❌ 故障 bearing 未报警'
        else:
            if n_alerts == 0:
                judge = '✅ 健康 bearing 无误报'
            elif n_alerts <= 2:
                judge = f'⚠️ 健康 bearing 少量误报 ({n_alerts}/11)'
            else:
                judge = f'❌ 健康 bearing 大量误报 ({n_alerts}/11)'

        all_results[bearing_name] = {
            'is_faulty': is_faulty,
            'n_alerts': n_alerts,
            'first_alert': first_alert,
            'lead_h': lead_h,
            'alerts_per_k': [{'k': k, 'alert_at': a} for k, a in zip(k_values, alerts)],
        }

        first_report = f'idx {first_alert}' if first_alert else '无报警'
        print(f'{bearing_name:<10}{"故障" if is_faulty else "健康":<10}'
              f'{n_alerts:<20}{first_report:<15}{lead_h:<12.1f}{judge}')

    # === 综合判决 ===
    print()
    print('=== 综合评估 ===')
    b1_ok = all_results['B1']['first_alert'] is not None and all_results['B1']['lead_h'] >= 40
    healthy_alerts = sum(all_results[f'B{i}']['n_alerts'] for i in [2, 3, 4])
    total_healthy_tests = 3 * len(k_values)
    healthy_rate = healthy_alerts / total_healthy_tests * 100

    print(f'  B1 (故障): {"✅ 报警" if b1_ok else "❌ 未报警"}, 提前 {all_results["B1"]["lead_h"]:.1f}h')
    print(f'  健康 bearing (B2/3/4) 总误报率: {healthy_alerts}/{total_healthy_tests} = {healthy_rate:.1f}%')

    if b1_ok and healthy_rate < 20:
        print(f'  → ✅ 修复成功! 方向 A 有效')
    elif b1_ok and healthy_rate < 40:
        print(f'  → ⚠️ 部分改善, 但健康 bearing 误报率仍偏高')
    else:
        print(f'  → ❌ 方向 A 未显著改善')

    # 存 JSON
    import json
    json_fp = OUT / 'exp_online_fix_A.json'
    with open(json_fp, 'w', encoding='utf-8') as f:
        json.dump({
            'method': 'cross_bearing_baseline',
            'per_bearing': all_results,
            'summary': {
                'B1_alerted': b1_ok,
                'B1_lead_h': all_results['B1']['lead_h'],
                'healthy_false_alarm_rate': healthy_rate,
                'total_healthy_tests': total_healthy_tests,
                'total_healthy_alerts': healthy_alerts,
            },
        }, f, indent=2, default=str, ensure_ascii=False)
    print(f'\nJSON → {json_fp}')


if __name__ == '__main__':
    main()
