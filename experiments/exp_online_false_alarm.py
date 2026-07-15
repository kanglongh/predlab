"""
Online 协议下健康 bearing 误报测试
====================================

背景: exp_beta_online_rul.py 在 B1 (故障 bearing) 上跑了 online RUL, 但没测
      B2/3/4 (健康 bearing) 在同 online 协议下是否会误报.

如果健康 bearing 在 online 协议下会误报, 说明 online 方法的实用性有严重
问题 (工业上会把健康机器误判为故障). 必须公开这个测试.

协议 (与 exp_beta_online_rul.py 完全一致):
    对每个 t=k 独立完整流程:
    1. Online baseline: 用该 bearing 前 100 file (每个 bearing 自己的 baseline)
    2. Online 选维: 用 t=0 到 t=k 数据的 Welch t (early 100 vs recent 100), 取 top-5
    3. HI + CUSUM
    4. 报警检查: 连续 5 file HI > 3σ 阈值 → 报警

    评估: 报警是否触发. 健康 bearing 应该 "任何 t=k 都不报警" (无误报)

**关键**: baseline 用**该 bearing 自己**的前 100 file, 不用 B2/3/4 交叉基线
        (工业场景下每台机器只有自己的历史数据可以作 baseline)

输出:
    outputs/exp_online_false_alarm.csv
    outputs/exp_online_false_alarm.json
"""
from __future__ import annotations
import sys, pickle, json
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / 'data' / 'ims_cache'
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)


def hi_l2(X_sub, m, s):
    return np.linalg.norm((X_sub - m) / (s + 1e-10), axis=1)


def cusum_seq(hi, ref):
    c = np.zeros_like(hi)
    for i in range(len(hi)):
        c[i] = max(0, (c[i-1] if i > 0 else 0) + max(0, hi[i] - ref))
    return c


def welch_t_online(early_flat, recent_flat):
    """对每维算 Welch t 统计量 (recent vs early)."""
    m_e, m_r = early_flat.mean(0), recent_flat.mean(0)
    v_e, v_r = early_flat.var(0), recent_flat.var(0)
    n_e, n_r = early_flat.shape[0], recent_flat.shape[0]
    se = np.sqrt(v_e / n_e + v_r / n_r) + 1e-10
    return np.abs((m_r - m_e) / se)


def online_check_at_k(bearing_data, k, baseline_size=100, top_k_dims=5,
                       sigma_thr=3.0, persist_k=5):
    """
    在 t=k 时刻检查是否报警.

    Args:
        bearing_data: (n_file, n_seg, 120) 某个 bearing 的完整时序
        k: 当前时刻 (最多用 t=0 到 t=k-1 的数据)

    Returns:
        {
            'k': k,
            'phi_selected': [...],   # 选出的 5 维
            'alerted': bool,          # 是否在 t<=k 的任何时刻触发报警
            'alert_at': int or None,  # 首次报警 idx
        }
    """
    # Step 1: Baseline (前 100 file)
    baseline_data = bearing_data[:baseline_size].reshape(-1, 120)
    bm = baseline_data.mean(0)
    bs = baseline_data.std(0) + 1e-10

    # Step 2: Online 选维 (Welch t)
    early = baseline_data
    recent_start = max(baseline_size, k - 100)
    if k > recent_start + 10:
        recent = bearing_data[recent_start:k].reshape(-1, 120)
    else:
        recent = bearing_data[baseline_size:k].reshape(-1, 120) if k > baseline_size else early

    if recent.shape[0] < 10:
        return {
            'k': k, 'phi_selected': None,
            'alerted': False, 'alert_at': None,
            'status': 'insufficient_data'
        }

    scores = welch_t_online(early, recent)
    phi = np.argsort(scores)[::-1][:top_k_dims]

    # Step 3: HI + CUSUM
    bm_sub = bm[phi]
    bs_sub = bs[phi]
    hi = np.array([hi_l2(bearing_data[i][:, phi], bm_sub, bs_sub).mean() for i in range(k)])

    # 阈值 (前 baseline_size 个 HI 值算)
    hi_baseline = hi[:baseline_size]
    thr = hi_baseline.mean() + sigma_thr * hi_baseline.std()

    # Step 4: 报警检查 (persistence)
    above = hi > thr
    alert_at = None
    for i in range(baseline_size, k - persist_k + 1):
        if above[i:i+persist_k].all():
            alert_at = i + persist_k - 1
            break

    return {
        'k': k,
        'phi_selected': phi.tolist(),
        'alerted': alert_at is not None,
        'alert_at': int(alert_at) if alert_at is not None else None,
        'status': 'ok'
    }


def main():
    print(f'=== Online 协议下 B2/B3/B4 健康 bearing 误报测试 ===\n')

    bs = [np.load(CACHE / f'ims_cfd_bearing{i+1}.npy') for i in range(4)]
    with open(CACHE / 'ims_time_index.pkl', 'rb') as f:
        idx = pickle.load(f)
    n = idx['n_files']

    # 测试 11 个 t=k (跟实验 8 一致)
    k_values = [200, 300, 400, 500, 600, 700, 750, 800, 850, 900, 950]

    print(f'健康 bearing: B2, B3, B4 (全程无故障)')
    print(f'测试 t=k: {k_values}')
    print(f'协议: 与 exp_beta_online_rul.py 完全一致 (但 baseline 用该 bearing 自己的前 100 file)')
    print()

    all_results = {}
    for b_idx in [1, 2, 3]:  # B2, B3, B4
        bearing_name = f'B{b_idx+1}'
        print(f'--- {bearing_name} (健康 bearing) ---')
        print(f'{"t=k":<8}{"选出 top-5":<25}{"报警?":<10}{"报警 idx":<12}')

        results = []
        for k in k_values:
            r = online_check_at_k(bs[b_idx], k)
            r['bearing'] = bearing_name
            results.append(r)

            phi_str = str(r['phi_selected'][:3]) + '...' if r.get('phi_selected') else 'N/A'
            alert_s = '❌ 误报' if r['alerted'] else '✅ 正常'
            alert_at_s = str(r['alert_at']) if r['alert_at'] else '-'
            print(f'{k:<8}{phi_str:<25}{alert_s:<10}{alert_at_s:<12}')

        all_results[bearing_name] = results
        print()

    # === 汇总 ===
    print('=' * 70)
    print('汇总 · Online 协议下健康 bearing 误报率')
    print('=' * 70)

    print(f'\n{"bearing":<10}{"测试点数":<12}{"误报点数":<12}{"误报率":<10}')
    print('-' * 60)
    for b_name, results in all_results.items():
        total = len(results)
        alerts = sum(1 for r in results if r['alerted'])
        rate = alerts / total * 100
        status = '❌ 有误报' if alerts > 0 else '✅ 零误报'
        print(f'{b_name:<10}{total:<12}{alerts:<12}{rate:>5.1f}%    {status}')

    total_tests = sum(len(r) for r in all_results.values())
    total_alerts = sum(1 for r_list in all_results.values() for r in r_list if r['alerted'])
    print(f'\n总计: {total_alerts}/{total_tests} 次误报, 总误报率 {total_alerts/total_tests*100:.1f}%')

    # 保存
    import csv
    csv_fp = OUT / 'exp_online_false_alarm.csv'
    with open(csv_fp, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['bearing', 'k', 'alerted', 'alert_at', 'phi_selected'])
        w.writeheader()
        for r_list in all_results.values():
            for r in r_list:
                w.writerow({
                    'bearing': r['bearing'],
                    'k': r['k'],
                    'alerted': r['alerted'],
                    'alert_at': r['alert_at'] if r['alert_at'] else '',
                    'phi_selected': str(r['phi_selected']) if r.get('phi_selected') else '',
                })

    json_fp = OUT / 'exp_online_false_alarm.json'
    with open(json_fp, 'w', encoding='utf-8') as f:
        json.dump({
            'k_values': k_values,
            'per_bearing': {b: [
                {'k': r['k'], 'alerted': r['alerted'], 'alert_at': r['alert_at']}
                for r in r_list
            ] for b, r_list in all_results.items()},
            'summary': {
                b: {
                    'total_tests': len(r_list),
                    'total_alerts': sum(1 for r in r_list if r['alerted']),
                    'false_alarm_rate': sum(1 for r in r_list if r['alerted']) / len(r_list),
                }
                for b, r_list in all_results.items()
            },
            'grand_total': {
                'total_tests': total_tests,
                'total_alerts': total_alerts,
                'false_alarm_rate': total_alerts / total_tests,
            },
        }, f, indent=2, ensure_ascii=False)

    print(f'\nCSV → {csv_fp}')
    print(f'JSON → {json_fp}')


if __name__ == '__main__':
    main()
