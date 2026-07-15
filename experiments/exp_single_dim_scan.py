"""
Sanity Check · 扫遍所有 120 维, 每维单独作为 HI 的效果
=======================================================

如果 idx 83 (band[56]) 单独就能到 0.31h, 那问题:
    - 它是全 120 维里最优的单维吗?
    - 还是有其他 idx 单独更好?

跑法: 对每个 idx d ∈ [0, 120), 用 [d] 作 phi, 跑 hold-out 0.7 评估.
      按 MAE 排序, 看 top-10.

如果 idx 83 是全维 top-1 → 归因故事闭环: "1 维就够"
如果有其他 idx 更好 → 还需要继续找
"""
from __future__ import annotations
import os, sys, pickle
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

CACHE = ROOT / 'data' / 'ims_cache'
TIME_NAMES = ['Mean', 'Std', 'RMS', 'Peak', 'P2P', 'MeanAbs',
              'SRA', 'Skew', 'Kurt', 'Crest', 'Impulse', 'Shape']


def dim_to_module(idx: int) -> str:
    if idx < 12:
        return f'time[{idx}] · {TIME_NAMES[idx]}'
    if idx < 27:
        return f'freq[{idx-12}]'
    if idx < 91:
        return f'band[{idx-27}]'
    if idx < 103:
        return f'peaks[{idx-91}]'
    return f'cepstral[{idx-103}]'


def cusum_seq(hi, ref):
    c = np.zeros_like(hi)
    for i in range(len(hi)):
        c[i] = max(0, (c[i - 1] if i > 0 else 0) + max(0, hi[i] - ref))
    return c


def eval_single_dim(bs, ttf, n, d, train_ratio=0.7):
    """单维 hold-out 评估. 返回 (alert_idx, lead_h, mae_holdout, mae_cv)."""
    bx = np.vstack([bs[i][:100].reshape(-1, 120) for i in [1, 2, 3]])
    bx_sub = bx[:, d]
    bm, bs0 = float(bx_sub.mean()), float(bx_sub.std()) + 1e-10

    b1_hi = np.array([np.abs((bs[0][i][:, d] - bm) / bs0).mean() for i in range(n)])
    hp_list = []
    for b in [1, 2, 3]:
        for i in range(100):
            hp_list.append(np.abs((bs[b][i][:, d] - bm) / bs0).mean())
    hp = np.array(hp_list)

    thr = hp.mean() + 3 * hp.std()
    alerts = np.where(b1_hi > thr)[0]
    if len(alerts) == 0:
        return {'idx': d, 'alert_idx': -1, 'lead_h': -1, 'mae_ho': -1, 'mae_cv': -1}
    a0 = int(alerts[0])
    cus = cusum_seq(b1_hi, hp.mean())
    X, y = cus[a0:].reshape(-1, 1), ttf[a0:]

    # hold-out
    split = int(len(X) * train_ratio)
    if split < 5 or len(X) - split < 3:
        return {'idx': d, 'alert_idx': a0, 'lead_h': float(ttf[a0]), 'mae_ho': -1, 'mae_cv': -1}
    lr = LinearRegression().fit(X[:split], y[:split])
    p = lr.predict(X[split:])
    mae_ho = mean_absolute_error(y[split:], p)

    # 5-fold TSCV
    ts = max(len(X) // 6, 5)
    mae_cv = -1
    if len(X) >= ts * 5:
        maes = []
        for tr, te in TimeSeriesSplit(n_splits=5, test_size=ts).split(X):
            m = LinearRegression().fit(X[tr], y[tr])
            maes.append(mean_absolute_error(y[te], m.predict(X[te])))
        mae_cv = float(np.mean(maes))

    return {'idx': d, 'alert_idx': a0, 'lead_h': float(ttf[a0]),
            'mae_ho': float(mae_ho), 'mae_cv': mae_cv}


def main():
    print(f'=== Sanity Check · 扫遍 120 维单独跑 ===\n')

    bs = [np.load(CACHE / f'ims_cfd_bearing{i+1}.npy') for i in range(4)]
    with open(CACHE / 'ims_time_index.pkl', 'rb') as f:
        idx = pickle.load(f)
    t, n = idx['timestamps'], idx['n_files']
    ttf = np.array([(t[-1] - t[i]).total_seconds() / 3600 for i in range(n)])

    results = []
    print(f'  跑 120 维单独 hold-out 评估...')
    for d in range(120):
        r = eval_single_dim(bs, ttf, n, d)
        results.append(r)
        if d % 20 == 0:
            print(f'    d={d}...')

    # 分成: 无报警 vs 有报警
    no_alert = [r for r in results if r['alert_idx'] == -1]
    alerted = [r for r in results if r['alert_idx'] > 0 and r['mae_ho'] > 0]

    print(f'\n120 维中:')
    print(f'  {len(no_alert)} 维单独无法触发 3σ 报警')
    print(f'  {len(alerted)} 维能触发报警且完成评估\n')

    # 按 MAE (hold-out) 排序
    alerted_sorted_ho = sorted(alerted, key=lambda r: r['mae_ho'])

    print(f'Top-15 (按 hold-out 0.7 MAE 排序):')
    print(f'  {"排名":<6}{"idx":<6}{"模块":<25}{"alert_idx":<12}{"lead_h":<10}{"MAE_ho":<12}{"MAE_cv":<10}')
    print('-' * 90)
    for i, r in enumerate(alerted_sorted_ho[:15]):
        mae_cv_s = f'{r["mae_cv"]:.2f}h' if r["mae_cv"] > 0 else 'N/A'
        print(f'  {i+1:<6}{r["idx"]:<6}{dim_to_module(r["idx"]):<25}'
              f'{r["alert_idx"]:<12}{r["lead_h"]:<10.1f}'
              f'{r["mae_ho"]:<12.2f}{mae_cv_s:<10}')

    # 顺便按 CV 排序看
    alerted_with_cv = [r for r in alerted if r['mae_cv'] > 0]
    alerted_sorted_cv = sorted(alerted_with_cv, key=lambda r: r['mae_cv'])
    print(f'\nTop-15 (按 5-fold TSCV MAE 排序):')
    print(f'  {"排名":<6}{"idx":<6}{"模块":<25}{"alert_idx":<12}{"lead_h":<10}{"MAE_cv":<12}{"MAE_ho":<10}')
    print('-' * 90)
    for i, r in enumerate(alerted_sorted_cv[:15]):
        print(f'  {i+1:<6}{r["idx"]:<6}{dim_to_module(r["idx"]):<25}'
              f'{r["alert_idx"]:<12}{r["lead_h"]:<10.1f}'
              f'{r["mae_cv"]:<12.2f}{r["mae_ho"]:<10.2f}')

    # 找 idx 83 的位置
    print(f'\nidx 83 (band[56]) 排名:')
    r83 = next(r for r in alerted if r['idx'] == 83)
    ho_rank = alerted_sorted_ho.index(r83) + 1
    if r83 in alerted_sorted_cv:
        cv_rank = alerted_sorted_cv.index(r83) + 1
        print(f'  hold-out MAE 排名: {ho_rank}/{len(alerted_sorted_ho)}')
        print(f'  5-fold TSCV MAE 排名: {cv_rank}/{len(alerted_sorted_cv)}')

    # 存 CSV
    import csv
    out_csv = ROOT / 'outputs' / 'single_dim_scan.csv'
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['idx', 'alert_idx', 'lead_h', 'mae_ho', 'mae_cv'])
        w.writeheader()
        w.writerows(results)
    print(f'\nCSV: {out_csv}')


if __name__ == '__main__':
    main()
