"""
选维策略对比 · 4 种策略 × k 扫描
====================================

对比 4 种从 IMS 数据自身推出的选维策略, 在同一 IMS RUL 流水线上评估精度:

    支线 A · 算法:
      A.1 time_drift      时间漂移量  |μ_late - μ_early| / std_healthy
      A.2 trend           时间趋势    |Pearson(X, t)|
      A.3 late_vs_early   分离度      |Welch t 统计量|

    支线 C · 物理直觉:
      C   physics         固定 15 维 (时域 11 + 频域 4)

评估指标 (在 3σ 报警后的时序 CV):
    · LR MAE  (小时)
    · 3σ 首次报警距失效 (小时)

k 扫描: 5, 10, 15, ..., 120 (步长 5, 共 24 个值; physics 固定 15 维)

输出:
    outputs/dim_comparison.csv   完整结果表
    outputs/dim_comparison_summary.txt   每策略最佳 k + 精度总结
"""
from __future__ import annotations
import os, sys, pickle, csv
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from predlab.dim_selector import apply_strategy, select_time_drift, select_trend, select_late_vs_early, select_physics
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

# ---- 配置 ----
CACHE = ROOT / 'data' / 'ims_cache'
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

K_LIST = list(range(5, 125, 5))     # 5, 10, ..., 120 (24 个 k)
STRATEGIES_ALGO = ['time_drift', 'trend', 'late_vs_early']
STRATEGY_PHYSICS = 'physics'


def hi_l2(X, m, s):
    return np.linalg.norm((X - m) / (s + 1e-10), axis=1)


def cusum_seq(hi, ref):
    c = np.zeros_like(hi)
    for i in range(len(hi)):
        c[i] = max(0, (c[i - 1] if i > 0 else 0) + max(0, hi[i] - ref))
    return c


def evaluate(bs, ttf, n, phi):
    """
    给定 phi (维度索引数组), 走完整 HI + CUSUM + LR 流水线, 返回评估.

    Returns:
        dict: alert_idx, lead_time_h, mae_cv, mae_std, mae_cv_p3, mae_p3_std
              alert_idx = -1 表示无 3σ 报警
    """
    # 基线: B2/3/4 前 100 file 展平
    bx = np.vstack([bs[i][:100].reshape(-1, 120) for i in [1, 2, 3]])
    bx_sub = bx[:, phi]
    bm = bx_sub.mean(0)
    bs0 = bx_sub.std(0) + 1e-10

    # 每 file HI (10 段取平均)
    b1_hi = np.array([hi_l2(bs[0][i][:, phi], bm, bs0).mean() for i in range(n)])
    hp = np.concatenate([
        np.array([hi_l2(bs[b][i][:, phi], bm, bs0).mean() for i in range(100)])
        for b in [1, 2, 3]
    ])

    thr = hp.mean() + 3 * hp.std()
    alerts = np.where(b1_hi > thr)[0]
    if len(alerts) == 0:
        return {'alert_idx': -1, 'lead_time_h': -1,
                'mae_cv': -1, 'mae_std': -1,
                'mae_cv_p3': -1, 'mae_p3_std': -1}

    a0 = int(alerts[0])
    cus = cusum_seq(b1_hi, hp.mean())
    X = cus[a0:].reshape(-1, 1)
    y = ttf[a0:]

    # TimeSeriesSplit 5-fold LR
    test_size = max(len(X) // 6, 5)
    if len(X) < test_size * 5:  # 数据太少
        return {'alert_idx': a0, 'lead_time_h': float(ttf[a0]),
                'mae_cv': -1, 'mae_std': -1,
                'mae_cv_p3': -1, 'mae_p3_std': -1}

    tss = TimeSeriesSplit(n_splits=5, test_size=test_size)
    maes_lr, maes_p3 = [], []
    for tr, te in tss.split(X):
        lr = LinearRegression().fit(X[tr], y[tr])
        maes_lr.append(mean_absolute_error(y[te], lr.predict(X[te])))

    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.pipeline import make_pipeline
    for tr, te in TimeSeriesSplit(n_splits=5, test_size=test_size).split(X):
        m = make_pipeline(PolynomialFeatures(3), LinearRegression()).fit(X[tr], y[tr])
        maes_p3.append(mean_absolute_error(y[te], m.predict(X[te])))

    return {
        'alert_idx': a0, 'lead_time_h': float(ttf[a0]),
        'mae_cv': float(np.mean(maes_lr)), 'mae_std': float(np.std(maes_lr)),
        'mae_cv_p3': float(np.mean(maes_p3)), 'mae_p3_std': float(np.std(maes_p3)),
    }


def main():
    print(f'=== 选维策略对比 · 4 策略 × k∈{K_LIST[0]}..{K_LIST[-1]} 步长 5 ===\n')

    # 加载数据
    bs = [np.load(CACHE / f'ims_cfd_bearing{i+1}.npy') for i in range(4)]
    with open(CACHE / 'ims_time_index.pkl', 'rb') as f:
        idx = pickle.load(f)
    t, n = idx['timestamps'], idx['n_files']
    ttf = np.array([(t[-1] - t[i]).total_seconds() / 3600 for i in range(n)])
    print(f'n_files: {n}, 总时长: {ttf[0]:.1f}h\n')

    # 预算选维得分 (每种算法策略算一次得分, 后续 k 值就复用)
    b1 = bs[0]
    healthy = np.vstack([bs[i][:100].reshape(-1, 120) for i in [1, 2, 3]])

    print('[1/2] 预计算 4 种策略的选维得分...')
    scores = {
        'time_drift': select_time_drift(b1, healthy),
        'trend': select_trend(b1),
        'late_vs_early': select_late_vs_early(b1),
    }
    physics_phi = select_physics()
    print(f'  physics 固定选出 {len(physics_phi)} 维: {physics_phi.tolist()}')
    print(f'  time_drift/trend/late_vs_early 得分向量长度: 120\n')

    # 主循环: 策略 × k
    print('[2/2] 跑 3 种算法策略 × 24 个 k + physics (固定 15 维)...')
    rows = []
    for strategy in STRATEGIES_ALGO:
        s = scores[strategy]
        print(f'\n[{strategy}]')
        print(f'  {"k":<5}{"alert_idx":<12}{"lead_time_h":<14}{"MAE(LR)":<20}{"MAE(Poly3)":<20}')
        for k in K_LIST:
            phi = np.argsort(s)[::-1][:k]
            r = evaluate(bs, ttf, n, phi)
            print(f'  {k:<5}{r["alert_idx"]:<12}{r["lead_time_h"]:<14.1f}'
                  f'{r["mae_cv"]:>6.2f} ± {r["mae_std"]:<8.2f}   '
                  f'{r["mae_cv_p3"]:>6.2f} ± {r["mae_p3_std"]:<8.2f}')
            rows.append({'strategy': strategy, 'k': k, **r})

    # Physics 单独跑
    print(f'\n[{STRATEGY_PHYSICS} · 固定 15 维]')
    r = evaluate(bs, ttf, n, physics_phi)
    k_phys = len(physics_phi)
    print(f'  {"k":<5}{"alert_idx":<12}{"lead_time_h":<14}{"MAE(LR)":<20}{"MAE(Poly3)":<20}')
    print(f'  {k_phys:<5}{r["alert_idx"]:<12}{r["lead_time_h"]:<14.1f}'
          f'{r["mae_cv"]:>6.2f} ± {r["mae_std"]:<8.2f}   '
          f'{r["mae_cv_p3"]:>6.2f} ± {r["mae_p3_std"]:<8.2f}')
    rows.append({'strategy': STRATEGY_PHYSICS, 'k': k_phys, **r})

    # 落盘 CSV
    csv_fp = OUT / 'dim_comparison.csv'
    with open(csv_fp, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['strategy', 'k',
                                          'alert_idx', 'lead_time_h',
                                          'mae_cv', 'mae_std',
                                          'mae_cv_p3', 'mae_p3_std'])
        w.writeheader()
        w.writerows(rows)
    print(f'\nCSV → {csv_fp}')

    # 每策略最优 k 总结
    print(f'\n=== 每策略最优 k 总结 ===')
    print(f'{"strategy":<18}{"best_k":<8}{"alert_h":<10}{"MAE(LR)":<20}')
    print('-' * 60)
    summary_lines = ['=== 每策略最优 k 总结 ===\n']
    for strat in STRATEGIES_ALGO + [STRATEGY_PHYSICS]:
        rows_s = [r for r in rows if r['strategy'] == strat and r['mae_cv'] > 0]
        if not rows_s:
            continue
        best = min(rows_s, key=lambda r: r['mae_cv'])
        line = f'{strat:<18}{best["k"]:<8}{best["lead_time_h"]:<10.1f}' \
               f'{best["mae_cv"]:>6.2f} ± {best["mae_std"]:.2f}'
        print(line)
        summary_lines.append(line + '\n')

    with open(OUT / 'dim_comparison_summary.txt', 'w', encoding='utf-8') as f:
        f.writelines(summary_lines)
    print(f'\n总结 → {OUT / "dim_comparison_summary.txt"}')


if __name__ == '__main__':
    main()
