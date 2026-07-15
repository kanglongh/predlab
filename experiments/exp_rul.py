"""
IMS RUL 鲁棒性: 阈值扫 + 早预测

CFD 特征: vibrolab 公开版 120 维 (与 predlab/features.py 一致).

方法哲学: 全 120 维中选出 15 维 HI + CUSUM + LR (trend + PHI 5 维之外的另一种
特征子选择), 不同故障阶段激活不同物理特征. 与 vibrolab 一致的"简单方法"取向.
"""
import os, sys, pickle, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, ROOT)

CACHE = os.path.join(ROOT, 'data', 'ims_cache')
OUT = os.path.join(ROOT, 'outputs')
os.makedirs(OUT, exist_ok=True)

# 特征子选: 15 维手工挑选的索引 (band + freq + cepstral 混合)
# 这些索引在 CFD 120 维模块划分下, 大部分落在 band [27:91] 内, 覆盖故障演化最强的频段
PHI = [42, 38, 55, 45, 37, 53, 19, 75, 89, 35, 36, 33, 70, 39, 103]


def hi_l2(X, m, s):
    return np.linalg.norm((X - m) / (s + 1e-10), axis=1)


def cusum_seq(hi, ref):
    c = np.zeros_like(hi)
    for i in range(len(hi)):
        c[i] = max(0, (c[i - 1] if i > 0 else 0) + max(0, hi[i] - ref))
    return c


def main():
    print(f'=== exp_rul · IMS RUL 鲁棒性 (vibrolab CFD 120 维) ===\n')
    print(f'数据路径: {CACHE}')

    bs = [np.load(os.path.join(CACHE, f'ims_cfd_bearing{i+1}.npy')) for i in range(4)]
    with open(os.path.join(CACHE, 'ims_time_index.pkl'), 'rb') as f:
        idx = pickle.load(f)
    t = idx['timestamps']
    n = idx['n_files']
    ttf = np.array([(t[-1] - t[i]).total_seconds() / 3600 for i in range(n)])
    print(f'n_files: {n}, 总时长: {ttf[0]:.1f}h\n')

    # 基线: B2/3/4 前 100 file (共 300 × 10 = 3000 段) 作为 healthy 基准 (只用 PHI 维)
    bx_full = np.vstack([bs[i][:100].reshape(-1, 120) for i in [1, 2, 3]])
    bx = bx_full[:, PHI]
    bm = bx.mean(0)
    bs0 = bx.std(0) + 1e-10

    # 每 file 一个 HI 值 (取该 file 内 10 段的平均, 只用 PHI 维)
    b1_hi = np.array([hi_l2(bs[0][i][:, PHI], bm, bs0).mean() for i in range(n)])
    hp = np.concatenate([
        np.array([hi_l2(bs[b][i][:, PHI], bm, bs0).mean() for i in range(100)])
        for b in [1, 2, 3]
    ])

    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.pipeline import make_pipeline

    results = []

    print('=== [1] 阈值扫 (2σ / 3σ / 4σ) ===')
    print(f'{"阈值":<6} {"报警 idx":<10} {"距失效":<10} {"简单留出 MAE":<12}')
    for sigma in [2, 3, 4]:
        thr = hp.mean() + sigma * hp.std()
        alerts = np.where(b1_hi > thr)[0]
        if len(alerts) == 0:
            print(f'  {sigma}σ:    无报警')
            continue
        a0 = int(alerts[0])
        cus = cusum_seq(b1_hi, hp.mean())
        X, y = cus[a0:].reshape(-1, 1), ttf[a0:]
        split = int(len(X) * 0.7)
        lr = LinearRegression().fit(X[:split], y[:split])
        pred = lr.predict(X[split:])
        mae = mean_absolute_error(y[split:], pred)
        print(f'  {sigma}σ    {a0:<10d} {ttf[a0]:.1f}h     {mae:.2f}h')
        results.append({'test': 'sigma_scan', 'sigma': sigma, 'alert_idx': a0,
                        'lead_time_h': float(ttf[a0]), 'mae': float(mae)})

    # 3σ 是主设定
    thr = hp.mean() + 3 * hp.std()
    a0 = int(np.where(b1_hi > thr)[0][0])
    cus = cusum_seq(b1_hi, hp.mean())

    print(f'\n=== [2] 报警前建模 (报警距失效 = {ttf[a0]:.1f}h) ===')
    print(f'{"起点":<20} {"MAE":<10}')
    for pre in [200, 100, 50, 0]:
        start = max(0, a0 - pre)
        X = cus[start:].reshape(-1, 1)
        y = ttf[start:]
        split = int(len(X) * 0.7)
        if split < 5:
            continue
        lr = LinearRegression().fit(X[:split], y[:split])
        p = lr.predict(X[split:])
        mae = mean_absolute_error(y[split:], p)
        label = '报警后建模' if pre == 0 else f'报警前 {pre} idx'
        print(f'  {label:<18s} {mae:.2f}h')
        results.append({'test': 'pre_alert', 'idx_before_alert': pre,
                        'mae': float(mae)})

    print(f'\n=== [3] TimeSeriesSplit 时序 CV (5 折) ===')
    X, y = cus[a0:].reshape(-1, 1), ttf[a0:]
    tss = TimeSeriesSplit(n_splits=5, test_size=max(len(X) // 6, 5))

    maes_lr = []
    for tr, te in tss.split(X):
        lr = LinearRegression().fit(X[tr], y[tr])
        maes_lr.append(mean_absolute_error(y[te], lr.predict(X[te])))
    print(f'  LR   :  MAE = {np.mean(maes_lr):.2f}h ± {np.std(maes_lr):.2f}h')

    maes_p3 = []
    for tr, te in tss.split(X):
        m = make_pipeline(PolynomialFeatures(3), LinearRegression()).fit(X[tr], y[tr])
        maes_p3.append(mean_absolute_error(y[te], m.predict(X[te])))
    print(f'  Poly3:  MAE = {np.mean(maes_p3):.2f}h ± {np.std(maes_p3):.2f}h')

    results.append({'test': 'timeseries_cv', 'model': 'LR',
                    'mae_mean': float(np.mean(maes_lr)),
                    'mae_std': float(np.std(maes_lr))})
    results.append({'test': 'timeseries_cv', 'model': 'Poly3',
                    'mae_mean': float(np.mean(maes_p3)),
                    'mae_std': float(np.std(maes_p3))})

    # 落盘
    with open(os.path.join(OUT, 'exp_rul_result.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f'\n结果 → {os.path.join(OUT, "exp_rul_result.json")}')


if __name__ == '__main__':
    main()