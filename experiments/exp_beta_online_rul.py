"""
真正 Online RUL 预测 · Sliding Window 协议 (nowcast + forecast 双口径)
=====================================================================

协议设计 (严格避免"事后作弊"):
    对每个 t=k ∈ {200, 300, 400, 500, 600, 700, 800, 900}, 独立做:
        1. Online baseline: 用 t=0 到 t=100 的 B1 数据算每维 (μ, σ)
                            (假设最初 100 file 是健康的, 工业常识)
        2. Online 选维: 用 t=0 到 t=k 的数据, 算 Welch t (early 100 vs recent 100),
                        取 top-5 维 -- 自适应, 不预设 band[29]
        3. HI + CUSUM: 选出的 5 维构造 HI, 累积 CUSUM
        4. 报警检查: 若 t=0 到 t=k 内 CUSUM 突破阈值 → 报警 idx
        5. RUL 预测 · 双口径:
              - nowcast: 用 [alert, k) 全部 CUSUM 拟合 LR, 预测 cus[k-1] → 与 ttf[k] 比
                        (训练点最后一个 = 评估点, 是样本内 evaluate)
              - forecast (h=10): 用 [alert, k-h) 拟合 LR, 预测 cus[k-1] → 与 ttf[k] 比
                        (训练点截掉最后 h file, 预测点在训练集外, 真正 forecast)
              - 若报警但训练集不足: 输出 "insufficient_data"

    评估: 每个 t=k 输出 (是否报警, nowcast/forecast RUL vs 真实 ttf[k])
         MAE 分别在两个口径下汇总

关键: 用 B1 自己的历史数据 (无跨 bearing) 作 baseline · 与方向 A 的对照
     方向 A 用跨 bearing baseline, 见 exp_online_fix_A_full.py
"""
from __future__ import annotations
import sys, pickle, json
import numpy as np
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / 'data' / 'ims_cache'
OUT = ROOT / 'outputs'

# forecast 步长: 10 file = 100 分钟 = 1.67 小时
FORECAST_H = 10


def hi_l2(X_sub, m, s):
    """X_sub: (n_seg, n_phi). 返回 (n_seg,) HI 值."""
    return np.linalg.norm((X_sub - m) / (s + 1e-10), axis=1)


def cusum_seq(hi, ref):
    c = np.zeros_like(hi)
    for i in range(len(hi)):
        c[i] = max(0, (c[i-1] if i > 0 else 0) + max(0, hi[i] - ref))
    return c


def welch_t_online(early_flat, recent_flat):
    """
    对每维算 Welch t 统计量 (recent vs early).
    early_flat: (n_early, 120), recent_flat: (n_recent, 120)
    """
    m_e, m_r = early_flat.mean(0), recent_flat.mean(0)
    v_e, v_r = early_flat.var(0), recent_flat.var(0)
    n_e, n_r = early_flat.shape[0], recent_flat.shape[0]
    se = np.sqrt(v_e / n_e + v_r / n_r) + 1e-10
    return np.abs((m_r - m_e) / se)


def online_rul_at_k(b1, ttf, k, baseline_size=100, top_k_dims=5,
                    sigma_thr=3.0, persist_k=5, forecast_h=FORECAST_H):
    """
    在 t=k 时刻做 online RUL 预测 (双口径).

    Returns:
        dict: {
            'k': k,
            'phi_selected': [...],           # 该时刻选出的维度
            'alert_at': int or None,          # 报警 idx (若报警)
            'rul_pred_nowcast': float or None,
            'rul_pred_forecast': float or None,
            'ttf_true': float,                # 真实 ttf[k]
            'error_nowcast': float or None,
            'error_forecast': float or None,
            'status': str,                    # 'success' / 'no_alert' / ...
            'lead_h': float,
        }
    """
    # === Step 1: Online baseline (前 100 file) ===
    baseline_data = b1[:baseline_size].reshape(-1, 120)
    bm = baseline_data.mean(0)
    bs = baseline_data.std(0) + 1e-10

    # === Step 2: Online 选维 (Welch t: early 100 vs 最近 100) ===
    early = b1[:baseline_size].reshape(-1, 120)
    recent_start = max(baseline_size, k - 100)
    recent = b1[recent_start:k].reshape(-1, 120) if k > recent_start else early

    if recent.shape[0] < 50:
        recent = b1[baseline_size:k].reshape(-1, 120)

    if recent.shape[0] < 10:
        return {'k': k, 'phi_selected': None, 'alert_at': None,
                'rul_pred_nowcast': None, 'rul_pred_forecast': None,
                'ttf_true': float(ttf[k]),
                'error_nowcast': None, 'error_forecast': None,
                'status': 'insufficient_data_for_selection'}

    scores = welch_t_online(early, recent)
    phi = np.argsort(scores)[::-1][:top_k_dims]

    # === Step 3: HI + CUSUM ===
    bm_sub = bm[phi]
    bs_sub = bs[phi]

    hi = np.array([hi_l2(b1[i][:, phi], bm_sub, bs_sub).mean() for i in range(k)])

    hi_baseline = hi[:baseline_size]
    thr = hi_baseline.mean() + sigma_thr * hi_baseline.std()

    ref = hi_baseline.mean()
    cus = cusum_seq(hi, ref)

    # === Step 4: 报警检查 (persistence) ===
    above = hi > thr
    alert_at = None
    for i in range(baseline_size, k - persist_k + 1):
        if above[i:i+persist_k].all():
            alert_at = i + persist_k - 1
            break

    if alert_at is None:
        return {'k': k, 'phi_selected': phi.tolist(), 'alert_at': None,
                'rul_pred_nowcast': None, 'rul_pred_forecast': None,
                'ttf_true': float(ttf[k]),
                'error_nowcast': None, 'error_forecast': None,
                'status': 'no_alert'}

    # === Step 5: RUL 预测 · 双口径 ===

    # --- 口径 A · nowcast: 用 [alert, k) 全部拟合, 预测 cus[k-1] ---
    X_lr_now = cus[alert_at:k].reshape(-1, 1)
    y_lr_now = ttf[alert_at:k]

    if len(X_lr_now) < 20:
        return {'k': k, 'phi_selected': phi.tolist(), 'alert_at': int(alert_at),
                'rul_pred_nowcast': None, 'rul_pred_forecast': None,
                'ttf_true': float(ttf[k]),
                'error_nowcast': None, 'error_forecast': None,
                'status': 'insufficient_data_after_alert',
                'lead_h': float(ttf[alert_at])}

    lr_now = LinearRegression().fit(X_lr_now, y_lr_now)
    rul_pred_nowcast = float(lr_now.predict([[cus[k-1]]])[0])
    error_nowcast = abs(rul_pred_nowcast - float(ttf[k]))

    # --- 口径 B · forecast (h): 用 [alert, k-h) 拟合, 预测 cus[k-1] ---
    rul_pred_forecast = None
    error_forecast = None

    train_end = k - forecast_h
    if train_end - alert_at >= 20:
        X_lr_fc = cus[alert_at:train_end].reshape(-1, 1)
        y_lr_fc = ttf[alert_at:train_end]
        lr_fc = LinearRegression().fit(X_lr_fc, y_lr_fc)
        rul_pred_forecast = float(lr_fc.predict([[cus[k-1]]])[0])
        error_forecast = abs(rul_pred_forecast - float(ttf[k]))

    return {'k': k, 'phi_selected': phi.tolist(), 'alert_at': int(alert_at),
            'rul_pred_nowcast': rul_pred_nowcast,
            'rul_pred_forecast': rul_pred_forecast,
            'ttf_true': float(ttf[k]),
            'error_nowcast': error_nowcast,
            'error_forecast': error_forecast,
            'status': 'success',
            'lead_h': float(ttf[alert_at])}


def main():
    print(f'=== 真正 Online RUL 预测 · Sliding Window (nowcast + forecast) ===')
    print(f'    forecast 步长 h = {FORECAST_H} files = {FORECAST_H*10} 分钟 = {FORECAST_H*10/60:.2f}h\n')

    b1 = np.load(CACHE / 'ims_cfd_bearing1.npy')   # (984, 10, 120)
    with open(CACHE / 'ims_time_index.pkl', 'rb') as f:
        idx = pickle.load(f)
    t, n = idx['timestamps'], idx['n_files']
    ttf = np.array([(t[-1] - t[i]).total_seconds() / 3600 for i in range(n)])

    print(f'B1 全生命: {n} file × 10 seg × 120 维, ttf 0-{ttf[0]:.1f}h\n')

    k_values = [200, 300, 400, 500, 600, 700, 750, 800, 850, 900, 950]

    print(f'{"t=k":<6}{"到时h":<8}{"报警":<8}{"lead":<8}{"ttf_true":<10}'
          f'{"nowcast":<12}{"err_nc":<9}{"forecast":<12}{"err_fc":<9}status')
    print('-' * 110)

    results = []
    for k in k_values:
        r = online_rul_at_k(b1, ttf, k)
        results.append(r)

        alert_s = str(r['alert_at']) if r['alert_at'] else 'None'
        lead_s = f'{r.get("lead_h", 0):.1f}' if r.get('lead_h') else '-'
        nowcast_s = f'{r["rul_pred_nowcast"]:.2f}h' if r['rul_pred_nowcast'] is not None else '-'
        err_nc_s = f'{r["error_nowcast"]:.2f}h' if r['error_nowcast'] is not None else '-'
        forecast_s = f'{r["rul_pred_forecast"]:.2f}h' if r['rul_pred_forecast'] is not None else '-'
        err_fc_s = f'{r["error_forecast"]:.2f}h' if r['error_forecast'] is not None else '-'

        print(f'{k:<6}{ttf[0] - ttf[k]:<8.1f}{alert_s:<8}{lead_s:<8}{r["ttf_true"]:<10.2f}'
              f'{nowcast_s:<12}{err_nc_s:<9}{forecast_s:<12}{err_fc_s:<9}{r["status"]}')

    # 汇总 · 双口径
    success = [r for r in results if r['status'] == 'success']
    print(f'\n=== 汇总 ===')
    print(f'  测试点数: {len(results)}')
    print(f'  成功报警且 nowcast 可算: {len(success)}')

    nc_errors = [r['error_nowcast'] for r in success if r['error_nowcast'] is not None]
    fc_errors = [r['error_forecast'] for r in success if r['error_forecast'] is not None]

    print(f'\n  --- 口径 A · nowcast (旧口径) ---')
    if nc_errors:
        nc_mae, nc_std = np.mean(nc_errors), np.std(nc_errors)
        print(f'    N={len(nc_errors)}, MAE = {nc_mae:.2f}h ± {nc_std:.2f}h')
        print(f'    min={min(nc_errors):.2f}h, max={max(nc_errors):.2f}h')
    else:
        nc_mae, nc_std = None, None

    print(f'\n  --- 口径 B · forecast (h={FORECAST_H} files = {FORECAST_H*10/60:.2f}h) ---')
    if fc_errors:
        fc_mae, fc_std = np.mean(fc_errors), np.std(fc_errors)
        print(f'    N={len(fc_errors)}, MAE = {fc_mae:.2f}h ± {fc_std:.2f}h')
        print(f'    min={min(fc_errors):.2f}h, max={max(fc_errors):.2f}h')
    else:
        fc_mae, fc_std = None, None

    # 存 JSON
    result_json = {
        'method': 'self_baseline_online_rul_dual_metric',
        'forecast_h_files': FORECAST_H,
        'forecast_h_hours': FORECAST_H * 10 / 60,
        'B1_results': [
            {
                'k': r['k'],
                'alert_at': r['alert_at'],
                'lead_h': r.get('lead_h'),
                'ttf_true': r['ttf_true'],
                'rul_pred_nowcast': r['rul_pred_nowcast'],
                'rul_pred_forecast': r['rul_pred_forecast'],
                'error_nowcast': r['error_nowcast'],
                'error_forecast': r['error_forecast'],
                'status': r['status'],
                'phi_selected': r.get('phi_selected'),
            }
            for r in results
        ],
        'B1_summary': {
            'total_tests': len(results),
            'successful_alerts': len(success),
            'nowcast': {
                'N': len(nc_errors),
                'MAE': float(nc_mae) if nc_mae is not None else None,
                'std': float(nc_std) if nc_std is not None else None,
                'min': float(min(nc_errors)) if nc_errors else None,
                'max': float(max(nc_errors)) if nc_errors else None,
            },
            'forecast': {
                'N': len(fc_errors),
                'MAE': float(fc_mae) if fc_mae is not None else None,
                'std': float(fc_std) if fc_std is not None else None,
                'min': float(min(fc_errors)) if fc_errors else None,
                'max': float(max(fc_errors)) if fc_errors else None,
            },
        },
    }

    json_fp = OUT / 'exp_beta_online_rul.json'
    with open(json_fp, 'w', encoding='utf-8') as f:
        json.dump(result_json, f, indent=2, ensure_ascii=False)
    print(f'\nJSON → {json_fp}')


if __name__ == '__main__':
    main()
