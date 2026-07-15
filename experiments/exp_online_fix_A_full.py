"""
方向 A 完整版 · 跨 bearing 对照 + RUL 精度评估 (nowcast + forecast 双口径)
=========================================================================

基于 exp_online_fix_A.py 的成功修复 (0% 误报), 扩展加入 RUL 精度评估.

代码审核发现: 原实现 LR 的预测点 cus[k-1] 是训练集最后一个 X, 属于
"样本内 nowcasting" (报警到 t=k 拟合, 在 t=k 点自我 evaluate). 严格意义上
不是 forecast (预测未来某时刻的 RUL).

本版本同时输出两个口径:
    - nowcast MAE (旧口径): X_lr = cus[alert:k], predict cus[k-1], compare ttf[k]
        对应"此刻剩余寿命是多少"这个任务
    - forecast MAE (新口径 h=10): X_lr = cus[alert:k-10], predict cus[k-1], compare ttf[k]
        训练时截掉最后 10 file, 用最新观测预测, 比较 t=k 的真实 RUL
        对应"给定过去数据, 预测 h 步后的 RUL"这个任务

输出:
    - B1 各 t=k 时的 nowcast RUL / forecast RUL / error 双组
    - 平均 MAE (nowcast + forecast 各一份)
    - B2/3/4 误报率验证
"""
from __future__ import annotations
import sys, pickle, json
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / 'data' / 'ims_cache'
OUT = ROOT / 'outputs'

# forecast 步长: 10 file = 100 分钟 = 1.67 小时 (IMS 每 10 min 一个 file)
FORECAST_H = 10


def cusum_seq(hi, ref):
    c = np.zeros_like(hi)
    for i in range(len(hi)):
        c[i] = max(0, (c[i-1] if i > 0 else 0) + max(0, hi[i] - ref))
    return c


def cross_bearing_online_predict(bearings, target_idx, k, ttf,
                                  baseline_size=100, window=100,
                                  top_k_dims=5,
                                  sigma_thr=3.0, persist_k=5,
                                  min_alert_data=20,
                                  forecast_h=FORECAST_H):
    """
    跨 bearing 对照 + RUL 预测 (双口径).

    Returns:
        {
            'k', 'phi_selected', 'alert_at', 'lead_h',
            'rul_pred_nowcast', 'rul_pred_forecast',
            'ttf_true',
            'error_nowcast', 'error_forecast',
            'status'
        }
    """
    n_bearings = len(bearings)
    other_indices = [i for i in range(n_bearings) if i != target_idx]

    target = bearings[target_idx]

    # 阶段 1: 跨 bearing 选维
    recent_start = max(baseline_size, k - window)
    if k <= recent_start + 10:
        return {'k': k, 'phi_selected': None, 'alert_at': None,
                'lead_h': 0,
                'rul_pred_nowcast': None, 'rul_pred_forecast': None,
                'ttf_true': float(ttf[k]),
                'error_nowcast': None, 'error_forecast': None,
                'status': 'insufficient_data'}

    target_recent = target[recent_start:k].reshape(-1, 120)
    others_recent = np.vstack([bearings[o][recent_start:k].reshape(-1, 120) for o in other_indices])

    m_t, m_o = target_recent.mean(0), others_recent.mean(0)
    v_t, v_o = target_recent.var(0), others_recent.var(0)
    n_t, n_o = target_recent.shape[0], others_recent.shape[0]
    se = np.sqrt(v_t / n_t + v_o / n_o) + 1e-10
    scores = np.abs((m_t - m_o) / se)
    phi = np.argsort(scores)[::-1][:top_k_dims]

    # 阶段 2: HI 用跨 bearing baseline
    others_baseline_mean = others_recent.mean(0)[phi]
    others_baseline_std = others_recent.std(0)[phi] + 1e-10

    hi = np.array([
        np.linalg.norm((target[i][:, phi] - others_baseline_mean) / others_baseline_std, axis=1).mean()
        for i in range(k)
    ])

    hi_baseline = hi[:baseline_size]
    thr = hi_baseline.mean() + sigma_thr * hi_baseline.std()

    # 阶段 3: 报警检查
    above = hi > thr
    alert_at = None
    for i in range(baseline_size, k - persist_k + 1):
        if above[i:i+persist_k].all():
            alert_at = i + persist_k - 1
            break

    if alert_at is None:
        return {'k': k, 'phi_selected': phi.tolist(), 'alert_at': None,
                'lead_h': 0,
                'rul_pred_nowcast': None, 'rul_pred_forecast': None,
                'ttf_true': float(ttf[k]),
                'error_nowcast': None, 'error_forecast': None,
                'status': 'no_alert'}

    lead_h = float(ttf[alert_at])

    # 阶段 4: RUL 预测 (双口径)
    cus = cusum_seq(hi, hi_baseline.mean())

    from sklearn.linear_model import LinearRegression

    # --- 口径 A · nowcast: 用 [alert, k) 全部拟合, 预测 cus[k-1] ---
    X_lr_now = cus[alert_at:k].reshape(-1, 1)
    y_lr_now = ttf[alert_at:k]

    if len(X_lr_now) < min_alert_data:
        return {'k': k, 'phi_selected': phi.tolist(), 'alert_at': int(alert_at),
                'lead_h': lead_h,
                'rul_pred_nowcast': None, 'rul_pred_forecast': None,
                'ttf_true': float(ttf[k]),
                'error_nowcast': None, 'error_forecast': None,
                'status': 'insufficient_data_after_alert'}

    lr_now = LinearRegression().fit(X_lr_now, y_lr_now)
    rul_pred_nowcast = float(lr_now.predict([[cus[k-1]]])[0])
    error_nowcast = abs(rul_pred_nowcast - float(ttf[k]))

    # --- 口径 B · forecast (h): 用 [alert, k-h) 拟合, 预测 cus[k-1], 与 ttf[k] 比 ---
    # 关键: 训练集截掉最后 h 个 file, 预测点 cus[k-1] 在训练集外
    rul_pred_forecast = None
    error_forecast = None
    forecast_status = None

    train_end = k - forecast_h  # 训练集范围: [alert_at, train_end)
    if train_end - alert_at >= min_alert_data:
        X_lr_fc = cus[alert_at:train_end].reshape(-1, 1)
        y_lr_fc = ttf[alert_at:train_end]
        lr_fc = LinearRegression().fit(X_lr_fc, y_lr_fc)
        rul_pred_forecast = float(lr_fc.predict([[cus[k-1]]])[0])
        error_forecast = abs(rul_pred_forecast - float(ttf[k]))
    else:
        forecast_status = f'insufficient_forecast_data (need {min_alert_data} training samples before k-h={train_end})'

    return {'k': k, 'phi_selected': phi.tolist(), 'alert_at': int(alert_at),
            'lead_h': lead_h,
            'rul_pred_nowcast': rul_pred_nowcast,
            'rul_pred_forecast': rul_pred_forecast,
            'ttf_true': float(ttf[k]),
            'error_nowcast': error_nowcast,
            'error_forecast': error_forecast,
            'status': 'success',
            'forecast_note': forecast_status}


def check_healthy_no_alert(bearings, target_idx, k, ttf, **kwargs):
    """简化版, 只看是否报警 (用于 B2/3/4)."""
    result = cross_bearing_online_predict(bearings, target_idx, k, ttf, **kwargs)
    return result.get('alert_at') is not None


def main():
    print(f'=== 方向 A 完整版 · 跨 bearing 对照 + RUL 精度 (nowcast + forecast) ===')
    print(f'    forecast 步长 h = {FORECAST_H} files = {FORECAST_H*10} 分钟 = {FORECAST_H*10/60:.2f}h\n')

    bearings = [np.load(CACHE / f'ims_cfd_bearing{i+1}.npy') for i in range(4)]
    with open(CACHE / 'ims_time_index.pkl', 'rb') as f:
        idx = pickle.load(f)
    t, n = idx['timestamps'], idx['n_files']
    ttf = np.array([(t[-1] - t[i]).total_seconds() / 3600 for i in range(n)])

    k_values = [200, 300, 400, 500, 600, 700, 750, 800, 850, 900, 950]

    # ============================================================
    # Part 1 · B1 (故障 bearing) 的 RUL 预测 · 双口径
    # ============================================================
    print('--- Part 1 · B1 (故障) 的 RUL 预测 · nowcast vs forecast ---\n')
    print(f'{"t=k":<6}{"报警":<8}{"lead":<8}{"ttf_true":<10}'
          f'{"nowcast":<12}{"err_nc":<9}{"forecast":<12}{"err_fc":<9}status')
    print('-' * 100)

    b1_results = []
    for k in k_values:
        r = cross_bearing_online_predict(bearings, 0, k, ttf)
        b1_results.append(r)

        alert_s = str(r['alert_at']) if r['alert_at'] else 'None'
        nowcast_s = f'{r["rul_pred_nowcast"]:.2f}h' if r['rul_pred_nowcast'] is not None else '-'
        err_nc_s = f'{r["error_nowcast"]:.2f}h' if r['error_nowcast'] is not None else '-'
        forecast_s = f'{r["rul_pred_forecast"]:.2f}h' if r['rul_pred_forecast'] is not None else '-'
        err_fc_s = f'{r["error_forecast"]:.2f}h' if r['error_forecast'] is not None else '-'

        print(f'{k:<6}{alert_s:<8}{r["lead_h"]:<8.1f}{r["ttf_true"]:<10.2f}'
              f'{nowcast_s:<12}{err_nc_s:<9}{forecast_s:<12}{err_fc_s:<9}{r["status"]}')

    # B1 汇总 · 双口径
    success = [r for r in b1_results if r['status'] == 'success']
    print(f'\nB1 汇总:')
    print(f'  总测试点: {len(b1_results)}')
    print(f'  成功报警且有 nowcast 预测: {len(success)}')

    # nowcast MAE
    nc_errors = [r['error_nowcast'] for r in success if r['error_nowcast'] is not None]
    # forecast MAE
    fc_errors = [r['error_forecast'] for r in success if r['error_forecast'] is not None]

    print(f'\n  --- 口径 A · nowcast (原版口径) ---')
    if nc_errors:
        nc_mae, nc_std = np.mean(nc_errors), np.std(nc_errors)
        print(f'    N={len(nc_errors)}, MAE = {nc_mae:.2f}h ± {nc_std:.2f}h')
        print(f'    min={min(nc_errors):.2f}h, max={max(nc_errors):.2f}h')

    print(f'\n  --- 口径 B · forecast (h={FORECAST_H} files = {FORECAST_H*10/60:.2f}h) ---')
    if fc_errors:
        fc_mae, fc_std = np.mean(fc_errors), np.std(fc_errors)
        print(f'    N={len(fc_errors)}, MAE = {fc_mae:.2f}h ± {fc_std:.2f}h')
        print(f'    min={min(fc_errors):.2f}h, max={max(fc_errors):.2f}h')
    else:
        print('    N=0 · 所有成功报警的 case 都因训练集不足 (k-alert < min_alert_data + h) 而无法算 forecast')

    # ============================================================
    # Part 2 · B2/3/4 (健康) 误报验证
    # ============================================================
    print()
    print('--- Part 2 · B2/3/4 (健康) 误报验证 ---')

    healthy_alerts = {}
    for b_idx in [1, 2, 3]:
        bn = f'B{b_idx+1}'
        alerts = 0
        for k in k_values:
            if check_healthy_no_alert(bearings, b_idx, k, ttf):
                alerts += 1
        healthy_alerts[bn] = alerts
        print(f'  {bn}: {alerts}/11 次报警')

    total_healthy_alerts = sum(healthy_alerts.values())
    print(f'\n  健康 bearing 总误报: {total_healthy_alerts}/33 = {total_healthy_alerts/33*100:.1f}%')

    # ============================================================
    # 综合评估
    # ============================================================
    print()
    print('=' * 70)
    print('=== 综合评估 · 方向 A · 双口径 ===')
    print('=' * 70)

    if nc_errors:
        print(f'  B1 RUL nowcast MAE:  {nc_mae:.2f}h ± {nc_std:.2f}h ({len(nc_errors)}/{len(b1_results)} 成功)')
    if fc_errors:
        print(f'  B1 RUL forecast MAE (h={FORECAST_H*10/60:.2f}h): {fc_mae:.2f}h ± {fc_std:.2f}h ({len(fc_errors)}/{len(b1_results)})')
    print(f'  B2/3/4 (健康) 总误报率: {total_healthy_alerts/33*100:.1f}%')
    print()

    # 存 JSON
    result_json = {
        'method': 'cross_bearing_baseline_with_RUL_dual_metric',
        'forecast_h_files': FORECAST_H,
        'forecast_h_hours': FORECAST_H * 10 / 60,
        'B1_results': [
            {
                'k': r['k'],
                'alert_at': r['alert_at'],
                'lead_h': r['lead_h'],
                'ttf_true': r['ttf_true'],
                'rul_pred_nowcast': r['rul_pred_nowcast'],
                'rul_pred_forecast': r['rul_pred_forecast'],
                'error_nowcast': r['error_nowcast'],
                'error_forecast': r['error_forecast'],
                'status': r['status'],
                'phi_selected': r.get('phi_selected'),
            }
            for r in b1_results
        ],
        'B1_summary': {
            'total_tests': len(b1_results),
            'successful_alerts': len(success),
            'nowcast': {
                'N': len(nc_errors),
                'MAE': float(np.mean(nc_errors)) if nc_errors else None,
                'std': float(np.std(nc_errors)) if nc_errors else None,
                'min': float(min(nc_errors)) if nc_errors else None,
                'max': float(max(nc_errors)) if nc_errors else None,
            },
            'forecast': {
                'N': len(fc_errors),
                'MAE': float(np.mean(fc_errors)) if fc_errors else None,
                'std': float(np.std(fc_errors)) if fc_errors else None,
                'min': float(min(fc_errors)) if fc_errors else None,
                'max': float(max(fc_errors)) if fc_errors else None,
            },
        },
        'healthy_bearings': {
            b: {'total_tests': 11, 'alerts': a, 'false_alarm_rate': a/11}
            for b, a in healthy_alerts.items()
        },
        'overall_false_alarm_rate': total_healthy_alerts / 33,
    }

    json_fp = OUT / 'exp_online_fix_A_full.json'
    with open(json_fp, 'w', encoding='utf-8') as f:
        json.dump(result_json, f, indent=2, ensure_ascii=False)
    print(f'JSON → {json_fp}')


if __name__ == '__main__':
    main()
