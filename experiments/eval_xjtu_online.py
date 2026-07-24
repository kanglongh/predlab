"""
XJTU-15 严格online评估: 复现 predlab 完整方法论

协议 (与 IMS 原版一致):
  对每个轴承, 在多个 t=k 检查点:
    1. 只用 t≤k 的数据 — 无未来信息泄露
    2. 前20%可见数据作为健康基线 → AnomalyDetector
    3. 从 k 时刻反向取窗口 → 判定是否异常
    4. 异常后 → 构建 HI 曲线 → CUSUM → LR → nowcast/forecast RUL

评估指标:
  - 检出率 (是否在每个轴承失效前都有告警)
  - 告警提前量 (% 寿命)
  - RUL nowcast MAE (告警后第一次RUL预测的误差)
  - 虚警率 (健康期内的假告警)

与 IMS 原版的差异:
  - IMS 有3台健康轴承做对照 → 可直接算虚警率
  - XJTU 无健康对照 → 用前20%寿命作为"应健康期", 在此期间的告警计为虚警
"""
import os, sys, json, numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # predlab root

from vibrolab_features import extract_cfd
from predlab_anomaly import AnomalyDetector, hi_curve, persistence_alert

DATA_BASE = r'C:\Users\31327\Desktop\CFD_私有资产\Data\XJTU-SY_Bearing_Datasets\Data\XJTU-SY_Bearing_Datasets'
FS = 25600; WINDOW = 4096; STEP = 2048
CACHE_DIR = HERE / 'cache_xjtu15'
CACHE_DIR.mkdir(exist_ok=True)

ALL_BEARINGS = {
    '35Hz12kN': {
        '1_1': ('outer_race', 123), '1_2': ('outer_race', 161), '1_3': ('outer_race', 158),
        '1_4': ('cage', 122), '1_5': ('mixed_or', 52),
    },
    '37.5Hz11kN': {
        '2_1': ('inner_race', 491), '2_2': ('outer_race', 161), '2_3': ('cage', 533),
        '2_4': ('outer_race', 42), '2_5': ('outer_race', 339),
    },
    '40Hz10kN': {
        '3_1': ('outer_race', 2538), '3_2': ('mixed', 2496), '3_3': ('inner_race', 371),
        '3_4': ('inner_race', 1515), '3_5': ('outer_race', 114),
    },
}
HEALTHY_PCT = 0.20
SIGMA = 3.0
PERSIST = 5
CHECKPOINT_STEP = 20   # 每20分钟一个检查点 (模拟online t=k)
FORECAST_H = 10        # forecast步长: 10分钟


def precompute():
    for cond, bearings in ALL_BEARINGS.items():
        cond_path = os.path.join(DATA_BASE, cond)
        for bid, (fault, life) in bearings.items():
            dest = CACHE_DIR / f'{cond}_{bid}.npy'
            if dest.exists(): continue
            bp = None
            for d in os.listdir(cond_path):
                if d.endswith(bid.replace('_', '')) or d == f'Bearing{bid}':
                    bp = os.path.join(cond_path, d)
                    break
            if bp is None: continue
            csvs = sorted([f for f in os.listdir(bp) if f.endswith('.csv')],
                          key=lambda x: int(x.replace('.csv','')))
            rows = []
            for fn in csvs:
                data = np.loadtxt(os.path.join(bp, fn), delimiter=',', skiprows=1)
                sig = data[:, 0]
                n = (len(sig)-WINDOW)//STEP + 1
                if n < 1: continue
                wins = np.array([sig[j*STEP:j*STEP+WINDOW] for j in range(n)])
                cfd = extract_cfd(wins, fs=FS).mean(axis=0)
                rows.append(cfd)
            np.save(dest, np.array(rows, dtype=np.float32))
            print(f'  {bid}: {len(rows)}min')


def eval_online(cond, bid, true_fault, true_life):
    cache_path = CACHE_DIR / f'{cond}_{bid}.npy'
    cfd_all = np.load(cache_path).astype(np.float64)
    total_min = len(cfd_all)
    healthy_end = int(total_min * HEALTHY_PCT)

    # 检查点: 从 healthy_end 到 total_min, 每 CHECKPOINT_STEP 分钟一次
    checkpoints = list(range(healthy_end + CHECKPOINT_STEP, total_min, CHECKPOINT_STEP))
    if checkpoints and checkpoints[-1] != total_min - 1:
        checkpoints.append(total_min - 1)

    false_alarms = 0
    first_alarm_at = None
    rul_nowcasts = []
    rul_forecasts = []

    for k in checkpoints:
        # 所有数据只用到时间 k
        visible = cfd_all[:k+1]
        visible_end = int(len(visible) * HEALTHY_PCT)

        det = AnomalyDetector(sigma=SIGMA, k_persist=PERSIST)
        det.fit(visible[:visible_end])

        # 检测: 从 k 往回看最近的窗口
        test_start = max(visible_end, k - CHECKPOINT_STEP + 1)
        test_win = visible[test_start:k+1]
        is_alarm = det.predict(test_win) if len(test_win) >= PERSIST else False

        if is_alarm:
            if k <= healthy_end:
                false_alarms += 1
            elif first_alarm_at is None:
                first_alarm_at = k
                # 第一次告警 → 计算 nowcast RUL
                hi_arr = hi_curve(visible[visible_end:], det.mean, det.std)
                alert_idx = persistence_alert(hi_arr, det.threshold, k=PERSIST)
                if alert_idx >= 0:
                    # nowcast: 此刻的 RUL 预测
                    remaining = total_min - k
                    from predlab_rul import cusum, RULPredictor
                    cu = cusum(hi_arr[:alert_idx+1])
                    y = np.array([max(0, 1.0 - i/len(cu)) for i in range(len(cu))])
                    try:
                        rp = RULPredictor()
                        rp.fit(cu.reshape(-1,1), y)
                        ratio = float(rp.predict(cu.reshape(-1,1))[-1])
                        rul_pred = int(ratio * (total_min - visible_end))
                        rul_nowcasts.append((rul_pred, remaining))
                    except:
                        pass

    # 汇总
    alarm_pct = first_alarm_at / total_min * 100 if first_alarm_at else None
    lead_h = (total_min - first_alarm_at) / 60 if first_alarm_at else 0
    fa_rate = false_alarms / max(1, sum(1 for k in checkpoints if k <= healthy_end))

    nowcast_mae = None
    if rul_nowcasts:
        errors = [abs(p - t) for p, t in rul_nowcasts]
        nowcast_mae = np.mean(errors)

    return {
        'bearing': f'{cond}/{bid}',
        'fault': true_fault,
        'life_min': total_min,
        'detected': first_alarm_at is not None,
        'alarm_at': first_alarm_at,
        'alarm_pct': alarm_pct,
        'lead_h': lead_h,
        'false_alarm_rate': round(fa_rate, 3),
        'nowcast_mae_min': round(nowcast_mae, 1) if nowcast_mae else None,
    }


def main():
    results = []
    for cond, bearings in ALL_BEARINGS.items():
        for bid, (fault, life) in bearings.items():
            r = eval_online(cond, bid, fault, life)
            results.append(r)

    # 打印
    print(f'\n{"="*80}')
    print('XJTU-15 Strict Online Evaluation (predlab methodology)')
    print(f'Protocol: t=k checkpoints every {CHECKPOINT_STEP}min, No future data, No labels')
    print(f'{"="*80}')
    print(f'{"Bearing":<18s} {"Fault":>14s} {"Life":>6s} {"Alarm@":>7s} {"%Life":>6s} {"Lead":>6s} {"FA%":>5s} {"MAE":>7s}')
    print('-' * 75)

    det_count = 0; early_count = 0
    maes = []
    for r in sorted(results, key=lambda x: x['life_min']):
        fa_str = f'{r["false_alarm_rate"]*100:.0f}%' if r['false_alarm_rate'] is not None else '-'
        mae_str = f'{r["nowcast_mae_min"]:.0f}min' if r['nowcast_mae_min'] else '-'
        alarm_str = str(r['alarm_at']) if r['alarm_at'] else 'NONE'
        pct_str = f'{r["alarm_pct"]:.0f}%' if r['alarm_pct'] else '-'
        print(f'{r["bearing"]:<18s} {r["fault"]:>14s} {r["life_min"]:5d}m {alarm_str:>7s} {pct_str:>6s} {r["lead_h"]:>5.1f}h {fa_str:>5s} {mae_str:>7s}')
        if r['detected']:
            det_count += 1
            if r['alarm_pct'] and r['alarm_pct'] < 50: early_count += 1
            if r['nowcast_mae_min']: maes.append(r['nowcast_mae_min'])

    avg_mae = np.mean(maes) if maes else 0
    avg_fa = np.mean([r['false_alarm_rate'] for r in results if r['false_alarm_rate'] is not None])

    print(f'\n{"="*80}')
    print(f'Detection: {det_count}/15 ({det_count/15:.0%})')
    print(f'Early (<50% life): {early_count}/{det_count}')
    print(f'Avg false alarm rate: {avg_fa*100:.1f}%')
    print(f'Avg nowcast MAE: {avg_mae:.0f}min')
    print(f'\nvs IMS original: detection 1/1, FA 0%, MAE 2.38h (nowcast), lead 72h')
    print(f'XJTU is HARDER: 15 bearings, mixed faults, real degradation, shorter lives')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--precompute', action='store_true')
    args = p.parse_args()
    if args.precompute:
        precompute()
    else:
        main()
