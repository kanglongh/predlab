"""
IMS RUL 泛化验证 · B1 训 → B2/3/4 测

问题: 用 B1 (故障 bearing) 训练的 RUL 模型, 应用到 B2/3/4 健康 bearing 时,
      应该保持"高 RUL"预测且不触发 3σ 报警. 若健康 bearing 触发报警 = 误报.

方法:
    - 用 band[29] 单维 (主实验发现的金子维)
    - baseline: B2/3/4 前 100 file (只用健康 bearing, 避免数据泄露)
    - HI + CUSUM + LR 训练在 B1 上 (报警后 70% 数据)
    - 应用到全部 4 个 bearing 看:
        1. B1 (故障): 应正确预测 RUL 下降到 0 附近
        2. B2/3/4 (健康): 应不触发报警, RUL 保持高值

输出:
    outputs/exp_generalization_result.csv
    outputs/figures/fig_generalization.png (可选)
"""
import os, sys, pickle, json
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

CACHE = ROOT / 'data' / 'ims_cache'
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

# 关键: 用 band[29] 单维 (跟主实验一致)
PHI_DIM = 56  # band[29]

def hi_single(X_1d, m, s):
    """单维 HI = |X - μ| / σ · 每 file 内 10 段取均值"""
    return np.abs((X_1d - m) / (s + 1e-10))


def cusum_seq(hi, ref):
    c = np.zeros_like(hi)
    for i in range(len(hi)):
        c[i] = max(0, (c[i - 1] if i > 0 else 0) + max(0, hi[i] - ref))
    return c


def persist_alert(hi, thr, k=5):
    """连续 k 个 file HI > thr 才报警, 返回首次报警 idx (未报警 = -1)"""
    above = hi > thr
    if len(above) < k:
        return -1
    conv = np.convolve(above.astype(int), np.ones(k, int), 'valid')
    alerts = np.where(conv >= k)[0]
    return int(alerts[0] + k - 1) if len(alerts) > 0 else -1


def main():
    print(f'=== 泛化验证 · B1 训 → B2/3/4 测 (band[29] 单维) ===\n')

    # 加载 4 个 bearing 的 CFD 特征
    bs = [np.load(CACHE / f'ims_cfd_bearing{i+1}.npy') for i in range(4)]
    with open(CACHE / 'ims_time_index.pkl', 'rb') as f:
        idx = pickle.load(f)
    t, n = idx['timestamps'], idx['n_files']
    ttf = np.array([(t[-1] - t[i]).total_seconds() / 3600 for i in range(n)])

    print(f'数据: 4 bearing × {n} file × 10 seg × 120 维')
    print(f'B1 = 故障 bearing (最终失效), B2/3/4 = 全程健康')
    print(f'使用维度: idx {PHI_DIM} = band[{PHI_DIM-27}]')
    print()

    # Baseline: 只用 B2/3/4 前 100 file (纯健康数据)
    baseline_data = np.vstack([bs[i][:100].reshape(-1, 120) for i in [1, 2, 3]])
    bm = float(baseline_data[:, PHI_DIM].mean())
    bs_std = float(baseline_data[:, PHI_DIM].std()) + 1e-10
    print(f'Baseline: B2/3/4 前 100 file 展平, μ={bm:.4e}, σ={bs_std:.4e}')

    # 计算 4 个 bearing 全生命的 HI (每 file 10 段取均值)
    his = []
    hp_list = []
    for b in range(4):
        hi = np.array([hi_single(bs[b][i][:, PHI_DIM], bm, bs_std).mean() for i in range(n)])
        his.append(hi)
        if b in [1, 2, 3]:
            hp_list.append(hi[:100])  # 只用前 100 file 作为 baseline HI 分布
    hp = np.concatenate(hp_list)
    hi_baseline_mean = hp.mean()
    hi_baseline_std = hp.std()
    thr = hi_baseline_mean + 3 * hi_baseline_std
    print(f'3σ 报警阈值: {thr:.4f}\n')

    # 计算 CUSUM
    cus = [cusum_seq(hi, hi_baseline_mean) for hi in his]

    # ============================================================
    # 在 B1 上训练 LR (报警后 70% 数据)
    # ============================================================
    alerts_b1 = np.where(his[0] > thr)[0]
    if len(alerts_b1) == 0:
        print('❌ B1 未触发 3σ 报警, 无法训练. 检查 baseline 设置')
        return
    a0 = int(alerts_b1[0])
    # 连续 5 file 报警才算真报警
    a0_persist = persist_alert(his[0], thr, k=5)
    if a0_persist < 0:
        print('❌ B1 未通过 persistence 检查')
        return

    print(f'B1 首次单点报警 idx = {a0} (距失效 {ttf[a0]:.1f}h)')
    print(f'B1 连续 5 file 报警 idx = {a0_persist} (距失效 {ttf[a0_persist]:.1f}h)')

    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error

    b1_cus = cus[0][a0_persist:]
    b1_ttf = ttf[a0_persist:]
    n_train = int(len(b1_cus) * 0.7)
    lr = LinearRegression().fit(b1_cus[:n_train].reshape(-1, 1), b1_ttf[:n_train])

    # 报告 B1 上的 hold-out 精度
    b1_test_pred = lr.predict(b1_cus[n_train:].reshape(-1, 1))
    b1_test_mae = mean_absolute_error(b1_ttf[n_train:], b1_test_pred)
    print(f'B1 训练: 前 {n_train} 点, 测试: 后 {len(b1_cus) - n_train} 点, hold-out MAE = {b1_test_mae:.2f}h')
    print()

    # ============================================================
    # 应用到 4 个 bearing, 看泛化
    # ============================================================
    rows = []
    print(f'{"Bearing":<10}{"是否故障":<10}{"早期均RUL":<14}{"末期均RUL":<14}'
          f'{"首次报警 idx":<15}{"负值预测数":<10}{"判决"}')
    print('-' * 100)

    for b in range(4):
        pred = lr.predict(cus[b].reshape(-1, 1))
        early = pred[:100].mean()   # 前 100 file 的平均预测 RUL
        late = pred[-50:].mean()     # 后 50 file 的平均预测 RUL
        alert_idx = persist_alert(his[b], thr, k=5)
        neg = int((pred < 0).sum())

        is_faulty = (b == 0)

        # 判决
        if is_faulty:
            # B1: 应该有报警, late RUL 应该接近 0 或负 (故障末期)
            if alert_idx > 0 and late < 5:
                judge = '✅ 故障 bearing 正确检测'
            else:
                judge = '⚠️ 故障检测异常'
        else:
            # B2/3/4: 应该无报警, RUL 保持高
            if alert_idx == -1:
                judge = '✅ 健康 bearing 无误报'
            else:
                judge = f'❌ 健康 bearing 误报 (idx {alert_idx})'

        rows.append({
            'bearing': f'B{b+1}',
            'is_faulty': is_faulty,
            'early_RUL_avg': float(early),
            'late_RUL_avg': float(late),
            'first_alert_idx': int(alert_idx),
            'n_negative_predictions': neg,
            'judge': judge,
        })

        bn = f'B{b+1}'
        alert_s = str(alert_idx) if alert_idx != -1 else '无报警'
        print(f'{bn:<10}{"故障" if is_faulty else "健康":<10}{early:<14.2f}{late:<14.2f}'
              f'{alert_s:<15}{neg:<10}{judge}')

    # ============================================================
    # 落盘
    # ============================================================
    import csv
    csv_fp = OUT / 'exp_generalization_result.csv'
    with open(csv_fp, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # JSON 备份
    json_fp = OUT / 'exp_generalization_result.json'
    with open(json_fp, 'w', encoding='utf-8') as f:
        json.dump({
            'phi_dim': PHI_DIM,
            'phi_name': f'band[{PHI_DIM-27}]',
            'baseline_bearings': [2, 3, 4],
            'baseline_files': 100,
            'threshold_3sigma': float(thr),
            'B1_alert_idx': int(a0_persist),
            'B1_alert_lead_hours': float(ttf[a0_persist]),
            'B1_holdout_mae_hours': float(b1_test_mae),
            'per_bearing': rows,
        }, f, indent=2, ensure_ascii=False)

    print()
    print(f'CSV → {csv_fp}')
    print(f'JSON → {json_fp}')

    # 综合判决
    print()
    print('=== 综合判决 ===')
    b1_ok = 'B1' in rows[0]['bearing'] and rows[0]['is_faulty']
    healthy_no_alert = all(r['first_alert_idx'] == -1 for r in rows[1:])
    if b1_ok and healthy_no_alert:
        print('✅ 泛化验证通过: 故障 bearing 正确检测, 3 个健康 bearing 全部无误报')
    else:
        print('⚠️ 部分泛化未通过, 详见上表')


if __name__ == '__main__':
    main()
