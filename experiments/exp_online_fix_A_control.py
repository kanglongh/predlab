"""
方向 A 对照实验 · 洁净 others 池 (排除失效 B1)
================================================

代码审核发现的方法学问题:
    原版 exp_online_fix_A_full.py 在评估 B2/3/4 是否误报时,
    others 池 = 剩余 3 个 bearing = 含 **B1 (已失效)**.
    B1 在 t≥500 后剧烈漂移, 拉大了 others_baseline_std,
    系统性抑制了 B2/3/4 的 HI 与 3σ 判决门槛.
    "0% 误报"部分归因于 B1 污染, 不完全是方法本身鲁棒.

本对照实验:
    在评估 B{2,3,4} 是否误报时, others 池 **只用另外 2 个健康 bearing**:
        - target=B2 → others = [B3, B4]
        - target=B3 → others = [B2, B4]
        - target=B4 → others = [B2, B3]

    这是"洁净参照"场景, 反映方向 A 在无失效 bearing 污染时的真实表现.

    B1 的评估不动 (B1 的 others = [B2, B3, B4] 本来就全健康, 无污染问题).

输出:
    - B2/3/4 在洁净 others 池下的误报数与误报率
    - 与原版 (含 B1 污染) 的对比
    - JSON 存 outputs/exp_online_fix_A_control.json
"""
from __future__ import annotations
import pickle, json
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / 'data' / 'ims_cache'
OUT = ROOT / 'outputs'


def cross_bearing_alert_check(bearings, target_idx, others_indices, k,
                              baseline_size=100, window=100,
                              top_k_dims=5,
                              sigma_thr=3.0, persist_k=5):
    """
    跨 bearing 报警检查 · 允许指定 others 池.

    与 exp_online_fix_A_full.cross_bearing_online_predict 的 Step 1-4 一致,
    但 others_indices 由调用者指定 (不再默认 = 除 target 外的全部).

    只返回是否报警 (True/False), 不做 RUL 预测 (对照实验只关心误报).
    """
    target = bearings[target_idx]

    recent_start = max(baseline_size, k - window)
    if k <= recent_start + 10:
        return False  # insufficient_data 视为不报警

    target_recent = target[recent_start:k].reshape(-1, 120)
    others_recent = np.vstack(
        [bearings[o][recent_start:k].reshape(-1, 120) for o in others_indices]
    )

    # 跨 bearing 选维
    m_t, m_o = target_recent.mean(0), others_recent.mean(0)
    v_t, v_o = target_recent.var(0), others_recent.var(0)
    n_t, n_o = target_recent.shape[0], others_recent.shape[0]
    se = np.sqrt(v_t / n_t + v_o / n_o) + 1e-10
    scores = np.abs((m_t - m_o) / se)
    phi = np.argsort(scores)[::-1][:top_k_dims]

    # HI 用洁净 others baseline
    others_baseline_mean = others_recent.mean(0)[phi]
    others_baseline_std = others_recent.std(0)[phi] + 1e-10

    hi = np.array([
        np.linalg.norm((target[i][:, phi] - others_baseline_mean) / others_baseline_std, axis=1).mean()
        for i in range(k)
    ])

    hi_baseline = hi[:baseline_size]
    thr = hi_baseline.mean() + sigma_thr * hi_baseline.std()

    # 报警检查: 连续 persist_k 个 file HI > thr
    above = hi > thr
    for i in range(baseline_size, k - persist_k + 1):
        if above[i:i+persist_k].all():
            return True
    return False


def main():
    print('=== 方向 A 对照实验 · others 池排除失效 B1 ===\n')

    bearings = [np.load(CACHE / f'ims_cfd_bearing{i+1}.npy') for i in range(4)]
    k_values = [200, 300, 400, 500, 600, 700, 750, 800, 850, 900, 950]

    # 定义"洁净 others 池": 排除 target 和 B1 (idx 0)
    # target=B2 (idx 1) → others = [2, 3] = [B3, B4]
    # target=B3 (idx 2) → others = [1, 3] = [B2, B4]
    # target=B4 (idx 3) → others = [1, 2] = [B2, B3]
    clean_pool = {
        1: [2, 3],  # B2 → [B3, B4]
        2: [1, 3],  # B3 → [B2, B4]
        3: [1, 2],  # B4 → [B2, B3]
    }

    print('对照场景: 评估 B{2,3,4} 时 others 池只用另外 2 个健康 bearing (排除 B1)\n')
    print(f'{"target":<8}{"others 池":<20}{"报警数":<10}{"误报率":<12}{"每次报警的 k"}')
    print('-' * 90)

    results = {}
    total_alerts = 0
    for target_idx, others in clean_pool.items():
        bn = f'B{target_idx + 1}'
        others_names = [f'B{i+1}' for i in others]

        alerts_at_k = []
        for k in k_values:
            if cross_bearing_alert_check(bearings, target_idx, others, k):
                alerts_at_k.append(k)

        n_alerts = len(alerts_at_k)
        total_alerts += n_alerts
        results[bn] = {
            'others_pool': others_names,
            'alerts': n_alerts,
            'total': len(k_values),
            'false_alarm_rate': n_alerts / len(k_values),
            'alerts_at_k': alerts_at_k,
        }
        print(f'{bn:<8}{str(others_names):<20}{n_alerts}/{len(k_values):<7}'
              f'{n_alerts/len(k_values)*100:<11.1f}%{alerts_at_k}')

    overall_rate = total_alerts / (3 * len(k_values))
    print(f'\n合计: {total_alerts}/33 = {overall_rate*100:.1f}%')

    print('\n=== 对比 · 原版方向 A (others 池含 B1) vs 对照 (排除 B1) ===')
    print(f'{"bearing":<10}{"含 B1 (原版)":<15}{"排除 B1 (对照)":<18}{"差异"}')
    print('-' * 60)
    # 原版数字来自 exp_online_fix_A_full.json 已知结果
    orig = {'B2': 0, 'B3': 0, 'B4': 0}
    for bn in ['B2', 'B3', 'B4']:
        orig_n = orig[bn]
        clean_n = results[bn]['alerts']
        diff = clean_n - orig_n
        print(f'{bn:<10}{orig_n}/11{"":<10}{clean_n}/11{"":<13}{"+" if diff > 0 else ""}{diff}')

    print(f'\n合计 · 原版: 0/33 = 0.0%')
    print(f'合计 · 对照 (洁净): {total_alerts}/33 = {overall_rate*100:.1f}%')

    if overall_rate == 0:
        verdict = '方向 A 在洁净 others 池下依然 0% 误报 · 方法本身鲁棒'
    elif overall_rate < 0.15:
        verdict = f'方向 A 在洁净 others 池下误报率 {overall_rate*100:.1f}% · 略高于原版, 但仍显著优于自 baseline (66.7%)'
    else:
        verdict = f'方向 A 在洁净 others 池下误报率 {overall_rate*100:.1f}% · 说明原版 0% 严重依赖 B1 污染, 方向 A 的实际强度需要重新评估'
    print(f'\n判决: {verdict}')

    # 存 JSON
    out_json = {
        'method': 'cross_bearing_baseline_control_no_B1',
        'description': '评估 B2/3/4 时, others 池排除 B1 (失效 bearing), 只用另外 2 个健康 bearing',
        'per_bearing': results,
        'summary': {
            'total_alerts': total_alerts,
            'total_tests': 3 * len(k_values),
            'false_alarm_rate': overall_rate,
        },
        'comparison_to_original': {
            'original_full_pool_rate': 0.0,
            'clean_pool_rate': overall_rate,
            'note': '原版 others 池 = [B1, B{other 2}], 含失效 B1; 对照 others 池 = [B{other 2}], 仅健康 bearing',
        },
        'verdict': verdict,
    }

    fp = OUT / 'exp_online_fix_A_control.json'
    with open(fp, 'w', encoding='utf-8') as f:
        json.dump(out_json, f, indent=2, ensure_ascii=False)
    print(f'\nJSON → {fp}')


if __name__ == '__main__':
    main()
