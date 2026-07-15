"""
CFD 120 维特征选维器 (predlab)
================================

4 种选维策略, 都从 **IMS 数据自身** 推出, 不依赖任何外部资源:

A.1 · time_drift        - 时间漂移量: |μ_late - μ_early| / std_healthy
A.2 · trend             - Pearson 相关: |corr(X_d, t)|
A.3 · late_vs_early     - 后期 vs 早期分离度: t 统计量绝对值
C   · physics           - 物理直觉: 时域 11 (去 Mean) + 频域 4 (centroid/spectral RMS/2 主峰)

每种策略输出一个排序: bearing1 上"最能反映故障演化"的维度 top-k.

设计原则:
- 只用 B1 (故障 bearing) 的时间演化推特征重要性
- **B2/3/4 只用于健康基线, 不参与选维** —— 避免"看着答案抄"
- 选维基于时间轴, 不基于类别标签 —— 无监督
"""
from __future__ import annotations
import numpy as np


# ============================================================
# 支线 A · 算法选维 (3 种)
# ============================================================

def select_time_drift(b1_features: np.ndarray, healthy_features: np.ndarray) -> np.ndarray:
    """
    A.1 · 时间漂移量

    对每维计算 |B1末端均值 - B1初期均值| / 健康段std, 越大越"跨时间漂移显著".

    Args:
        b1_features: (n_files, n_seg, 120) B1 全生命期
        healthy_features: (n, 120) 健康段 (B2/3/4 前 100 file 展平)

    Returns:
        scores: (120,) 每维得分, 越大越重要
    """
    n_files = b1_features.shape[0]
    early = b1_features[: n_files // 10].reshape(-1, 120).mean(0)   # 前 10% 均值
    late = b1_features[-n_files // 10:].reshape(-1, 120).mean(0)    # 后 10% 均值
    healthy_std = healthy_features.std(0) + 1e-10
    return np.abs(late - early) / healthy_std


def select_trend(b1_features: np.ndarray) -> np.ndarray:
    """
    A.2 · 时间趋势相关性

    对每维计算 |Pearson(X_d(t), t)|, 越大越"随时间单调变化".

    Note: 对非单调故障不敏感 (呼应 M23 HI 单调假设失效边界).
    """
    n_files, n_seg, n_dims = b1_features.shape
    # 每 file 内 10 段取均值 → (n_files, 120)
    x_by_time = b1_features.mean(1)
    t = np.arange(n_files)
    scores = np.zeros(n_dims)
    for d in range(n_dims):
        xd = x_by_time[:, d]
        if xd.std() < 1e-10:
            scores[d] = 0
            continue
        # Pearson 相关系数
        scores[d] = np.abs(np.corrcoef(xd, t)[0, 1])
    return np.nan_to_num(scores)


def select_late_vs_early(b1_features: np.ndarray) -> np.ndarray:
    """
    A.3 · 后期 vs 早期分离度

    对每维做 Welch t 检验 (B1 前 100 file vs 后 100 file), 返回 |t 统计量|.
    越大越"故障后期与早期差异显著".

    这是最直观的物理量: "故障晚期特征 vs 早期特征哪些差异大".
    """
    early = b1_features[:100].reshape(-1, 120)     # (100 × 10, 120)
    late = b1_features[-100:].reshape(-1, 120)
    m_e, m_l = early.mean(0), late.mean(0)
    v_e, v_l = early.var(0), late.var(0)
    n_e, n_l = early.shape[0], late.shape[0]
    # Welch t 统计量
    se = np.sqrt(v_e / n_e + v_l / n_l) + 1e-10
    t_stat = (m_l - m_e) / se
    return np.abs(t_stat)


# ============================================================
# 支线 C · 物理直觉选维
# ============================================================

# 时域 12 维索引 (与 predlab.features 对齐)
TIME_IDX = {
    'Mean': 0, 'Std': 1, 'RMS': 2, 'Peak': 3, 'P2P': 4, 'MeanAbs': 5,
    'SRA': 6, 'Skew': 7, 'Kurt': 8, 'Crest': 9, 'Impulse': 10, 'Shape': 11,
}
# 频域 15 维索引 (12-26), 与 predlab.features._extract_freq 对齐
FREQ_IDX = {
    'centroid': 12,      # 谱质心 - 故障让能量向高频偏
    'bandwidth': 13,     # 谱带宽
    'rolloff85': 14,     # 85% 能量截止频率
    'spec_slope': 16,    # 谱斜率 - 反映高频衰减
    'flatness': 17,      # 谱平坦度
    'entropy': 18,       # 谱熵
    'mag_mean': 19,      # 幅值均值 (总能量)
    'mag_max': 21,       # 幅值峰值
}


def select_physics(top_time: int = 11, top_freq: int = 4) -> np.ndarray:
    """
    C · 物理直觉选维 (无参数, 直接指定)

    时域: 11 维 (去掉 Mean, 因为去均值信号的均值 ≈ 0)
    频域: 4 维 (centroid, bandwidth, spec_slope, mag_mean —— 覆盖能量分布 + 高频衰减)

    默认返回 15 维索引.

    Args:
        top_time: 时域选前几维 (默认 11, 即全部时域除 Mean)
        top_freq: 频域选前几维 (默认 4)
    """
    time_dims = [i for i in range(12) if i != TIME_IDX['Mean']][:top_time]
    freq_names = ['centroid', 'bandwidth', 'spec_slope', 'mag_mean',
                  'rolloff85', 'flatness', 'entropy', 'mag_max']
    freq_dims = [FREQ_IDX[n] for n in freq_names[:top_freq]]
    return np.array(time_dims + freq_dims)


# ============================================================
# 统一接口: 给算法选维一个 top-k 提取器
# ============================================================

def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """按 scores 降序取 top-k 索引."""
    return np.argsort(scores)[::-1][:k]


def apply_strategy(
    strategy: str,
    b1_features: np.ndarray,
    healthy_features: np.ndarray,
    k: int = 15,
) -> np.ndarray:
    """
    统一入口, 按策略名返回 top-k 索引.

    Args:
        strategy: 'time_drift' | 'trend' | 'late_vs_early' | 'physics'
        b1_features: (n_files, n_seg, 120)
        healthy_features: (n, 120)  健康段展平
        k: 选出多少维 (physics 策略下 k 由函数内部决定, 传入的 k 被忽略)

    Returns:
        (k,) 维度索引数组
    """
    if strategy == 'time_drift':
        s = select_time_drift(b1_features, healthy_features)
        return top_k_indices(s, k)
    if strategy == 'trend':
        s = select_trend(b1_features)
        return top_k_indices(s, k)
    if strategy == 'late_vs_early':
        s = select_late_vs_early(b1_features)
        return top_k_indices(s, k)
    if strategy == 'physics':
        return select_physics()  # 15 维固定
    raise ValueError(f'未知策略: {strategy}')
