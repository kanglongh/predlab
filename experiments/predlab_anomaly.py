"""
主线一 · 异常检测核心

架构:
    fit(X_healthy_20window)  ← 用一段健康数据算 (μ, σ) 基准
    predict(X_new)            ← 判断新窗是否异常 (bool)
    predict_detail(X_new)     ← 返回 HI 值 + 是否报警 + 首次报警索引

关键参数:
    phi        : 特征子集索引 (可选; 默认全维)
    sigma      : 阈值倍数 (默认 3, 即 HI_train.mean + 3·std)
    k_persist  : 连续多少窗超阈才判报警 (默认 5, 抑制单窗噪声)

无 y_tgt, 无目标域故障数据. 只需该数据集自己的健康段 (~20 窗).
"""
import numpy as np


class AnomalyDetector:
    """HI L2 + persistence_k5 异常检测.

    Usage:
        det = AnomalyDetector(phi=[42,38,55,...], sigma=3, k_persist=5)
        det.fit(X_healthy_206dim)      # 一段健康数据 (推荐 >= 20 窗)
        is_anomaly = det.predict(X_new)  # True/False
    """
    def __init__(self, phi=None, sigma=3, k_persist=5):
        self.phi = phi
        self.sigma = sigma
        self.k_persist = k_persist
        self.mean = None
        self.std = None
        self.threshold = None

    def _sub(self, X):
        return X[:, self.phi] if self.phi is not None else X

    def fit(self, X_healthy):
        X = self._sub(X_healthy)
        self.mean = X.mean(0)
        self.std = X.std(0) + 1e-10
        hi = np.linalg.norm((X - self.mean) / self.std, axis=1)
        self.threshold = float(hi.mean() + self.sigma * hi.std())
        return self

    def _hi(self, X_raw):
        X = self._sub(X_raw)
        return np.linalg.norm((X - self.mean) / self.std, axis=1)

    def predict(self, X_new):
        """是否异常 (bool). 需要连续 k_persist 窗超阈值."""
        hi = self._hi(X_new)
        above = hi > self.threshold
        if len(above) >= self.k_persist:
            conv = np.convolve(above.astype(int), np.ones(self.k_persist, int), 'valid')
            return bool(np.any(conv >= self.k_persist))
        return bool(np.any(above))

    def predict_detail(self, X_new):
        """详细报告: HI 值 + 报警状态 + 首次报警窗号."""
        hi = self._hi(X_new)
        above = hi > self.threshold
        n_above = int(above.sum())
        ratio = float(above.mean())
        if len(above) >= self.k_persist:
            conv = np.convolve(above.astype(int), np.ones(self.k_persist, int), 'valid')
            alerts = np.where(conv >= self.k_persist)[0]
            first_alert = int(alerts[0] + self.k_persist - 1) if len(alerts) > 0 else -1
        else:
            first_alert = -1
        return {
            'hi_mean': float(hi.mean()),
            'hi_std': float(hi.std()),
            'above_ratio': ratio,
            'n_above': n_above,
            'is_anomaly': first_alert >= 0,
            'first_alert_idx': first_alert,
            'threshold': self.threshold,
        }


# ============================================================
# 便捷函数: 直接算 HI 曲线 (给 RUL 用)
# ============================================================
def hi_curve(X, mean, std):
    """HI = ||(X - mean)/std||_2, 每窗一个 HI 值."""
    return np.linalg.norm((X - mean) / (std + 1e-10), axis=1)


def persistence_alert(hi_curve, threshold, k=5):
    """从 HI 曲线找首次连续 k 窗超阈值的位置; -1 = 无报警."""
    above = hi_curve > threshold
    if len(above) < k:
        return -1
    conv = np.convolve(above.astype(int), np.ones(k, dtype=int), 'valid')
    a = np.where(conv >= k)[0]
    return int(a[0] + k - 1) if len(a) > 0 else -1
