"""
主线一 · RUL 核心

架构:
    hi_curve → cusum → LinearRegression → RUL (小时)
    评估用 TimeSeriesSplit (不能用 ShuffleSplit, 时序泄露)

实测精度 (IMS B1, 3σ 报警后建模):
    LR + TimeSeriesSplit MAE = 3.41h ± 1.64h
    3σ 报警提前量 = 56.5h

关键边界 (已确认):
    · 报警前预测精度快速下降 (需要"报警后建模")
    · Poly³ 时序分割方差爆炸, 不推荐
    · 最后 2h 雪崩不可预测
"""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures


# ============================================================
# CUSUM 单调化
# ============================================================
def cusum(hi_curve, ref=None):
    """把 HI 曲线累积化 (单调递增, 抑制波动).

    Args:
        hi_curve: (n,) HI 时序
        ref:      基准, 默认取前 max(5, n//10) 点均值

    Returns:
        (n,) 累积单调递增序列
    """
    if ref is None:
        ref = hi_curve[:max(5, len(hi_curve) // 10)].mean()
    c = np.zeros_like(hi_curve)
    for i in range(len(hi_curve)):
        delta = max(0, hi_curve[i] - ref)
        c[i] = max(0, (c[i - 1] if i > 0 else 0) + delta)
    return c


# ============================================================
# RUL 预测器
# ============================================================
class RULPredictor:
    """CUSUM → LR + TimeSeriesSplit 评估.

    Usage:
        rul = RULPredictor(degree=1)
        rul.fit(cusum_curve, rul_labels)      # rul_labels: 每点到失效的小时数
        preds = rul.predict(cusum_new)         # 输出 (n,) 预测剩余小时
        print(rul.mae)                          # 时序 CV 均值 MAE
    """
    def __init__(self, degree=1, n_splits=5):
        self.degree = degree
        self.n_splits = n_splits
        self.model = None
        self.mae = None
        self.mae_std = None

    def fit(self, cusum_curve, rul_labels):
        X = np.asarray(cusum_curve).reshape(-1, 1)
        y = np.asarray(rul_labels)
        if self.degree == 1:
            factory = lambda: LinearRegression()
        else:
            factory = lambda: make_pipeline(PolynomialFeatures(self.degree), LinearRegression())

        maes = []
        test_size = max(len(X) // 6, 5)
        for tr, te in TimeSeriesSplit(n_splits=self.n_splits, test_size=test_size).split(X):
            m = factory().fit(X[tr], y[tr])
            preds = m.predict(X[te])
            maes.append(mean_absolute_error(y[te], preds))
        self.mae = float(np.mean(maes))
        self.mae_std = float(np.std(maes))

        # 最终模型用全数据 fit
        self.model = factory().fit(X, y)
        return self

    def predict(self, cusum_new):
        X = np.asarray(cusum_new).reshape(-1, 1)
        return self.model.predict(X)
