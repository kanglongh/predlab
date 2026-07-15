"""predlab · IMS RUL 预测 · 全寿命异常检测

CFD 120 维物理特征体系上的两朵花之二 (与 vibrolab 同源).

主要 API (明天填充):
    from predlab.anomaly import AnomalyDetector, hi_curve, persistence_alert
    from predlab.rul import RULPredictor, cusum
    from predlab.features import extract_cfd  # 复用 vibrolab 120 维 CFD

状态: 骨架搭建, 待改造 (2026-07-14 深夜).
"""
