"""
predlab v2: CFD × 基线归一化 × 学习映射 × 保序回归 → 单调退化分数 → RUL

训练: IMS B1 (前80%) | 测试: XJTU 零改动 (自基线标定)
后处理: isotonic regression (保序, 保证单调不减)
RUL: 在检查点 k, 用 t≤k 的保序曲线外推至退化分数=1.0

对照: 原版 LR-on-HI (predlab v1)
"""
import sys, numpy as np, torch, torch.nn as nn
from pathlib import Path
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

torch.manual_seed(42); np.random.seed(42)

IMS_NPY = HERE.parent / 'data' / 'ims_cache' / 'ims_cfd_bearing1.npy'
IMS = np.load(IMS_NPY).mean(axis=1).astype(np.float64)
XJTU_FILES = {
    '3_1': ('cache_xjtu15/40Hz10kN_3_1.npy', 2538),
    '3_3': ('cache_xjtu15/40Hz10kN_3_3.npy', 371),
    '3_4': ('cache_xjtu15/40Hz10kN_3_4.npy', 1515),
}

class DegNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(120,64),nn.Tanh(),nn.Linear(64,32),nn.Tanh(),nn.Linear(32,1),nn.Sigmoid())
    def forward(self,x): return self.net(x)

def train_mlp(X, y, epochs=400):
    model = DegNet(); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    mse = nn.MSELoss()
    Xt = torch.tensor(X); yt = torch.tensor(y)
    for ep in range(epochs):
        model.train(); pred = model(Xt)
        loss = mse(pred, yt)
        opt.zero_grad(); loss.backward(); opt.step()
    return model

# ── 训练 ──
print('训练 MLP: IMS B1 (基线归一化, 前80%)')
healthy_end = int(len(IMS)*0.20)
bm = IMS[:healthy_end].mean(0); bs = IMS[:healthy_end].std(0)+1e-8
n_tr = int(len(IMS)*0.8)
idx = np.arange(n_tr)
X = ((IMS[idx]-bm)/bs).astype(np.float32)
y = (idx/max(len(IMS)-1,1)).astype(np.float32).reshape(-1,1)
model = train_mlp(X, y)

def zscore_self(cfd):
    """测试轴承自基线标定"""
    h = int(len(cfd)*0.20)
    return ((cfd - cfd[:h].mean(0)) / (cfd[:h].std(0)+1e-8)).astype(np.float32)

def forward_scores(model, cfd_z):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(cfd_z)).numpy().flatten()

def isotonic_postprocess(s):
    """保序回归: 输出单调不减的退化分数"""
    from sklearn.isotonic import IsotonicRegression
    ir = IsotonicRegression(out_of_bounds='clip')
    t = np.arange(len(s))
    return ir.fit_transform(t, s)

def rul_at_checkpoint(s, k, target=1.0):
    """在检查点k: 用 t≤k 的保序退化分数, 线性外推至 target → RUL"""
    from sklearn.isotonic import IsotonicRegression
    t = np.arange(k+1)
    s_vis = s[:k+1]
    ir = IsotonicRegression(out_of_bounds='clip')
    s_mono = ir.fit_transform(t, s_vis)
    # 线性外推: 用最后一段斜率
    if k < 10: return None
    slope = (s_mono[-1] - s_mono[max(0, k-30)]) / min(30, k)
    if slope <= 1e-6: return None
    steps = (target - s_mono[-1]) / slope
    return int(steps)

# ── 评估 ──
print('\n' + '='*70)
print('predlab v2 评估 (IMS训练 → XJTU 零改动)')
print('='*70)

for bid, (path, true_life) in XJTU_FILES.items():
    cfd = np.load(path).astype(np.float64)
    s_raw = forward_scores(model, zscore_self(cfd))
    s_mono = isotonic_postprocess(s_raw)

    T = len(s_raw)
    y_true = np.arange(T)/max(T-1,1)
    rho_raw, _ = spearmanr(s_raw, y_true)
    rho_mono, _ = spearmanr(s_mono, y_true)

    # 单调性 (后处理前后)
    win = max(5, T//100)
    def mono_ratio(s):
        ss = np.convolve(s, np.ones(win)/win, mode='valid')
        d = np.diff(ss)
        # 分母是差分个数 len(d), 不是 len(ss); 阈值留 -1e-4 容差吸收浮点噪声
        return np.sum(d >= -1e-4)/len(d)
    m_raw, m_mono = mono_ratio(s_raw), mono_ratio(s_mono)

    print(f'\nXJTU {bid} (真实寿命 {true_life}min):')
    print(f'  退化分数: rho {rho_raw:.3f}→{rho_mono:.3f}, 单调性 {m_raw*100:.0f}%→{m_mono*100:.0f}%')

    # RUL: 在 40%/60%/80% 寿命处预测
    print(f'  RUL 预测 (外推至分数=1.0):')
    for frac in [0.4, 0.6, 0.8]:
        k = int(T*frac)
        rul_pred = rul_at_checkpoint(s_mono, k)
        rul_true = T - k
        if rul_pred:
            err = rul_pred - rul_true
            print(f'    t={k:5d} ({frac:.0%}寿命): 预测RUL={rul_pred:5d}min, 真实={rul_true:5d}min, 误差={err:+6d}min')
        else:
            print(f'    t={k:5d} ({frac:.0%}寿命): 无法外推 (斜率≈0)')

print('\n对照: predlab v1 (LR on HI) XJTU 3_1: RUL MAE ~1118min, 且不收敛')
