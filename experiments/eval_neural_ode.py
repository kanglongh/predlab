"""
predlab v3 探索: 神经 ODE 退化动力学 —— ds/dt = f(s; θ), 形状不预设

假设: 退化速率 f(s) 未知且不一定是线性的 (线性只是非线性特例).
方法: 小网络参数化 f(s), softplus 保证 f≥0 (单调性内建),
      ∂f/∂s≥0 用正则软约束 (自加速), 形状由 IMS 数据学出.
测试: XJTU 零改动, RK4 从当前 s 积分到 1.0 → RUL.

对照: 线性外推 (v1, 失败), 指数外推, 神经ODE (本实验).
"""
import sys, numpy as np, torch, torch.nn as nn
from pathlib import Path
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

torch.manual_seed(42); np.random.seed(42)
DEVICE = 'cpu'

IMS = np.load(r'C:\Users\31327\Desktop\GitHub\predlab\data\ims_cache\ims_cfd_bearing1.npy').mean(axis=1).astype(np.float64)
XJTU_FILES = {
    '3_1': ('cache_xjtu15/40Hz10kN_3_1.npy', 2538),
    '3_3': ('cache_xjtu15/40Hz10kN_3_3.npy', 371),
    '3_4': ('cache_xjtu15/40Hz10kN_3_4.npy', 1515),
}

# ── v2 分数网络 (复用, 训练 IMS) ──
class DegNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(120,64),nn.Tanh(),nn.Linear(64,32),nn.Tanh(),nn.Linear(32,1),nn.Sigmoid())
    def forward(self,x): return self.net(x)

def train_score_net(X, y, epochs=400):
    model = DegNet(); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    mse = nn.MSELoss()
    Xt = torch.tensor(X); yt = torch.tensor(y)
    for _ in range(epochs):
        model.train(); loss = mse(model(Xt), yt)
        opt.zero_grad(); loss.backward(); opt.step()
    return model

print('Step 1: 训练退化分数网络 (IMS)')
h_end = int(len(IMS)*0.20)
bm = IMS[:h_end].mean(0); bs = IMS[:h_end].std(0)+1e-8
n_tr = int(len(IMS)*0.8)
idx = np.arange(n_tr)
score_net = train_score_net(
    ((IMS[idx]-bm)/bs).astype(np.float32),
    (idx/max(len(IMS)-1,1)).astype(np.float32).reshape(-1,1))

def zscore_self(cfd):
    h = int(len(cfd)*0.20)
    return ((cfd - cfd[:h].mean(0)) / (cfd[:h].std(0)+1e-8)).astype(np.float32)

def get_scores(cfd):
    """MLP 原始分数 (无保序, 供速率学习)"""
    score_net.eval()
    with torch.no_grad():
        return score_net(torch.tensor(zscore_self(cfd))).numpy().flatten()

# ── Step 2: 速率网络 f(s) ──
# 观测速率: IMS 分数平滑差分
s_ims = get_scores(IMS)
s_smooth = savgol_filter(s_ims, window_length=min(51, len(s_ims)//2*2+1), polyorder=2)
ds_dt = np.diff(s_smooth)  # 每文件一步

# 训练 f: s→速率
class RateNet(nn.Module):
    """f(s) ≥ 0 内建 (softplus), 形状自由"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,1))
    def forward(self, s):
        return torch.nn.functional.softplus(self.net(s), beta=5.0)  # f≥0

print('\nStep 2: 训练退化速率网络 f(s) (神经ODE动力学)')
rate_net = RateNet()
opt = torch.optim.Adam(rate_net.parameters(), lr=1e-3)
mse = nn.MSELoss()
lam_accel = 1.0  # 自加速约束权重

s_tr = torch.tensor(s_smooth[:-1].reshape(-1,1), dtype=torch.float32)
v_tr = torch.tensor(ds_dt.reshape(-1,1), dtype=torch.float32)

for ep in range(600):
    rate_net.train()
    v_pred = rate_net(s_tr)
    loss_data = mse(v_pred, v_tr)
    # 自加速: 惩罚 ∂f/∂s < 0 (自动微分)
    s_req = s_tr.clone().requires_grad_(True)
    f_req = rate_net(s_req)
    grad = torch.autograd.grad(f_req.sum(), s_req, create_graph=True)[0]
    accel_penalty = torch.relu(-grad).mean()
    loss = loss_data + lam_accel * accel_penalty
    opt.zero_grad(); loss.backward(); opt.step()
    if (ep+1) % 150 == 0:
        print(f'  ep{ep+1}: data={loss_data.item():.6f} accel_pen={accel_penalty.item():.6f}')

# 学到的 f 形状: 采样查看
with torch.no_grad():
    s_grid = torch.linspace(0.01, 0.95, 50).reshape(-1,1)
    f_grid = rate_net(s_grid).numpy().flatten()
print('\n学到的速率形状 f(s) (s=0.1→0.9):')
print('  ' + ' '.join(f'{v:.4f}' for v in f_grid[::7]))
print('  (若递增 → 自加速; 若平坦 → 线性; 若指数形状 → 超线性加速)')

# ── Step 3: RK4 外推 RUL ──
def rk4_extrapolate(s0, rate_fn, dt=1.0, s_target=1.0, max_steps=100000):
    s = float(s0); steps = 0
    while s < s_target and steps < max_steps:
        s_t = torch.tensor([[s]], dtype=torch.float32)
        with torch.no_grad():
            k1 = rate_fn(s_t).item()
            k2 = rate_fn(torch.tensor([[s + 0.5*dt*k1]])).item()
            k3 = rate_fn(torch.tensor([[s + 0.5*dt*k2]])).item()
            k4 = rate_fn(torch.tensor([[s + dt*k3]])).item()
        s += dt/6*(k1 + 2*k2 + 2*k3 + k4)
        steps += 1
    return steps if s >= s_target else None

def linear_extrapolate(s, k):
    """线性外推对照: 用最后30步斜率"""
    if k < 30: return None
    slope = (s[k]-s[k-30])/30
    if slope <= 1e-6: return None
    return int((1.0 - s[k]) / slope)

print('\n' + '='*70)
print('Step 3: RUL 外推对比 (XJTU 零改动)')
print('='*70)

for bid, (path, true_life) in XJTU_FILES.items():
    cfd = np.load(path).astype(np.float64)
    s = get_scores(cfd)
    print(f'\nXJTU {bid} (真实寿命 {true_life}min):')
    for frac in [0.5, 0.7, 0.9]:
        k = int(len(s)*frac)
        # 神经ODE外推: 从 k 点
        rul_ode = rk4_extrapolate(s[k], rate_net)
        rul_true = true_life - k
        # 线性对照
        rul_lin = linear_extrapolate(s, k)
        ode_str = f'{rul_ode}min' if rul_ode else '无法外推'
        lin_str = f'{rul_lin}min' if rul_lin else '无法外推'
        err_ode = f'{rul_ode - rul_true:+d}min' if rul_ode else '-'
        print(f'  t={k:5d} ({frac:.0%}寿命) s={s[k]:.3f}: '
              f'NeuralODE={ode_str:>10s} (误差{err_ode:>8s}) | 线性={lin_str:>10s} (真实{rul_true}min)')
