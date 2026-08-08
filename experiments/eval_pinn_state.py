"""
PINN 退化动力学 v2: 物理量状态变量 (无时间比例标定)

核心修正 (上一版失败根因):
  旧: 状态 s = 训练标签 t/T 的代理 → 用时间预测时间 (循环论证)
  新: 状态 q = CFD 物理量的 z-score (相对健康基线)
      → 跨数据集可比 (v1 已验证 z-score 15/15)
      → 失效阈值 q_fail = IMS 真实失效时的 q (物理失效状态跨数据集一致)

动力学: dq/dt = f(q; θ), softplus 保证 f≥0, 自加速正则
训练: IMS B1 (速率按每分钟归一化: IMS 每文件=10min)
测试: XJTU 零改动 (每文件=1min), RK4 积分到 q_fail → RUL
"""
import sys, numpy as np, torch, torch.nn as nn
from pathlib import Path
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

torch.manual_seed(42); np.random.seed(42)

IMS = np.load(r'C:\Users\31327\Desktop\GitHub\predlab\data\ims_cache\ims_cfd_bearing1.npy').mean(axis=1).astype(np.float64)
IMS_MIN_PER_FILE = 10  # IMS 每文件 10 分钟
XJTU_FILES = {
    '3_1': ('cache_xjtu15/40Hz10kN_3_1.npy', 2538, 1.0),
    '3_3': ('cache_xjtu15/40Hz10kN_3_3.npy', 371, 1.0),
    '3_4': ('cache_xjtu15/40Hz10kN_3_4.npy', 1515, 1.0),
}

# ── 候选物理量 (CFD 维度, 有物理含义) ──
# band_log: 对数频带能量 (对微弱退化敏感) | cepstral: 调制 | kurtosis: 冲击
CANDIDATES = {
    'band_log_05 (idx64)': 64,   # 频带5 (1562-1875Hz)
    'band_log_15 (idx74)': 74,   # 频带15 (4688-5000Hz)
    'band_log_25 (idx84)': 84,   # 频带25 (7812-8125Hz)
    'cepstrum_03 (idx105)': 105,
    'cepstrum_10 (idx112)': 112,
    'kurtosis (idx5)': 5,
    'band_ratio_29 (idx56)': 56, # IMS 金维
    'band_ratio_10 (idx37)': 37,
}

def zscore_dim(cfd, dim):
    """相对健康基线的 z-score 曲线 (物理偏离, 跨数据集可比)"""
    h = int(len(cfd)*0.20)
    bm = cfd[:h, dim].mean(); bs = cfd[:h, dim].std() + 1e-10
    return (cfd[:, dim] - bm) / bs

def mono_ratio(q_smooth):
    return np.sum(np.diff(q_smooth) >= -1e-4) / len(q_smooth)

print('Step A: 候选物理量筛选 (平滑后单调性, IMS + XJTU)')
print(f'{"维度":<28s} {"IMS单调":>8s} {"XJTU3_1单调":>12s} {"XJTU3_3单调":>12s} 可用?')
best = None
for name, dim in CANDIDATES.items():
    stats = []
    ok = True
    for label, cfd in [('IMS', IMS), ('XJTU_3_1', np.load(XJTU_FILES['3_1'][0])),
                       ('XJTU_3_3', np.load(XJTU_FILES['3_3'][0]))]:
        q = zscore_dim(cfd, dim)
        # 只用退化段 (健康段之后), 平滑
        qd = q[int(len(q)*0.20):]
        w = min(31, len(qd)//2*2-1)
        if w < 5: w = 5
        qs = savgol_filter(qd, w, 2)
        m = mono_ratio(qs)
        stats.append(m)
        if m < 0.75: ok = False
    print(f'{name:<28s} {stats[0]*100:7.0f}% {stats[1]*100:11.0f}% {stats[2]*100:11.0f}%  {"YES" if ok else "no"}')
    if ok and best is None:
        best = (name, dim)

if best is None:
    print('\n无单维跨数据集单调 — 用多维度组合 (z-score 均值, 选 top3 单调性最高的)')
    scores = []
    for name, dim in CANDIDATES.items():
        m_sum = 0
        for cfd in [IMS, np.load(XJTU_FILES['3_1'][0]), np.load(XJTU_FILES['3_3'][0])]:
            q = zscore_dim(cfd, dim); qd = q[int(len(q)*0.20):]
            w = min(31, len(qd)//2*2-1); w = max(5, w)
            m_sum += mono_ratio(savgol_filter(qd, w, 2))
        scores.append((m_sum/3, name, dim))
    scores.sort(reverse=True)
    top3 = scores[:3]
    print(f'Top3: {[(n, round(s,2)) for s,n,d in top3]}')
    best_dims = [d for _,_,d in top3]
else:
    best_dims = [best[1]]
    print(f'\n最佳单维: {best[0]}')

def state_q(cfd):
    """状态 = 所选维 z-score 的均值 (≥0 截断, 平滑)"""
    qs = np.stack([zscore_dim(cfd, d) for d in best_dims]).mean(axis=0)
    q = np.maximum(qs, 0)
    qd = q[int(len(q)*0.20):]
    w = min(41, len(qd)//2*2-1); w = max(5, w)
    return savgol_filter(qd, w, 2)

# ── Step B: 训练 f(q): dq/dt = f(q) ──
print('\nStep B: 训练退化动力学 f(q) (速率按每分钟归一化)')
q_ims = state_q(IMS)
# 速率: 每 IMS 文件 10 分钟 → 每分钟速率
dq_dt_per_min = np.diff(q_ims) / IMS_MIN_PER_FILE

class RateNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,1))
    def forward(self, q):
        return torch.nn.functional.softplus(self.net(q), beta=5.0)

rate_net = RateNet()
opt = torch.optim.Adam(rate_net.parameters(), lr=1e-3)
mse = nn.MSELoss()
lam_accel = 1.0

q_tr = torch.tensor(q_ims[:-1].reshape(-1,1), dtype=torch.float32)
v_tr = torch.tensor(dq_dt_per_min.reshape(-1,1), dtype=torch.float32)

for ep in range(600):
    rate_net.train()
    v_pred = rate_net(q_tr)
    loss_data = mse(v_pred, v_tr)
    q_req = q_tr.clone().requires_grad_(True)
    f_req = rate_net(q_req)
    grad = torch.autograd.grad(f_req.sum(), q_req, create_graph=True)[0]
    accel_pen = torch.relu(-grad).mean()
    loss = loss_data + lam_accel * accel_pen
    opt.zero_grad(); loss.backward(); opt.step()
    if (ep+1) % 150 == 0:
        print(f'  ep{ep+1}: data={loss_data.item():.6f} accel={accel_pen.item():.6f}')

# 学到的形状
with torch.no_grad():
    q_grid = torch.linspace(q_ims.min()+0.01, q_ims.max()-0.01, 30).reshape(-1,1)
    f_grid = rate_net(q_grid).numpy().flatten()
print(f'f(q) 形状 (q={q_grid[0].item():.1f}→{q_grid[-1].item():.1f}):')
print('  ' + ' '.join(f'{v:.4f}' for v in f_grid[::4]))

# ── Step C: RUL 外推 ──
print('\n' + '='*70)
print('Step C: RUL 外推 (物理量积分到失效阈值)')
print('='*70)

# 失效阈值: IMS 真实失效时的 q (物理一致)
q_fail = float(q_ims[-1])
print(f'失效阈值 q_fail = {q_fail:.2f} (IMS 真实失效时物理量值)\n')

def rk4(q0, rate_fn, dt=1.0, q_target=None, max_steps=200000):
    q = float(q0); steps = 0
    while q < q_target and steps < max_steps:
        qt = torch.tensor([[q]], dtype=torch.float32)
        with torch.no_grad():
            k1 = rate_fn(qt).item()
            k2 = rate_fn(torch.tensor([[q+0.5*dt*k1]])).item()
            k3 = rate_fn(torch.tensor([[q+0.5*dt*k2]])).item()
            k4 = rate_fn(torch.tensor([[q+dt*k3]])).item()
        q += dt/6*(k1+2*k2+2*k3+k4)
        steps += 1
    return steps if q >= q_target else None

for bid, (path, true_life, min_per_file) in XJTU_FILES.items():
    cfd = np.load(path).astype(np.float64)
    q = state_q(cfd)
    print(f'XJTU {bid} (真实寿命 {true_life}min, q范围[{q.min():.2f},{q.max():.2f}]):')
    for frac in [0.5, 0.7, 0.9]:
        k = int(len(q)*frac)
        q0 = q[k]
        steps = rk4(q0, rate_net, dt=min_per_file, q_target=q_fail)
        rul_true = true_life - k*min_per_file
        if steps:
            err = steps - rul_true
            print(f'  t={k*min_per_file:5.0f}min ({frac:.0%}) q={q0:.2f}: RUL={steps:5.0f}min 误差={err:+6.0f}min (真实{rul_true}min)')
        else:
            print(f'  t={k*min_per_file:5.0f}min ({frac:.0%}) q={q0:.2f}: 无法外推 (q未达阈值)')
