"""
PINN 物理状态学习 v3: 无标签训练, 纯物理约束

标签: 无 (不用 t/T!)
约束:
  1. 单调性: 惩罚 s(t+1) < s(t)      (损伤不可逆)
  2. 锚点1: 健康段输出 → 0            (物理: 健康=无退化)
  3. 锚点2: 末端输出 → 1              (物理: 失效=完全退化)
  4. 平滑: 惩罚相邻步二阶差分过大     (退化连续, 无跳变)

训练: IMS B1 (984 文件, 无标签) → 测试: XJTU 零改动
关键验证: XJTU 失效时 s 是否≈1? (若一致 → s 是真正的物理状态)
"""
import sys, numpy as np, torch, torch.nn as nn
from pathlib import Path
from scipy.signal import savgol_filter
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

torch.manual_seed(42); np.random.seed(42)

IMS = np.load(r'C:\Users\31327\Desktop\GitHub\predlab\data\ims_cache\ims_cfd_bearing1.npy').mean(axis=1).astype(np.float64)
XJTU_FILES = {
    '3_1': ('cache_xjtu15/40Hz10kN_3_1.npy', 2538),
    '3_3': ('cache_xjtu15/40Hz10kN_3_3.npy', 371),
    '3_4': ('cache_xjtu15/40Hz10kN_3_4.npy', 1515),
}

# ── 数据: z-score 化 (自基线) ──
def zscore_all(cfd):
    h = int(len(cfd)*0.20)
    return ((cfd - cfd[:h].mean(0)) / (cfd[:h].std(0)+1e-8)).astype(np.float32)

class StateNet(nn.Module):
    """无标签物理状态网络: CFD → s ∈ [0,1]"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(120,64),nn.Tanh(),nn.Linear(64,32),nn.Tanh(),nn.Linear(32,1),nn.Sigmoid())
    def forward(self, x):
        return self.net(x)

def train_physical_state(X_seq, epochs=800, lam_mono=20.0, lam_anchor=5.0, lam_smooth=1.0):
    """
    X_seq: (T, 120) z-score 化的全寿命序列, 无标签
    约束: 单调 + 锚点(健康=0, 失效=1) + 平滑
    """
    model = StateNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    mse = nn.MSELoss()

    T = len(X_seq)
    healthy_end = int(T * 0.20)       # 锚点1: 健康段
    fail_start = int(T * 0.95)        # 锚点2: 末端5%

    Xt = torch.tensor(X_seq)

    for ep in range(epochs):
        model.train()
        s = model(Xt).flatten()  # (T,)

        # 1. 单调性: 惩罚下降
        mono_pen = torch.relu(s[:-1] - s[1:]).mean()

        # 2. 锚点
        anchor_pen = mse(s[:healthy_end], torch.zeros_like(s[:healthy_end])) \
                   + mse(s[fail_start:], torch.ones_like(s[fail_start:]))

        # 3. 平滑: 二阶差分惩罚 (退化连续)
        d1 = s[1:] - s[:-1]
        d2 = d1[1:] - d1[:-1]
        smooth_pen = torch.abs(d2).mean()

        loss = lam_mono*mono_pen + lam_anchor*anchor_pen + lam_smooth*smooth_pen

        opt.zero_grad(); loss.backward(); opt.step()

        if (ep+1) % 200 == 0:
            print(f'  ep{ep+1}: mono={mono_pen.item():.5f} anchor={anchor_pen.item():.5f} smooth={smooth_pen.item():.5f}')
    return model

def evaluate_state(model, cfd, label):
    """评估: 单调性, rho, 失效时s值(标定一致性)"""
    X = zscore_all(cfd)
    model.eval()
    with torch.no_grad():
        s = model(torch.tensor(X)).numpy().flatten()

    T = len(s)
    # 单调性 (平滑后)
    w = max(5, T//100)
    ss = np.convolve(s, np.ones(w)/w, mode='valid')
    mono = np.sum(np.diff(ss) >= -1e-4) / len(ss)

    # 与时间位置的相关性
    rho, _ = spearmanr(s, np.arange(T)/T)

    # 标定一致性: 末端5%的 s 值 (物理上应接近1)
    s_end = s[int(T*0.95):].mean()
    s_health = s[:int(T*0.20)].mean()

    print(f'  {label}: rho={rho:.3f} 单调={mono*100:.0f}% '
          f'健康段s={s_health:.2f} 末端s={s_end:.2f} s范围=[{s.min():.2f},{s.max():.2f}]')
    return rho, mono, s_end, s

print('='*70)
print('PINN 物理状态学习 v3: 无标签, 纯物理约束 (单调+锚点+平滑)')
print('='*70)

# 训练: IMS 全寿命序列, 无标签
print('\n训练 (IMS B1, 984文件, 无标签):')
state_net = train_physical_state(zscore_all(IMS))

print('\n评估 (IMS 训练 → 零改动推理):')
results = {}
s_ims = evaluate_state(state_net, IMS, 'IMS B1 (训练域)')
for bid, (path, life) in XJTU_FILES.items():
    cfd = np.load(path).astype(np.float64)
    rho, mono, s_end, s = evaluate_state(state_net, cfd, f'XJTU {bid}')
    results[bid] = {'s': s, 's_end': s_end, 'life': life}

# ── 如果标定一致 (XJTU 失效时 s≈1): 在物理状态上学 f(s) → RUL ──
print('\n' + '='*70)
print('Step 2: 若末端s≈1 → 物理状态可跨数据集 → 学 f(s) 外推 RUL')
print('='*70)

consistency_ok = all(results[b]['s_end'] > 0.85 for b in results)
print(f'跨数据集标定一致性 (XJTU末端s>0.85): {"YES" if consistency_ok else "NO"}')
for b in results:
    print(f'  {b}: 末端s={results[b]["s_end"]:.2f}')

if consistency_ok:
    # 用 IMS 的 s 学速率
    _, _, _, s_train = evaluate_state(state_net, IMS, 'IMS (s曲线)')
    s_smooth = savgol_filter(s_train, 51, 2)
    dq = np.diff(s_smooth) / 10  # IMS 每文件10分钟 → 每分钟速率

    class RateNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(1,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,1))
        def forward(self, s):
            return torch.nn.functional.softplus(self.net(s), beta=5.0)

    rate_net = RateNet()
    opt = torch.optim.Adam(rate_net.parameters(), lr=1e-3)
    mse = nn.MSELoss()
    s_tr = torch.tensor(s_smooth[:-1].reshape(-1,1), dtype=torch.float32)
    v_tr = torch.tensor(dq.reshape(-1,1), dtype=torch.float32)
    for ep in range(400):
        v_pred = rate_net(s_tr)
        loss = mse(v_pred, v_tr)
        s_req = s_tr.clone().requires_grad_(True)
        f_req = rate_net(s_req)
        grad = torch.autograd.grad(f_req.sum(), s_req, create_graph=True)[0]
        loss = loss + 1.0*torch.relu(-grad).mean()
        opt.zero_grad(); loss.backward(); opt.step()

    def rk4(s0, rate_fn, dt=1.0, max_steps=200000):
        s = float(s0); steps = 0
        while s < 0.999 and steps < max_steps:
            with torch.no_grad():
                k1 = rate_fn(torch.tensor([[s]])).item()
                k2 = rate_fn(torch.tensor([[s+0.5*dt*k1]])).item()
                k3 = rate_fn(torch.tensor([[s+0.5*dt*k2]])).item()
                k4 = rate_fn(torch.tensor([[s+dt*k3]])).item()
            s += dt/6*(k1+2*k2+2*k3+k4)
            steps += 1
        return steps if s >= 0.999 else None

    for bid, info in results.items():
        s = info['s']; life = info['life']
        print(f'\nXJTU {bid} (真实寿命 {life}min):')
        for frac in [0.5, 0.7, 0.9]:
            k = int(len(s)*frac)
            rul = rk4(s[k], rate_net)
            rul_true = life - k
            err = rul - rul_true if rul else None
            print(f'  t={k:5d} ({frac:.0%}) s={s[k]:.3f}: RUL={rul if rul else "无法外推"}min '
                  f'误差={err if err is not None else "-":}min (真实{rul_true}min)')
else:
    print('\n标定不一致 → 物理状态假设不成立, 终止外推.')
    print('这说明: 即使单调+锚点约束, MLP 在跨数据集上的输出仍受输入分布影响.')
