"""
在线自适应 RUL v2: 未压缩 logits 对抗饱和

v1 问题: MLP sigmoid 输出在退化末期饱和 → 斜率低估 → 后期外推发散
v2 修法: 用 sigmoid 前的 logits (未压缩) 做在线指数拟合
         饱和被解除, 末期斜率保持真实

协议: 严格在线 (检查点 k 只用 t≤k), 指数拟合 log(q)=a+b·t, 外推至 q_fail
对照: v1 (sigmoid s), 本版 (logits q)
"""
import sys, numpy as np, torch, torch.nn as nn
from pathlib import Path
from scipy.optimize import curve_fit
from scipy.stats import linregress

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

# ── MLP (保存 logits 和 sigmoid 两个输出) ──
class DegNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(120,64),nn.Tanh(),nn.Linear(64,32),nn.Tanh(),nn.Linear(32,1))
    def forward(self, x):
        z = self.net(x)          # logits (未压缩)
        s = torch.sigmoid(z)     # 分数 (压缩)
        return s, z

h_end = int(len(IMS)*0.20)
bm = IMS[:h_end].mean(0); bs = IMS[:h_end].std(0)+1e-8
n_tr = int(len(IMS)*0.8)
idx = np.arange(n_tr)
model = DegNet(); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
mse = nn.MSELoss()
Xt = torch.tensor(((IMS[idx]-bm)/bs).astype(np.float32))
yt = torch.tensor((idx/max(len(IMS)-1,1)).astype(np.float32).reshape(-1,1))
for _ in range(400):
    opt.zero_grad(); s, z = model(Xt)
    loss = mse(s, yt); loss.backward(); opt.step()

def zscore_self(cfd):
    h = int(len(cfd)*0.20)
    return ((cfd - cfd[:h].mean(0)) / (cfd[:h].std(0)+1e-8)).astype(np.float32)

def get_s_z(cfd):
    model.eval()
    with torch.no_grad():
        s, z = model(torch.tensor(zscore_self(cfd)))
        return s.numpy().flatten(), z.numpy().flatten()

def online_extrapolate(q, k, mode='exp', q_fail=None):
    """在线外推: 只用 t≤k, 返回 RUL 预测 (分钟) 或 None"""
    n = len(q)
    t = np.arange(k+1)
    qv = q[:k+1]

    start = max(10, int(k*0.05))
    t_f = t[start:]; q_f = qv[start:]
    if len(t_f) < 15 or np.std(q_f) < 1e-4:
        return None

    try:
        if mode == 'exp':
            # log 域线性: log(q) = a + b·t
            lq = np.log(np.maximum(q_f, 1e-6))
            res = linregress(t_f, lq)
            if res.slope <= 0:
                return None
            t_fail = (np.log(q_fail) - res.intercept) / res.slope
        else:
            res = linregress(t_f, q_f)
            if res.slope <= 0:
                return None
            t_fail = (q_fail - res.intercept) / res.slope
        rul = t_fail - k
        return max(0, int(rul))
    except Exception:
        return None

print('='*70)
print('在线自适应 RUL v2: sigmoid s vs 未压缩 logits q')
print('='*70)

# q_fail: IMS 末端 logits 值 (作为失效阈值)
_, z_ims = get_s_z(IMS)
q_fail = float(z_ims[-1])
print(f'q_fail (IMS末端logits) = {q_fail:.2f}\n')

for bid, (path, life) in XJTU_FILES.items():
    cfd = np.load(path).astype(np.float64)
    s, z = get_s_z(cfd)
    print(f'XJTU {bid} (真实寿命 {life}min, logits范围[{z.min():.1f},{z.max():.1f}]):')
    for frac in [0.5, 0.6, 0.7, 0.8, 0.9]:
        k = int(len(z)*frac)
        rul_true = life - k
        # 方案1: sigmoid s + 指数外推
        r1 = online_extrapolate(s, k, 'exp', q_fail=1.0)
        # 方案2: logits q + 线性外推
        r2 = online_extrapolate(z, k, 'lin', q_fail=q_fail)
        # 方案3: logits q + 指数(log域)外推
        r3 = online_extrapolate(z, k, 'exp', q_fail=q_fail)

        def fmt(r):
            if r is None: return '无法外推'
            return f'{r:6d}min ({abs(r-rul_true)/rul_true*100:.0f}%)'
        print(f'  {frac:.0%}寿命: s+exp={fmt(r1)} | z+lin={fmt(r2)} | z+exp={fmt(r3)} (真实{rul_true}min)')
    print()
