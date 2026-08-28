"""
标准 PINN 形态: CFD→D 网络 + Paris 物理损失 (inverse PINN, C/m 可学习)

形态 (学界标准):
  LossTotal = ω·LossData + (1-ω)·LossPhysical
  LossData     = MSE(D_net, t/T)          网络输出 vs 时间标签
  LossPhysical = MSE(dD/dt, C·D^m)        Paris 残差 (数值差分)
  C, m 作为可学习参数 (inverse PINN)

训练: IMS (前80%) | 测试: XJTU 零改动
外推: 用学到的 C, m 从最后一个 D 积分到 1.0 → RUL
"""
import sys, numpy as np, torch, torch.nn as nn
from pathlib import Path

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

# ── 数据: 基线归一化 ──
def zscore_all(cfd):
    h = int(len(cfd)*0.20)
    return ((cfd - cfd[:h].mean(0)) / (cfd[:h].std(0)+1e-8)).astype(np.float32)

IMS_z = zscore_all(IMS)
IMS_y = (np.arange(len(IMS)) / max(len(IMS)-1, 1)).astype(np.float32)  # t/T 标签

# ── 网络 + 物理参数 ──
class PINet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(120,64),nn.Tanh(),nn.Linear(64,32),nn.Tanh(),nn.Linear(32,1))
        # 物理参数 (inverse PINN): C, m 可学习
        self.logC = nn.Parameter(torch.tensor(np.log(1e-3), dtype=torch.float32))
        self.m = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
    def forward(self, x):
        return torch.sigmoid(self.net(x))
    def paris_params(self):
        return torch.exp(self.logC), torch.clamp(self.m, 1.2, 5.0)

# ── 训练 ──
SEQ_LEN = 200
BATCH = 32
model = PINet()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
mse = nn.MSELoss()

print('训练 PINN (IMS 前80%, 序列段训练, Paris 物理损失)')
n_tr = int(len(IMS_z)*0.8)
X_all = torch.tensor(IMS_z[:n_tr])
y_all = torch.tensor(IMS_y[:n_tr])

for ep in range(500):
    model.train()
    # 随机序列段
    starts = np.random.randint(0, n_tr - SEQ_LEN, BATCH)
    loss_total = 0
    loss_data_sum = 0; loss_phys_sum = 0
    for st in starts:
        seg_x = X_all[st:st+SEQ_LEN]          # (200, 120)
        seg_y = y_all[st:st+SEQ_LEN]          # (200,)
        D = model(seg_x).flatten()            # (200,)
        # 数据损失
        ld = mse(D, seg_y)
        # 物理损失: dD/dt vs C·D^m (数值差分)
        C, m = model.paris_params()
        dD = D[1:] - D[:-1]                   # dt=1
        phys = C * (D[:-1] ** m)
        lp = mse(dD, phys)
        loss = ld + 0.5 * lp
        loss_total += loss
        loss_data_sum += ld.item(); loss_phys_sum += lp.item()
    opt.zero_grad()
    loss_total.backward()
    opt.step()
    if (ep+1) % 100 == 0:
        Cv, mv = model.paris_params()
        print(f'  ep{ep+1}: data={loss_data_sum/BATCH:.5f} phys={loss_phys_sum/BATCH:.5f} '
              f'C={Cv.item():.2e} m={mv.item():.2f}')

C_learned, m_learned = model.paris_params()
print(f'\n学到的 Paris 参数: C={C_learned.item():.2e}, m={m_learned.item():.2f}')

# ── 测试: XJTU 零改动 ──
print('\n' + '='*70)
print('测试: XJTU 零改动 (CFD→D 网络, Paris 参数外推 RUL)')
print('='*70)

model.eval()
for bid, (path, life) in XJTU_FILES.items():
    cfd = np.load(path).astype(np.float64)
    X_t = torch.tensor(zscore_all(cfd))
    with torch.no_grad():
        D = model(X_t).numpy().flatten()
    n = len(D)
    print(f'\nXJTU {bid} (寿命 {life}min, D范围[{D.min():.2f},{D.max():.2f}]):')
    for frac in [0.5, 0.7, 0.85, 0.92]:
        k = int(n*frac)
        D0 = D[k]
        # 用学到的 C, m 积分外推
        Cv, mv = C_learned.item(), m_learned.item()
        d, steps = float(D0), 0
        while d < 1.0 and steps < 200000:
            d = d + Cv*(d**mv)*1.0
            steps += 1
        rul_p = steps
        rul_t = n - k
        if rul_p > 0:
            print(f'  {frac*100:.0f}%寿命: D={D0:.3f} RUL={rul_p:7.0f} 真实={rul_t:7.0f} 误差={abs(rul_p-rul_t)/rul_t*100:6.0f}%')
        else:
            print(f'  {frac*100:.0f}%寿命: 外推失败')
