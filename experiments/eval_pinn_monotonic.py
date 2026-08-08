"""
CFD × 弱物理先验: 单调性约束的退化分数网络

假设: 定量公式(指数/幂律)不跨数据集通用, 但退化"性质"通用:
  单调性(损伤不可逆) + 边界性(健康=0, 失效=1)

方法: 小MLP 学 CFD→退化分数 s∈[0,1]
  数据损失: MSE(s_pred, t/T)   (时序位置作为软标签)
  物理损失: hinge( s(t) - s(t+1) )  → 惩罚相邻步的下降

训练: IMS B1 (984 files)  → 测试: XJTU 零改动

对照: MLP-noReg (纯回归) vs MLP-mono (单调约束)
"""
import sys, numpy as np, torch, torch.nn as nn
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

torch.manual_seed(42)
np.random.seed(42)

# ── 数据 ──
IMS = np.load(r'C:\Users\31327\Desktop\GitHub\predlab\data\ims_cache\ims_cfd_bearing1.npy').mean(axis=1).astype(np.float64)
XJTU_FILES = {
    '3_1': 'cache_xjtu15/40Hz10kN_3_1.npy',
    '3_3': 'cache_xjtu15/40Hz10kN_3_3.npy',
    '3_4': 'cache_xjtu15/40Hz10kN_3_4.npy',
}

def make_dataset(cfd, train_frac=1.0, seed=42):
    """cfd: (T, 120) → X (T,120), y=t/T (退化分数), 且按时间排序"""
    rng = np.random.RandomState(seed)
    idx = np.arange(len(cfd))
    if train_frac < 1.0:
        n_tr = int(len(idx) * train_frac)
        idx = idx[:n_tr]
    X = cfd[idx].astype(np.float32)
    y = (idx / max(len(cfd) - 1, 1)).astype(np.float32).reshape(-1, 1)
    return X, y

# 标准化: 用 IMS 前20%健康段标定 (predlab 同款基线归一化)
healthy_end = int(len(IMS) * 0.20)
scaler_mean = IMS[:healthy_end].mean(0)
scaler_std = IMS[:healthy_end].std(0) + 1e-8
IMS_X, IMS_y = make_dataset(IMS, train_frac=0.8)
IMS_X = (IMS_X - scaler_mean) / scaler_std

# ── 模型 ──
class DegNet(nn.Module):
    def __init__(self, n_in=120):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 64), nn.Tanh(),
            nn.Linear(64, 32), nn.Tanh(),
            nn.Linear(32, 1), nn.Sigmoid(),
        )
    def forward(self, x):
        return self.net(x)

def train(X, y, use_mono=True, lam=10.0, epochs=300, lr=1e-3):
    model = DegNet()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    Xt = torch.tensor(X); yt = torch.tensor(y)

    for ep in range(epochs):
        model.train()
        pred = model(Xt)
        loss_data = mse(pred, yt)

        loss = loss_data
        if use_mono:
            # 单调性: 相邻时间步 (按时间顺序), 惩罚 s(t) > s(t+1)
            s_cur = pred[:-1]; s_next = pred[1:]
            mono_penalty = torch.relu(s_cur - s_next).mean()
            loss = loss_data + lam * mono_penalty

        opt.zero_grad()
        loss.backward()
        opt.step()

        if (ep + 1) % 100 == 0:
            print(f'  ep{ep+1}: loss={loss.item():.4f} data={loss_data.item():.4f}' +
                  (f' mono={mono_penalty.item():.4f}' if use_mono else ''))
    return model

def evaluate(model, cfd, label, use_self_baseline=False):
    """零改动推理: 输出退化分数序列, 评估单调性与相关性
    use_self_baseline=True: 每个测试轴承用自己的健康段标定 (predlab 跨数据集做法)"""
    if use_self_baseline:
        bm = cfd[:int(len(cfd)*0.20)].mean(0)
        bs = cfd[:int(len(cfd)*0.20)].std(0) + 1e-8
        X = ((cfd - bm) / bs).astype(np.float32)
    else:
        X = ((cfd - scaler_mean) / scaler_std).astype(np.float32)
    model.eval()
    with torch.no_grad():
        s = model(torch.tensor(X)).numpy().flatten()

    T = len(s)
    y_true = np.arange(T) / max(T - 1, 1)

    # 单调性 (移动平均去噪后非递减比例)
    win = max(5, T // 100)
    s_smooth = np.convolve(s, np.ones(win)/win, mode='valid')
    mono_ratio = np.sum(np.diff(s_smooth) >= -1e-4) / len(s_smooth)

    # 相关性 (spearman)
    from scipy.stats import spearmanr
    rho, _ = spearmanr(s, y_true)

    # 首段斜率 (健康段应接近0)
    first_slope = np.polyfit(np.arange(min(50, T//5)), s[:min(50, T//5)], 1)[0]

    print(f'  {label}: rho={rho:.3f} monotonic={mono_ratio*100:.0f}% first_slope={first_slope:.4f} s_range=[{s.min():.2f},{s.max():.2f}]')
    return rho, mono_ratio

# ── 主流程 ──
print('=' * 60)
print('CFD × 弱物理先验: 单调性约束退化分数网络')
print('训练: IMS B1 (984 files) | 测试: XJTU 零改动')
print('=' * 60)

for use_mono, tag in [(False, 'MLP-NoReg'), (True, 'MLP-Mono')]:
    print(f'\n--- 训练 {tag} ---')
    model = train(IMS_X, IMS_y, use_mono=use_mono, lam=10.0, epochs=300)

    print(f'\n--- {tag} 评估 (IMS 训练 → 零改动推理) ---')
    # IMS 自检 (全部数据)
    evaluate(model, IMS, 'IMS B1 (训练域自检)')
    # XJTU 跨数据集: 全局标定 vs 自基线标定
    for bid, path in XJTU_FILES.items():
        cfd = np.load(path).astype(np.float64)
        evaluate(model, cfd, f'XJTU {bid} (全局标定)')
        evaluate(model, cfd, f'XJTU {bid} (自基线标定)', use_self_baseline=True)
