"""
IMS 原始信号 → CFD 120 维特征
============================================

数据: NSF I/UCR IMS Set2 全寿命退化, 4 bearing × 984 文件 × 20480 点 @ 20 kHz.
下载: NASA PCoE Prognostics Data Repository, 详见 data/README.md.

**特征提取**: 使用与 vibrolab 完全一致的 CFD 120 维提取器
(predlab.features.extract_cfd, 逐维公式对齐 vibrolab/vibrolab/features.py).

流程:
    每个 .ascii 文件 (20480 × 4) → 每 bearing 一列 → 切 10 段 (2048 点/段)
    → extract_cfd(fs=20000) → (10, 120)
    最终每 bearing 得到 (984, 10, 120) 缓存.

输出到 data/ims_cache/.
用法:
    1. 修改下方 IMS_RAW_DIR 为你本地 IMS Set2 的 `data/` 目录 (含 984 个 .ascii 文件),
       或通过环境变量 IMS_RAW_DIR 指定
    2. python experiments/prepare_ims.py
"""
from __future__ import annotations
import os, sys, pickle
import numpy as np
from datetime import datetime
from pathlib import Path

# 引入本仓库 features
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from predlab.features import extract_cfd

# ---- 配置 ----
# 修改此路径为你本地 IMS Set2 的 data/ 目录 (含 984 个 .ascii 文件)
# 或通过环境变量指定: export IMS_RAW_DIR=/path/to/IMS-DATASET/data
IMS_RAW_DIR = Path(os.environ.get('IMS_RAW_DIR',
                                  str(Path(__file__).resolve().parent.parent /
                                      'data' / 'IMS-DATASET' / 'data')))
OUT_DIR = Path(__file__).resolve().parent.parent / 'data' / 'ims_cache'
OUT_DIR.mkdir(parents=True, exist_ok=True)

FS = 20000          # IMS Set2 采样率
WINDOW = 2048       # 每段长度
SEGMENTS_PER_FILE = 10   # 20480 / 2048 = 10
N_BEARINGS = 4      # IMS Set2: 4 通道 = 4 bearing


def parse_timestamp(fname: str) -> datetime:
    """从文件名 '2004.02.12.10.32.39' 解析时间戳."""
    parts = fname.split('.')
    return datetime(int(parts[0]), int(parts[1]), int(parts[2]),
                    int(parts[3]), int(parts[4]), int(parts[5]))


def load_one_file(fp: Path) -> np.ndarray:
    """加载一个 IMS 文件 (20480 × 4 tab-separated ascii)."""
    return np.loadtxt(fp, dtype=np.float32)


def cut_windows(signal_1d: np.ndarray, window: int, n_seg: int) -> np.ndarray:
    """把 20480 点信号切成 (n_seg, window). 顺序切, 无重叠."""
    return signal_1d[: n_seg * window].reshape(n_seg, window)


def main():
    files = sorted(IMS_RAW_DIR.iterdir(), key=lambda p: p.name)
    n_files = len(files)
    print(f'IMS 原始文件数: {n_files}')
    assert n_files >= 900, f'预期 984 文件, 实际 {n_files}, 请检查数据完整性'

    # 每 bearing 一个 buffer
    features_by_bearing = [np.zeros((n_files, SEGMENTS_PER_FILE, 120), dtype=np.float32)
                            for _ in range(N_BEARINGS)]
    timestamps = []

    for i, fp in enumerate(files):
        if i % 50 == 0:
            print(f'  [{i+1}/{n_files}] {fp.name}')

        arr = load_one_file(fp)  # (20480, 4)
        if arr.shape != (20480, 4):
            print(f'  ⚠️  {fp.name} shape={arr.shape}, 跳过')
            continue

        timestamps.append(parse_timestamp(fp.name))

        for b in range(N_BEARINGS):
            windows = cut_windows(arr[:, b], WINDOW, SEGMENTS_PER_FILE)  # (10, 2048)
            feats = extract_cfd(windows, fs=FS)                          # (10, 120)
            features_by_bearing[b][i] = feats

    # 保存
    for b in range(N_BEARINGS):
        out_fp = OUT_DIR / f'ims_cfd_bearing{b+1}.npy'
        np.save(out_fp, features_by_bearing[b])
        print(f'  保存: {out_fp}  shape={features_by_bearing[b].shape}')

    idx_fp = OUT_DIR / 'ims_time_index.pkl'
    with open(idx_fp, 'wb') as f:
        pickle.dump({'timestamps': timestamps, 'n_files': len(timestamps)}, f)
    print(f'  保存: {idx_fp}  n_files={len(timestamps)}')

    print()
    print(f'✅ 完成. 输出到 {OUT_DIR}')
    print(f'   每 bearing 形状: (984, 10, 120)')
    print(f'   使用 vibrolab 版 CFD (与 predlab.features 一致)')


if __name__ == '__main__':
    main()
