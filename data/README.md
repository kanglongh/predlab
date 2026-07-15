# IMS 数据下载与准备

## 下载

**IMS Bearing Dataset (Set2)** — NSF I/UCR Center for Intelligent Maintenance Systems.

下载地址: (待补充官方链接)
或使用 GitHub 镜像: <https://github.com/coolwulf/IMS-DATASET>

## 目录组织

```
data/
├── README.md              # (本文件)
├── ims_raw/               # 原始数据 (不进 git, 约 100+ MB)
│   ├── 2004.02.12.10.32.39
│   ├── 2004.02.12.10.42.39
│   └── ... (984 个 timestamp 文件)
└── ims_cache/             # CFD 120 维预提取特征 (不进 git)
    ├── ims_cfd_bearing1.npy   # (984, 10, 120)
    ├── ims_cfd_bearing2.npy
    ├── ims_cfd_bearing3.npy
    ├── ims_cfd_bearing4.npy
    └── ims_time_index.pkl     # 时间戳索引
```

## 提取特征

**明天填**: `python experiments/prepare_ims.py` — 从 `ims_raw/` 提取 CFD 120 维特征到 `ims_cache/`.

数据规格:
- 4 bearing (B1 内圈故障, B2/3/4 健康)
- 984 个 10 分钟快照
- 每快照 20480 采样点 @ 20 kHz
- 每快照切 10 段, 每段提 120 维 CFD → 每 bearing (984, 10, 120)
