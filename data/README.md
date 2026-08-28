# 数据下载与准备

本仓库**不重分发**任何原始数据. 两个数据集均需自行从官方渠道获取, 使用时请引用原始文献.

---

## 1. IMS Bearing Data Set (主实验)

**来源**: NSF I/UCR Center for Intelligent Maintenance Systems, University of Cincinnati / Rexnord Corp.

**下载**: [NASA Prognostics Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) → 检索 "Bearing Data Set".
GitHub 镜像 (非官方, 仅备用): <https://github.com/coolwulf/IMS-DATASET>

本仓库用 **Set 2** (4 轴承同轴, B1 内圈故障演化到失效, B2/3/4 全程健康).

**引用**:
> Lee, J., Qiu, H., Yu, G., Lin, J., Rexnord Technical Services (2007). "IMS, University of Cincinnati. Bearing Data Set", *NASA Prognostics Data Repository*, NASA Ames Research Center, Moffett Field, CA.

### 目录组织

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

### 提取特征

```bash
python experiments/prepare_ims.py
```

从 `ims_raw/` 提取 CFD 120 维特征到 `ims_cache/`. 首次运行必跑, 后续实验直接读 cache.

数据规格:
- 4 bearing (B1 内圈故障, B2/3/4 健康)
- 984 个 10 分钟快照
- 每快照 20480 采样点 @ 20 kHz
- 每快照切 10 段 (无重叠, window = step = 2048), 每段提 120 维 CFD → 每 bearing (984, 10, 120)

---

## 2. XJTU-SY Bearing Data Set (跨数据集验证)

**来源**: 西安交通大学 (雷亚国教授团队) 与浙江长兴昇阳科技有限公司联合发布.

**下载**: 官方发布页 <https://biaowang.tech/xjtu-sy-bearing-datasets/> (或课题组主页). 需按发布方要求申请/致谢.

15 轴承, 3 工况 (转速与载荷组合), 25.6 kHz 采样, 全部 run-to-failure.

**引用 (使用该数据集时必须引用)**:
> Wang, B., Lei, Y., Li, N., Li, N. (2020). "A Hybrid Prognostics Approach for Estimating Remaining Useful Life of Rolling Element Bearings". *IEEE Transactions on Reliability*, 69(1), 401-412. DOI: [10.1109/TR.2018.2882682](https://doi.org/10.1109/TR.2018.2882682)

### 路径配置

XJTU 数据路径**不硬编码**, 通过环境变量传入:

```bash
# Linux / macOS
export XJTU_DATA_BASE=/path/to/XJTU-SY_Bearing_Datasets

# Windows (bash)
export XJTU_DATA_BASE="D:/path/to/XJTU-SY_Bearing_Datasets"

python experiments/eval_xjtu_online.py
```

`XJTU_DATA_BASE` 应指向包含工况子目录 (如 `35Hz12kN/`, `37.5Hz11kN/`, `40Hz10kN/`) 的那一层.

> **注意**: XJTU 在本仓库中**仅用于零改动迁移验证**, 不参与任何训练、调参或选维. 这是"跨数据集零改动"结论成立的前提.
