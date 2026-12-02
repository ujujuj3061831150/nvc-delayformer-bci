# Physiology-Guided Temporal Fusion for Cross-Subject EEG–fNIRS Brain–Computer Interfaces

[![Python 3.11](https://img.shields.io/badge/Python-3.9%2B%20%7C%203.11.9-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![Target Journal](https://img.shields.io/badge/Target%20Journal-Medical%20Engineering%20%26%20Physics%20(MEP)-00629B.svg)](https://www.sciencedirect.com/journal/medical-engineering-and-physics)
[![Unit Tests](https://img.shields.io/badge/pytest-26%2F26%20PASSED-brightgreen.svg)](tests/)
[![Primary Dataset](https://img.shields.io/badge/Dataset-TU%20Berlin%20(29%20Subjects)-purple.svg)](https://doi.org/10.1109/TNSRE.2016.2628057)
[![Parameters](https://img.shields.io/badge/Parameters-63%2C932-orange.svg)](reproduce_benchmark.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An open-source, unified PyTorch implementation of **NVC-DelayFormer**, a compact multimodal temporal fusion architecture designed for cross-subject brain-computer interfaces (BCIs) combining electroencephalography (EEG) and functional near-infrared spectroscopy (fNIRS).

Accompanying the revised manuscript (MEP-101264.R2, release tag `v2.0-mep-r2`):  
**"Physiology-Guided Temporal Fusion for Cross-Subject EEG–fNIRS Brain–Computer Interfaces"** (*Medical Engineering & Physics*).

---

## 快速导航 / Quick Navigation

- [1. 审稿人与复现极速指南 (Quickstart for Reviewers & Researchers)](#1-审稿人与复现极速指南-quickstart-for-reviewers--researchers)
- [2. 环境配置与依赖安装 (Installation)](#2-环境配置与依赖安装-installation)
- [3. 一键复现套件与常用指令 (Reproducibility Suite CLI)](#3-一键复现套件与常用指令-reproducibility-suite-cli)
- [4. 核心模型架构与统一协议设置 (Architecture & Unified Protocol)](#4-核心模型架构与统一协议设置-architecture--unified-protocol)
- [5. 论文核心实验结果总览 (Audited Unified Tables I – VI & S3)](#5-论文核心实验结果总览-audited-unified-tables-i--vi--s3)
- [6. 全局代码质量控制与单元测试 (Quality Control & Tests)](#6-全局代码质量控制与单元测试-quality-control--tests)
- [7. 工程目录结构导航 (Repository Layout)](#7-工程目录结构导航-repository-layout)

---

## 1. 审稿人与复现极速指南 (Quickstart for Reviewers & Researchers)

### 第一步：安装依赖
```bash
pip install -r requirements.txt
pip install -e .
```

### 第二步：一键运行极速核验套件（约 10 秒）
```bash
python reproduce_benchmark.py
```

终端将自动执行并输出：
1. **环境与算力检测**：PyTorch 版本、CUDA GPU 设备检测（支持纯 CPU 自动回退）。
2. **模型参数严格审计**：确认 `NVC-DelayFormer` 可训练参数量为 **63,932**，单试次计算量为 **24.79 M MACs**。
3. **多时间窗形状与 token 掩码契约断言**：验证 `10.0s, 7.5s, 5.0s, 3.0s` 张量前向契约，确认 token 级单向注意力掩码对未来名义时间戳权重严格 `< 1e-4`（注：编码器对称卷积本身具有有限采样点前瞻，详见论文 Section III-C）。
4. **论文全表数据对齐（Tables I – VI）**：直接从 `reports/unified_*.json` 与 `reports/engineering_benchmarks.json` 读取并打印与 `manuscript/main.tex` 一致的统一单协议指标与精确整数试次 Wilcoxon $p$/BH $q$ 值。
5. **即插即用 Demo 验证**：在终端实时执行 4 批次多模态前向推理。

### 第三步：直接验证预置模型 / 从头重训单折（可选）
```bash
# 直接加载 canonical Seed-42 Sub-05 权重评测（实测 85.00%，精确对应 Table I Seed-42 参考值）
python reproduce_benchmark.py --eval-checkpoint

# 纯从头随机初始化训练 Sub-05 单折（统一 20 epochs, bs=64, lr=1.5e-3, wd=0.01, recon_w=0.1）
python reproduce_benchmark.py --train-fold 5
```

> [!NOTE]
> ### 数据完整性与离线/顺序模拟口径说明 (Data Integrity & Protocol Boundaries)
> 1. **为什么 29 位受试者的 `.pt` 文件磁盘字节数完全相等？**：
>    - TU Berlin 心算基准中所有 29 位受试者均统一裁剪为固定张量维度（`60` trials × `30` EEG × `1000` pts，`72` fNIRS × `124` pts，未压缩 `float32` 序列化），因此 `.pt` 文件字节数恒定；运行 `python reproduce_benchmark.py --verify-data` 可在 2 秒内数学验证 29 位受试者信号的生理异质性与独立性。
> 2. **因果范围边界（Token-Level Attention Mask vs. Offline Pipeline）**：
>    - 归档数据集的连续 EEG/fNIRS 已使用零相移双向滤波（`sosfiltfilt`）、整段会话光强均值 $I_0$ 归一化与傅里叶重采样；同时对称零填充卷积引入有限编码前瞻（EEG $+0.62\,\mathrm{s}$，fNIRS $+0.194\,\mathrm{s}$）。因此论文主表为**离线转导式基准（配对离线 EA）**，而 CrEA 评测严格定位为**在预切片记录上进行的顺序试次协方差适应离线模拟**（第 $k$ 步仅使用目标协方差 $\mathbf{C}_1,\dots,\mathbf{C}_k$，绝不使用未来试次 $m>k$）。
> 3. **Table I 双口径区分**：
>    - **3-Seed Grand Mean**（主基准，`77.39% ± 0.77%`）为 Seeds `42, 100, 2024` 在全部 9 个深度模型与 4 个手工确定性基线上的统一对比口径（180 试次/人）；
>    - **Seed 42**（`76.84% ± 9.54%`，`sub_05 = 85.00%`）同时作为 Tables II–IV、CrEA 模拟及延迟扫描的统一参考锚点。

---

## 2. 环境配置与依赖安装 (Installation)

- 操作系统：Windows 10/11 或 Linux (Ubuntu 20.04/22.04)
- Python：Python 3.9 ~ 3.12（经测试 3.11.9）
- PyTorch：PyTorch $\ge 2.0.0$（测试环境为 PyTorch `2.11.0+cu128` / CUDA 12.8）

```bash
git clone https://github.com/ujujuj3061831150/nvc-delayformer-bci.git
cd nvc-delayformer-bci
pip install -r requirements.txt
pip install -e .
```

---

## 3. 一键复现套件与常用指令 (Reproducibility Suite CLI)

```bash
# 快速核验与单元测试（免重训，数秒完成）
python reproduce_benchmark.py --verify-data      # 29 位受试者信号独立性校验
python reproduce_benchmark.py --verify           # 参数量(63,932)、token 掩码与多窗形状断言
python reproduce_benchmark.py --benchmark        # 打印统一协议 Tables I–VI 全部指标
python reproduce_benchmark.py --eval-checkpoint  # 验证 Sub-05 Seed-42 预置权重 (85.00%)
python reproduce_benchmark.py --profile-hardware # 实测 Table V 复杂度、MACs 与前向耗时
pytest tests/ -q                                 # 26 项自动单元测试
python tests/audit_codebase_soundness.py         # 48 项全局健全性断言审计

# 从头训练与全流程重跑（统一 20-epoch 单代码单协议口径）
python reproduce_benchmark.py --train-fold 5     # 从头训练第 5 折 (20 epochs, bs=64, GPU)
python reproduce_benchmark.py --train-ablation   # 从头重训 Table II 单折 7 组消融对照
python reproduce_benchmark.py --train-all        # 全量 29 折 LOSO 从头训练
python scripts/run_full_loso_crea_streaming.py   # 29 折顺序 CrEA 协方差适应离线模拟

# 跨任务与独立队列数据准备（干净检出仓库仅内置 MA 主基准 data/processed/，重跑跨任务脚本前先准备以下 4 套预处理输入）
python src/data/download_real_tuberlin.py && python src/data/parse_shin2017_mi.py        # TU Berlin 2017 MI -> data/processed_shin2017_mi/
python src/data/download_shin2018.py && python src/data/parse_shin2018_nback.py          # Shin 2018 30-ch n-back -> data/processed_shin2018_nback/
# 仅预处理纯 28 导去 EOG n-back 数据（不启动训练）；若直接运行 scripts/run_mep_nback_28ch_eeg_only.py 则会在预处理后继续启动训练评测
python -c "from pathlib import Path; from scripts.run_mep_nback_28ch_eeg_only import parse_28ch_nback_dataset; parse_28ch_nback_dataset(Path('data/processed_shin2018_nback_eeg28'))"
python src/data/download_buccino.py && python src/data/parse_buccino.py                  # Buccino 2016 SMR -> data/processed_buccino/

# 论文全套统一实验重跑脚本 (Route A Canonical Scripts)
python scripts/run_unified_ma_part1_table1.py               # Table I 全模型 3-Seed 基准
python scripts/run_unified_ma_part2_ablations_crea_perturb.py # Tables II-IV, CrEA, Fig. 3, Fig. S1 (MA), Fig. S2
python scripts/run_unified_cross_tasks.py                   # Table VI (28-ch/30-ch n-back, MI), Tables S1 & S3, Fig. S1 (MI)
python scripts/run_unified_profiling_and_windows.py         # Table V 11 模型耗时剖析与窗长扫描
```

---

## 4. 核心模型架构与统一协议设置 (Architecture & Unified Protocol)

`NVC-DelayFormer`（**63,932** 可训练参数）包含两路互补结构：
1. **深度跨模态延迟注意力流**：2D-EEGNet 骨干（30→16→64 通道，降采样至 25 Hz）与光学时空 Conv1D 编码器（72→32→64，10.33 Hz），由 4 头跨模态注意力耦合；施加高斯延迟先验 $P_{ij}^{(h)}$（$\tau_h \in \{3.5, 4.5, 5.5, 6.5\}\,\mathrm{s},\ \sigma_h=1.5\,\mathrm{s}$）与 token 级单向掩码 $M_{ij}=-\infty$（$\delta_{ij} < 0\,\mathrm{s}$），经时间金字塔池化（TPP）输出深层表征 $\mathbf{z}_{\mathrm{deep}}$。
2. **浅层生物物理直接流与门控融合**：提取 EEG $\theta/\alpha/\beta$ 对数功率、延迟 fNIRS 均值（$t \ge 3.5\,\mathrm{s}$）与一阶斜率共 234 维生理摘要投影至 $\mathbf{z}_{\mathrm{shallow}}$；门控层 $\mathcal{F}_g$ 结合分支表征与预测熵权重融合两路输出（注：表 III 消融显示在 20 轮统一协议下，固定等权平均 $g=0.5$ 达到 `77.01%`，与学习门控 `76.84%` 无显著差异，$p=0.9567$）。

### 统一单协议超参数（所有深度模型与全部分析共享）
- **优化器与调度**：`AdamW`，`lr = 1.5e-3`，`weight_decay = 0.01`，`20 epochs`，`batch_size = 64`，2 轮线性热身 + 余弦退火，梯度裁剪 `1.0`；29 折 LOSO 轮换 5 人验证集按验证准确率（相同准确率按最小验证损失）挑选模型权重。
- **目标与损失（Eq. 8）**：$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{joint}} + 0.2(\mathcal{L}_{\mathrm{deep}} + \mathcal{L}_{\mathrm{shallow}}) + 0.1\,\mathcal{L}_{\mathrm{recon}} + 0.08\|\mathbf{w}_{\mathrm{shallow},1}-\mathbf{w}_{\mathrm{shallow},0}\|_2^2$。
- **统计检验**：基于各被试精确整数正确试次数配对双侧 Wilcoxon 符号秩检验，并按表/族执行 Benjamini--Hochberg FDR 校正。

---

## 5. 论文核心实验结果总览 (Audited Unified Tables I – VI & S3)

全部结果均来自 `reports/` 下最新单一协议归档 JSON，并与正文 [main.tex](manuscript/main.tex) 及补充材料 [Supplementary_Material.tex](reports/Supplementary_Material.tex) 逐数对应：

### Table I: TU Berlin 心算主基准（29 人 LOSO，统一 3-Seed 口径，全球 12 重 BH-FDR）

| 模型架构 | 3-Seed Grand Mean (%) | Seed 42 (%) | Wilcoxon $p$ (3-Seed) | Global BH $q$ |
| :--- | :---: | :---: | :---: | :---: |
| **NVC-DelayFormer (Full Model)** | **77.39 ± 0.77** | **76.84 ± 9.54** | — | — |
| Standard 2D-EEGNet | 76.13 ± 0.53 | 75.69 ± 8.36 | 0.4549 | 0.4549 |
| FGANet (2022) | 73.98 ± 0.86 | 72.99 ± 9.28 | 0.0331 | 0.0362 |
| Standard-Attention | 73.91 ± 0.49 | 74.43 ± 10.52 | 0.0258 | 0.0310 |
| MBC-ATT (2025) | 73.37 ± 1.19 | 72.01 ± 10.83 | 0.0048 | 0.0064 |
| Handcrafted Multimodal RBF-SVM (det.) | 73.22 | 73.22 ± 10.62 | 0.0035 | 0.0053 |
| Handcrafted Shrinkage-LDA (det.) | 72.82 | 72.82 ± 11.47 | 5.97e-4 | 1.43e-3 |
| EFMLNet (2025) | 72.55 ± 0.32 | 72.76 ± 8.59 | 0.0023 | 0.0039 |
| Feature-Concat | 72.49 ± 0.55 | 71.95 ± 10.58 | 9.75e-4 | 1.95e-3 |
| EEG-CNN | 70.69 ± 0.23 | 70.92 ± 9.25 | 4.13e-5 | 1.24e-4 |
| Handcrafted EEG-LDA (det.) | 66.84 | 66.84 ± 12.09 | 1.38e-6 | 9.99e-6 |
| Handcrafted fNIRS-LDA (det.) | 66.67 | 66.67 ± 10.25 | 2.43e-5 | 9.71e-5 |
| fNIRS-CNN | 65.92 ± 0.75 | 65.11 ± 9.31 | 1.67e-6 | 9.99e-6 |

### Tables II & III: 双流、2×2 析因与独立组件消融（同锚 Seed 42 = 76.84%）

| 消融分组 | 变体 | Accuracy (%) | $\Delta$ (pp) | Macro F1 (%) | Wilcoxon $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Table II (流与先验)** | **Full Architecture ($P_{\mathrm{on}}, M_{\mathrm{on}}$)** | **76.84 ± 9.54** | +0.00 | **75.98** | — |
| | Without EA | 74.60 ± 9.49 | -2.24 | 73.41 | 0.0891 |
| | Latent-Only (Deep Stream) | 74.31 ± 9.76 | -2.53 | 73.92 | 0.1294 |
| | Direct-Only (Shallow Stream) | 74.25 ± 10.74 | -2.59 | 72.19 | 0.1012 |
| | Delay Prior Only ($P_{\mathrm{on}}, M_{\mathrm{off}}$) | 75.98 ± 9.66 | -0.86 | 74.98 | 0.0682 |
| | Causal Mask Only ($P_{\mathrm{off}}, M_{\mathrm{on}}$) | 75.40 ± 10.22 | -1.44 | 74.23 | 0.0318 |
| | Both Priors Off ($P_{\mathrm{off}}, M_{\mathrm{off}}$) | 75.11 ± 10.09 | -1.72 | 73.82 | 0.0440 |
| **Table III (组件剥离)** | Fixed Equal Fusion ($g=0.5$) | 77.01 ± 9.38 | +0.17 | 76.08 | 0.9567 |
| | w/o Shallow $L_2$ Margin ($\lambda_{\mathrm{margin}}=0$) | 76.61 ± 9.90 | -0.23 | 75.63 | 0.8139 |
| | w/o Entropy Input ($H \equiv 0$) | 76.55 ± 9.84 | -0.29 | 75.60 | 0.6698 |
| | w/o Aux HbO Recon ($\lambda_{\mathrm{recon}}=0$) | 76.32 ± 9.98 | -0.52 | 75.48 | 0.5879 |
| | w/o Stream DropPath ($p=0$) | 76.03 ± 9.91 | -0.80 | 74.86 | 0.2695 |
| | w/o Branch Aux CE ($\lambda_{\mathrm{aux}}=0$) | 75.57 ± 11.39 | -1.26 | 74.40 | 0.4710 |

### Table IV, CrEA 顺序适应模拟与 Table V 算力剖析

- **输入扰动（Table IV）**：Within-class EEG permutation `76.52%`（$-0.32$\,pp, $q=0.5362$）；Circular EEG shift 5.0 s `75.52%`（$-1.32$\,pp, $q=0.0354$）；Circular fNIRS shift 5.0 s `72.53%`（$-4.31$\,pp, $q=5.92\times 10^{-4}$）；Across-class EEG permutation `59.80%`（$-17.03$\,pp, $q=1.86\times 10^{-8}$）；Causal EEG low-pass ($f_c=2.54\,\mathrm{Hz}$) `56.15%`（$-20.69$\,pp, $q=9.31\times 10^{-8}$）。
- **顺序 CrEA 离线模拟**：与 Table I 同批 29 折权重上，离线 Batch EA `76.84% ± 9.54%`，Trace-Matched CrEA `72.93% ± 11.91%`（保留率 `94.9%`, trial-8 协方差误差 `29.40%`, trial-60 `3.61%`），Unscaled CrEA `73.33% ± 10.76%`（`95.4%`）。
- **硬件耗时拆解（Table V）**：单会话 Batch-1 前向推理中位数 `5.00 ms` GPU（P99 `10.53 ms`，RTX 4060 Laptop GPU）/ `5.41 ms` CPU（P99 `8.70 ms`），CPU 因果滤波 + MBLL + CrEA 白化合计 `0.62 ms`；**完整在线决策延迟由 3.0–10.0 s 观测窗主导**。窗长扫描：`10.0 s: 75.92%`（`1.22` bits/min），`7.5 s: 77.36%`（`1.83` bits/min），`5.0 s: 76.55%`（`2.57` bits/min），`3.0 s: 76.26%`（`4.19` bits/min）。

### Table VI & Supp S3: 跨范式与独立设备队列（各任务独立训练 20-epoch LOSO）

| 任务与队列 | NVC-DelayFormer | 2D-EEGNet | FGANet | EFMLNet | Shrinkage-LDA | RBF-SVM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Working Memory** (28-ch EEG, $N=26$) | **71.74 ± 13.56** | 70.73 | 71.10 | 71.31 | 70.57 | 67.52 |
| **Motor Imagery** ($N=29$, Table VIb=S1) | **69.02 ± 11.10** | 64.83 | 70.75 | 63.91 | 64.20 | 60.17 |
| **Buccino SMR** ($N=15$, Supp Table S3) | 83.20 ± 11.50 | 76.83 | — | — | 79.97 | **83.70 ± 7.72** |

---

## 6. 全局代码质量控制与单元测试 (Quality Control & Tests)

```bash
pytest tests/ -q                          # 26/26 passed
python tests/audit_codebase_soundness.py  # 48/48 soundness assertions passed
python scripts/run_global_qc_audit.py     # Global manuscript, zip & PDF QC gates
```

---

## 7. 工程目录结构导航 (Repository Layout)

```text
nvc-delayformer-bci/
├── data/
│   ├── README.md
│   └── processed/                        # TU Berlin MA 29 受试者预处理数据
├── checkpoints/
│   ├── best_nvc_delayformer_sub05.pt     # Seed-42 Sub-05 canonical 权重 (85.00%)
│   ├── unified_ma_seed42_folds.pt        # TU Berlin MA 全 29 折 Seed-42 权重
│   └── unified_mi_seed42_folds.pt        # Motor Imagery 全 29 折 Seed-42 权重
├── manuscript/                           # 论文 LaTeX 源码、矢量图与编译产物
├── reports/                              # 实验 JSON 归档、补充材料、审稿回复与核查报告
├── scripts/                              # 统一单协议实验脚本、绘图与全局 QC 审计
├── src/                                  # 核心模型、预处理、MBLL 与 train.py 训练流水线
├── temporal_fusion/                      # 独立可安装算法包 (pip install -e .)
├── tests/                                # 26 项 pytest 单元测试 + 48 项全局健全性审计
├── reproduce_benchmark.py                # 统一验证与复现 CLI
├── requirements.txt
└── LICENSE
```

---

## 8. 许可证与引用 (License & Citation)

- 代码采用 **MIT 许可证**（见 [LICENSE](LICENSE)）；衍生数据集受原始 **GNU GPL**（TU Berlin / Shin et al.）及原数据许可条款约束（见 [data/README.md](data/README.md)）。

```bibtex
@article{chen2026physiology,
  title={Physiology-Guided Temporal Fusion for Cross-Subject EEG--fNIRS Brain--Computer Interfaces},
  author={Chen, Hongjie and Duan, Fang},
  journal={Medical Engineering \& Physics},
  year={2026},
  note={Manuscript MEP-101264, Major Revision}
}
```
