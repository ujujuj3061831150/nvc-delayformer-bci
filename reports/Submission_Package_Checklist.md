# Medical Engineering & Physics (MEP-101264) R1 Major Revision 投稿文件包与自查清单

**目标期刊：** *Medical Engineering & Physics* (MEP), Elsevier / IPEM  
**主编信息：** Prof. Stephen Payne, DPhil (University of Oxford, UK)  
**稿件编号与状态：** `MEP-101264` — `DEC:MajRev:S` (R1 Major Revision, 返修截止 `04-Jan-2027`)  
**论文标题：** Physiology-Guided Temporal Fusion for Cross-Subject EEG–fNIRS Brain–Computer Interfaces  
**通讯作者：** 段芳 博士/讲师（Fang Duan, Ph.D., `nkfetsh@gmail.com`, ORCID: [0000-0003-0982-2206](https://orcid.org/0000-0003-0982-2206)）  
**第一作者：** 陈宏杰（Hongjie Chen, `chenhj976@gmail.com`）  
**第一单位：** 华侨大学信息科学与工程学院（College of Information Science and Engineering, Huaqiao University, Xiamen 361021, China）  
**开源代码库：** [https://github.com/ujujuj3061831150/nvc-delayformer-bci](https://github.com/ujujuj3061831150/nvc-delayformer-bci)

---

## 一、 R1 返修核心交付包 (`releases/MEP-101264_R1_Submission_Pack/`)

| 序号 | 交付文件名 | 页数 | 投稿系统对应角色 | 核心校验状态 |
| :---: | :--- | :---: | :--- | :--- |
| 1 | `1_AUTHOR_RESPONSE_Anonymous_MEP101264.pdf` | 6 页 | **Author Response (Anonymous)** | 严格匿名（零作者/单位/邮箱/ORCID/GitHub 信息），逐条回应 R1 (C1–C6) 与 R2 (C1–C6) |
| 2 | `2_REVISED_MANUSCRIPT_Clean_MEP101264.pdf` | 11 页 | **Revised Manuscript (Clean)** | 非匿名洁净定稿，Abstract 189 词，正文 Sections I–VII 4,482 词（`texcount` 全文文本 4,850 词 `<= 5,000`），9 幅图表（`<= 12`），`0 Overfull \hbox` |
| 3 | `2b_REVISED_MANUSCRIPT_TrackedChanges_MEP101264.pdf` | 14 页 | **Revised Manuscript (Tracked Changes)** | 基于 Git 基线 `mep-101264-initial-submission` 由 `latexdiff` 生成 |
| 4 | `3_SUPPLEMENTARY_MATERIAL_Clean_MEP101264.pdf` | 4 页 | **Supplementary Material (Clean)** | Sections S.I–S.V，Tables S1–S3（Table S1 69.02% 与正文 Table VIb 100% 同步），Figs. S1–S2 |
| 5 | `3b_SUPPLEMENTARY_MATERIAL_TrackedChanges_MEP101264.pdf` | 5 页 | **Supplementary Material (Tracked Changes)** | 基于 Git 基线由 `latexdiff` 生成 |
| 6 | `4_SOURCE_FILES_Clean_NonAnonymous_MEP101264.zip` | ZIP | **Source Files (Clean Non-Anonymous)** | 含 `main.tex`、`supplementary.tex`、`references.bib` 与 5 张矢量 `.pdf` 图，独立沙盒一次编译通过 |
| 7 | `5_COVER_LETTER_MEP101264.pdf` | 1 页 | **Cover Letter** | 致主编 Prof. Stephen Payne，含伦理、授权、AI 披露与一致的作者邮箱（`nkfetsh@gmail.com` / `chenhj976@gmail.com`） |

---

## 二、 统一单代码单协议 核心定稿指标核对

- **主模型定义与训练协议：** `src/models/nvc_net.py::NVCDelayFormer`（63,932 参数，$\lambda_{\mathrm{recon}}=0.1$）；全部分类模型统一 `20 epochs, batch size 64, AdamW lr=1.5e-3, weight_decay=0.01`，轮换 5 人验证集，相同离线 EA，精确整数试次双侧 Wilcoxon + BH-FDR。
- **TU Berlin Mental Arithmetic (`N=29`)：**
  - **Table I (3-Seed Grand Mean):** NVC-DelayFormer **77.39% ± 0.77%** (95% CI `[73.64, 81.15]%`, Seed 42: **76.84% ± 9.54%**)。显著优于其余 11 个对照（全局 12 重 BH $q \le 0.0362$），数值领先 `Standard 2D-EEGNet`（76.13%，$+1.26$\,pp, $p=0.4549$）。
  - **Table II (Stream & 2×2 析因，Seed 42 = 76.84%):** `Without EA` 74.60%, `Latent-Only` 74.31%, `Direct-Only` 74.25%, `Delay Prior Only` 75.98%, `Causal Mask Only` 75.40% ($p=0.0318$), `Both Priors Off` 75.11% ($-1.72$\,pp, $p=0.0440$)。
  - **Table III (独立组件隔离，Seed 42 = 76.84%):** `Fixed Equal Fusion (g=0.5)` 77.01% ($p=0.9567$), `w/o Shallow L2 Margin` 76.61%, `w/o Entropy Input` 76.55%, `w/o Aux HbO Recon` 76.32%, `w/o Stream DropPath` 76.03%, `w/o Branch Aux CE` 75.57%。
  - **Table IV (受控输入扰动):** Within-class EEG perm 76.52% ($-0.32$\,pp, $q=0.5362$), Circular EEG 5.0 s shift 75.52% ($-1.32$\,pp, $q=0.0354$), Circular fNIRS 5.0 s shift 72.53% ($-4.31$\,pp, $q=5.92\times 10^{-4}$), Across-class EEG perm 59.80% ($q=1.86\times 10^{-8}$), Causal EEG low-pass ($f_c=2.54$\,Hz) 56.15% ($q=9.31\times 10^{-8}$)。
  - **Sequential CrEA 离线模拟（同批 Seed-42 权重）：** Trace-Matched CrEA **72.93% ± 11.91%**（保留率 94.9%, trial-8 误差 29.40%），Unscaled CrEA 73.33% ± 10.76%（95.4%）。
- **Table V (11 模型单会话性能剖析与窗长扫描):** GPU 前向 5.00 ms（P99 10.53 ms）/ CPU 5.41 ms（P99 8.70 ms），CPU 因果预处理+CrEA 0.62 ms；短窗 (`10.0, 7.5, 5.0, 3.0 s`) 准确率 `75.92% / 77.36% / 76.55% / 76.26%`，ITR `1.22 / 1.83 / 2.57 / 4.19` bits/min（明确界定已排除试次间歇与提示开销）。
- **Table VI & Table S3 (独立跨范式/设备评测):**
  - `28-ch n-back` (`N=26`, CAR 前剔除 EOG): **71.74% ± 13.56%**（对比 30-ch EOG 保留组 `71.85%` 量化眼电干扰）。
  - `Motor Imagery` (`N=29`, 主文 Table VIb 与 Table S1 完全同步): **69.02% ± 11.10%**（$P_{\mathrm{off}},M_{\mathrm{off}}$ 68.62%, $p=0.7245$）。
  - `Buccino SMR` (`N=15`, Supp Table S3): **83.20% ± 11.50%** vs. `RBF-SVM` **83.70% ± 7.72%** ($q=0.9780$)。

---

## 三、 ScholarOne 提交注意事项与质量门禁

1. **作者邮箱核对：** 正文 [main.tex](file:///e:/课题4/manuscript/main.tex#L39)、补充材料 [Supplementary_Material.tex](file:///e:/课题4/reports/Supplementary_Material.tex#L40) 与投稿信 [Cover_Letter_MEP.tex](file:///e:/课题4/reports/Cover_Letter_MEP.tex#L57) 均使用 `chenhj976@gmail.com` 与 `nkfetsh@gmail.com`；ScholarOne 表单请核对完全一致。
2. **自动化测试门禁：**
   - `pytest tests/ -q` (`26/26 passed`)
   - `python tests/audit_codebase_soundness.py` (`48/48 passed`)
   - `python reproduce_benchmark.py --eval-checkpoint` & `--train-fold 5` (`85.00%`)
   - `python scripts/run_global_qc_audit.py`（所有 Gate 全绿，ZIP 沙盒编译通过）
