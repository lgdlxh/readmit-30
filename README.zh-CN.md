# READMIT-30

[English](README.md) · **简体中文**

**有限随访资源下的 30 天再入院记录风险分层基准**  
`Python` · `LightGBM` · `healthcare` · `benchmark` · `calibration`

> 一句话：从 101,766 条真实糖尿病住院记录出发，构建一个按患者隔离的 30 天再入院风险分层基准（任务定义 + 数据资源 + 可复跑基线）。在每 100 名出院患者约 10 个随访名额的约束下，同时考察**排序、概率校准与固定容量决策**。

![status](https://img.shields.io/badge/version-v1.0-2f6f4e) ![tasks](https://img.shields.io/badge/task%20%2F%20data%20%2F%20baseline-A%20%2B%20B%20%2B%20C-1f6feb) ![python](https://img.shields.io/badge/Python-3.12-8957e5)

---

## 1. 任务定义

| 项目 | 内容 |
|---|---|
| 目标 | 预测一次合格住院就诊的 `readmit_30d`（源字段 `readmitted == '<30'`） |
| 决策约束 | 固定容量 Top-K：测试集 20,076 次就诊，K = ⌈10%⌉ = **2,008** |
| 主指标 | **AUPRC**；共同主要操作指标 **Recall@10%** |
| 伴随报告 | AUROC、Brier、Brier Skill Score、ECE、Precision@10%、Lift、患者簇 bootstrap 区间、亚组差异 |
| 禁用特征 | `race`、`gender`、`age` 仅作事后审计，**不得入模**；`case_id` / `group_id` 不作预测变量 |
| 隐私 / 泄漏 | 按患者分组 60/20/20、零重叠；测试集只给特征，不给目标与 `group_id` |

任务定位：评测自主数据科学系统能否先识别**死亡 / 临终关怀离院去向、同一患者多次住院、缺失值≠阴性**等陷阱，再输出校准概率与可执行的固定容量名单。不是单纯刷 AUC 的二分类题。

---

## 2. 数据

| 项目 | 内容 |
|---|---|
| 原始来源 | [UCI ML Repository #296](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) — Diabetes 130-US Hospitals for Years 1999–2008 |
| 原始许可 | CC BY 4.0，DOI `10.24432/C5230J` |
| 原始规模 | 101,766 次就诊 · 71,518 名患者 · 50 列 · 130 家美国医院 / 网络 · 1999–2008 |
| 合格队列 | 排除死亡 / 临终关怀相关离院去向 2,423 条 → **99,343 次就诊、69,990 名患者、11,314 个事件（11.389%）** |
| 划分 | 训练 59,441 · 验证 19,826 · 测试 20,076；患者组 41,994 / 13,998 / 13,998；**零重叠** |
| 测试集 | 20,076 次就诊、2,352 个事件；无目标、无患者组标识；容量 K=2,008 |
| 模型输入 | 44 个允许字段（8 个数值 + 3 个编码 + 3 个诊断代码 + 2 个检验类别 + 23 个用药 + 5 个其他） |

完整的数据卡与 Datasheet 见 [`data-card.md`](data-card.md)；官方原始文件与完整包在 [Release v1.0](https://github.com/lgdlxh/readmit-30/releases/tag/v1.0)。

---

## 3. 参考基线结果（锁定测试集）

主模型：**LightGBM + Platt 校准**（在验证集按患者分组五折从 raw / isotonic / Platt 中选出），1000 次患者簇 bootstrap。

| 模型 | AUPRC | AUROC | Brier | Brier Skill | Recall@10% | Precision@10% | TP@K |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM 主基线（Platt）** | **0.2181** | 0.6622 | 0.0992 | 0.0407 | 0.2228 | 0.2610 | **524** |
| 逻辑回归参考 | 0.2114 | 0.6440 | 0.1001 | 0.0320 | 0.2266 | 0.2654 | 533 |
| 仅既往住院次数启发式 | 0.1747 | 0.6045 | 0.1082 | −0.0465 | 0.2011 | 0.2356 | 473 |
| 常数患病率（理论参考） | 0.1172 | 0.5000 | 0.1034 | 0 | 0.1000 | 0.1172 | 约 235 |

![锁定测试集上的参考表现：AUPRC、Recall@10% 与 Brier Skill](figures/metrics_comparison.png)

主基线 95% 患者簇区间：AUPRC **0.2012–0.2376**，Recall@10% **0.2059–0.2396**，Brier Skill **0.0330–0.0497**，等频 ECE **0.0059**。

解读边界：

- 固定名单捕获 524 / 2,352 个事件，**漏报 1,828**、**误报 1,484**，阳性预测值 26.1%；它是有信号、可复现的**下限基线**，不是临床工具。
- 按行随机划分会让 35.27% 的测试就诊来自训练已见患者，AUPRC 看似 0.2351；按患者隔离才是 0.2181。这是诊断性对照，不是排行榜成绩。

![泄漏审计：按行随机划分 AUPRC 0.2351，按患者隔离 0.2181](figures/leakage_split_comparison.png)

---

## 4. 仓库结构

```text
.
├── README.md
├── data-card.md              # 数据卡 + Datasheet
├── docs/
│   ├── task-definition.md    # A 任务定义包摘要
│   ├── dataset.md            # B 数据集资源包摘要
│   ├── solution.md           # C 解决方案基准包摘要
│   └── LICENSE-DATA.txt      # 数据与文档：CC BY 4.0
├── code/                     # 可复跑基线（LightGBM / 逻辑回归 / 评估 / 泄漏审计 / 校验）
├── figures/                  # 队列流、模型对比、校准曲线、泄漏审计图
├── CITATION.cff
├── LICENSE                   # 代码：MIT
└── requirements.txt
```

**完整三件套**（含派生数据、原始 UCI 文件、测试金标、报告、全部输出）在 [Release v1.0](https://github.com/lgdlxh/readmit-30/releases/tag/v1.0)：

- `READMIT-30_A_task_definition_v1.0.zip` — 任务定义包（任务定义书、评测协议、研究依据）
- `READMIT-30_B_dataset_v1.0.zip` — 数据集资源包（派生数据、数据卡、许可、重建与校验代码）
- `READMIT-30_C_solution_baseline_v1.0.zip` — 解决方案基准包（LightGBM / 逻辑回归基线、评估、泄漏审计、报告）

---

## 5. 快速开始

```bash
git clone https://github.com/lgdlxh/readmit-30.git
cd readmit-30

# 1) 下载 Release 中的 B 包，把其中 data/ 解压到仓库根目录
#    （或按 docs/dataset.md 从 UCI 原始文件重建）
# 2) 安装依赖并一键复跑
pip install -r code/requirements.txt
python code/run_all.py
```

`run_all.py` 依次执行：训练 → 评估与 bootstrap → 泄漏审计 → 生成 Top-K 名单与 manifest → 自动校验。可单独运行：

```bash
python code/validate_outputs.py   # 预期 status: PASS, patient_overlap: 0, top_k: 2008, true_positives_at_k: 524
```

---

## 6. 限制与伦理

- 数据为 1999–2008 年美国回顾性历史记录；标签仅是 `readmitted == '<30'` 字段，不等于全因再入院或可预防再入院。
- 缺失并非随机（`weight` 96.9%、`max_glu_serum` 94.8%、`A1Cresult` 83.1%）；空值作为独立类别，不视为阴性。
- 亚组差异达 80–89 岁组全局 Top-K 召回 0.1639、90–100 岁组 0.1912，低于总体 0.2228；公平性护栏刚过 0.70，**不表示公平**。
- UCI 原始数据公开多年，模型可能见过原始数据；本基准通过重编号与隐藏测试金标支持受控盲测，但不能消除预训练记忆。
- **不用于临床诊断、治疗、保险或个体风险决定**。

---

## 7. 引用与许可

如果使用本基准，请引用 READMIT-30 与原始 UCI 数据集（见 [`CITATION.cff`](CITATION.cff)）：

> Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US hospitals for years 1999–2008*. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J

代码 MIT（[`LICENSE`](LICENSE)）；派生数据、文档与图表 CC BY 4.0（[`docs/LICENSE-DATA.txt`](docs/LICENSE-DATA.txt)）。本项目为个人贡献者在「自主数据科学系统生态共建计划」（清华大学数据库组李国良教授团队 × 和鲸社区）中的作品，不代表主办方或原始数据作者背书。

---

## 设计决策与个人贡献（中文补充）

- **按患者隔离**：同一患者可贡献多次就诊，按行随机划分会泄漏身份并抬高分数；患者级 60/20/20 是基准可信度的基础。
- **先排除死亡 / 临终关怀离院**：这些就诊不是普通随访对象；2,423 条按预注册规则排除，过程写入数据卡。
- **主指标选择 AUPRC + Recall@10%**：事件率仅 11.389%，准确率会误导；固定 K=2,008 时二者分别对应排序质量与实际决策。
- **LightGBM + Platt 校准**：验证集五折 Brier：raw 0.096823 → isotonic 0.096409 → Platt 0.096326；单调校准不改变排名，但把测试 ECE 从 0.01264 降到 0.00520，Brier Skill 从 0.0366 提高到 0.0407。
- **失败与局限**：逻辑回归的 Recall@10% 略高于主模型（0.2266 vs 0.2228，区间重叠）；isotonic 与 Platt 差异很小，只是弱偏好；80–89 岁组 Top-K 召回仅 0.1639，最低达标组比值 0.735 刚过 0.70，不代表公平。
- **个人贡献**：本项目是「自主数据科学系统生态共建计划」（清华李国良教授团队 × 和鲸）中的个人贡献者作品；任务定义、患者级划分、泄漏审计、基线 / 评估流水线与文档由我完成，所有数字可用 `code/run_all.py` 与 `code/validate_outputs.py` 复跑校验。
