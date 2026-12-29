# READMIT-30 v1.0 · 解决方案基准包

**赛道 C：解决方案基准包**  ｜  **任务**：有限随访容量下的糖尿病住院患者 30 天再入院记录风险分层  ｜  **配套版本**：READMIT-30 任务/数据 v1.0

本包提供一套从原始表格到可执行随访名单的**完整、可复跑基线**。它不是把测试集分数调高的竞赛答案，而是给自主数据科学系统一个诚实、够用、可审计的参照：先过数据完整性门槛，再看排序、校准、固定容量决策和亚组差异。

> **最重要的数字（锁定测试集 20,076 次就诊、2,352 个事件、K=2,008）**：LightGBM + Platt 校准的 **AUPRC=0.2181**（患者簇 95% CI 0.2012–0.2376），**Recall@10%=0.2228**（0.2059–0.2396），**Brier Skill Score=0.0407**，捕获 **524 / 2,352** 个事件（随机期望约 235），精确率 0.2610、提升 2.23 倍。它距离“目标级”仍有差距，不能直接用于临床。

## 包内结构

| 路径 | 说明 |
|---|---|
| `README.md` | 本文件：导航、运行、结果与注意 |
| `docs/READMIT-30_解决方案报告_v1.0.docx` / `.md` | 正式方案文档：设计依据、实验、结果、误差、公平性与限制 |
| `docs/figures/` | 队列流、模型比较、校准曲线、泄漏审计图 |
| `code/preprocessing.py` | 共享预处理：字段角色、缺失编码、类别约束、稳定 Top-K |
| `code/train_baseline.py` | 训练 LightGBM 主基线、逻辑回归与简单启发式，写测试概率 |
| `code/evaluate.py` | AUPRC/AUROC/Brier/BSS/ECE、Top-K 决策、患者簇 bootstrap、亚组审计 |
| `code/audit_leakage.py` | 事后诊断：随机逐行划分 vs 患者分组（不用于模型选择） |
| `code/make_submission_artifacts.py` | 生成 `triage_topK.csv` 与 `run_manifest.json`（含哈希） |
| `code/validate_outputs.py` | 一键验收：行数、列角色、患者零重叠、预测范围、Top-K、指标与哈希 |
| `code/run_all.py` | 一条命令重跑训练 → 评估 → 泄漏审计 → 名单/manifest → 验收 |
| `code/requirements.txt` | 测试环境精确版本 |
| `data/` | 自包含派生数据（不含原始 UCI 与测试金标以外的无关文件）；`data/evaluation_only/` 仅评分器可见 |
| `outputs/predictions.csv` | **主交付预测**：20,076 行 `case_id,risk_score`，合法概率 |
| `outputs/triage_topK.csv` | **可执行名单**：2,008 行 `rank,case_id,risk_score` |
| `outputs/submission.csv` | 与 `predictions.csv` 相同的兼容别名 |
| `outputs/metrics.json` | 完整指标、点估计、Bootstrap 区间、比较、口径 |
| `outputs/metrics_summary.csv` | 四个参考模型的核心指标平表 |
| `outputs/bootstrap_intervals.csv` | 1000 次患者簇 bootstrap 的 95% CI |
| `outputs/calibration_bins.csv` | 主基线十分位可靠性曲线数据 |
| `outputs/subgroup_metrics.csv` | 按 race / gender / age 的组内与全局名单审计 |
| `outputs/leakage_audit.json` / `.csv` | 逐行随机划分诊断：患者重叠、总体/已知/未见患者指标 |
| `outputs/feature_importance.csv` | LightGBM 增益与分裂次数，仅预测关联，不作因果解释 |
| `outputs/training_summary.json` | 版本、参数、早停轮数、校准选择、耗时 |
| `outputs/run_manifest.json` | 复跑命令、种子、依赖、输入/输出 SHA-256 |
| `outputs/model_lgbm.joblib` | 仅存 LightGBM 分类器（原生类别列）；重训更推荐 |
| `outputs/model_selection.csv` | 仅在验证集比较的 11 个 LightGBM 配置；含所选目标配置 |
| `outputs/experiment_log.md` | 实验选择记录与解释 |

## 一条命令复现

环境：Python 3.12.14、pandas 3.0.1、NumPy 2.3.5、SciPy 1.18.1、scikit-learn 1.10.0、LightGBM 4.7.0、joblib 1.6.0（另需 python-docx 仅重新生成文档）。可在 CPU 上离线完成，不需要 GPU。

```text
cd READMIT-30_solution_v1.0
python -m pip install -r code/requirements.txt
python code/run_all.py
```

`run_all.py` 的默认输出仍在 `outputs/`。若只想再次核验现有交付，执行 `python code/validate_outputs.py`；预期打印 `"status": "PASS"`、`patient_overlap: 0`、`top_k: 2008`、`true_positives_at_k: 524`。重训时间因机器而异；本机参考环境训练总耗时约 10 秒、4 线程，完整评估/审计/校验约 1 分钟内。

**盲测边界**：若把本方案当作智能体提交，请只暴露 `data/` 中训练、验证、测试特征、审计属性（仅审计）与字段字典，**不要给求解器** `data/evaluation_only/` 或原始带标签 CSV。主训练脚本 `train_baseline.py` 不读取任何测试标签；`evaluate.py` 和 `audit_leakage.py` 是评测/诊断阶段代码。`run_all.py` 先训练、再评分，复现实验时允许本地金标用于验收，但不得据此回头改模型。

## 方法摘要

1. **队列**：原始 101,766 次就诊；按离院去向排除死亡/临终关怀 2,423 条；得 99,343 次合格就诊、69,990 名患者、11,314 个 `<30` 事件（11.389%）。
2. **划分**：固定盐的 SHA-256 排序后按患者组 60/20/20；训练 59,441、验证 19,826、测试 20,076；三组患者零重叠；测试无 `group_id` 或目标。
3. **字段**：44 个允许字段；`race`、`gender`、`age` 独立存为审计属性不入模；原始 ID 与 `case_id/group_id` 不入模；合格队列中常数列 `examide`、`citoglipton` 丢弃；基线实际用 42 个字段。
4. **主模型**：LightGBM 二分类，原生类别处理 + 空值独立类别；训练集内部再留 15% 患者组做 early stopping（最多 120 轮耐心、指标 average precision），选得 69 轮；再用全训练集重拟合。`learning_rate=0.02,num_leaves=63,min_child_samples=50,subsample=0.8,colsample_bytree=0.7,reg_lambda=3.0`，随机种子 20261220，4 线程。超参数从 11 个验证集候选中选出，测试标签未参与。
5. **校准**：在验证集按患者分组五折比较 raw、isotonic、Platt，以 Brier 选择 Platt；验证折叠 Brier：raw 0.096823、isotonic 0.096409、Platt 0.096326；随后在完整验证集拟合 Platt。测试不参与校准选择。
6. **决策**：测试风险降序、同分按 `case_id` 升序取 K=2,008；由评分器独立复算 Top-K。
7. **不确定性**：1000 次患者簇 bootstrap（整组 `group_id` 有放回重抽，重复内重算 K）；报告 AUPRC、AUROC、Brier、BSS、Recall/Precision@10% 的 95% 百分位区间。

## 锁定测试集结果

| 模型 | AUPRC | AUROC | Brier | Brier Skill | Recall@10% | Precision@10% | Lift@10% | TP@K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM 主基线（Platt） | 0.2181 | 0.6622 | 0.0992 | 0.0407 | 0.2228 | 0.2610 | 2.23 | 524 |
| 逻辑回归参考 | 0.2114 | 0.6440 | 0.1001 | 0.0320 | 0.2266 | 0.2654 | 2.27 | 533 |
| 仅既往住院次数启发式 | 0.1747 | 0.6045 | 0.1082 | −0.0465 | 0.2011 | 0.2356 | 2.01 | 473 |
| 常数患病率（理论参考） | 0.1172 | 0.5000 | 0.1034 | 0 | 0.1000 | 0.1172 | 1.00 | 约 235 |

常数患病率行是测试患病率的理论/随机期望（实际固定并列打破时 TP=233、Recall=0.0991），只用于直觉参照，不是候选模型。

主基线的 95% 患者簇区间：AUPRC 0.2012–0.2376、AUROC 0.6500–0.6756、Brier 0.0955–0.1027、BSS 0.0330–0.0497、Recall@10% 0.2059–0.2396、Precision@10% 0.2374–0.2846。

**解读不能越界**：LightGBM 的 AUPRC/AUROC/Brier 优于逻辑回归，但逻辑回归的固定容量 Recall@10% 略高（0.2266 vs 0.2228，区间高度重叠）。我们把 AUPRC 设为主指标、Recall@10% 设为共同主要操作指标，而不是只挑对主模型有利的数。即使最好的 10% 名单也漏掉 1,828/2,352 个事件，阳性预测值仅 26.1%，因此本基线是研究起点，不是可部署临床工具。

## 关键审计发现

- **按患者隔离**：主划分三组患者零重叠。随机逐行对照中，35.27% 的随机测试就诊来自随机训练已见患者，AUPRC 为 0.2351（vs 分组基准 0.2181），Recall@10% 为 0.2482（vs 0.2228）；在已见患者子集，平均预测风险 0.144 vs 实际 0.213。两组测试不同，差异是描述性而非因果，但说明按行随机切分可能同时高估总体排序并扭曲概率校准。
- **概率校准**：主基线等宽/等频 ECE 为 0.00520/0.00588，优于 raw LightGBM 的 0.01264/0.01585；BSS 从 0.0366 提升至 0.0407。Platt 校准明显改善概率质量，但判别排序（AUPRC/AUROC/Top-K）不变，这符合“单调校准不改变排名”的预期。
- **亚组差异**：80–89 岁组全局 Top-K 召回 0.1639、90–100 岁组 0.1912，低于总体 0.2228；30–39 岁组 0.3605 但样本较小。缺失种族召回 0.1220、Other 组 0.0870（样本量小）。按任务设定的“≥500 样本且 ≥50 事件”护栏，最低达标组为 80–89 岁，比值 0.735，刚过 0.70 门槛，**不表示公平**。
- **缺失与常量**：`weight` 缺失 96.9%、`max_glu_serum` 94.8%、`A1Cresult` 83.1%；把空值视为独立类别，而非正常/阴性。`examide`、`citoglipton` 在合格队列为常量，主模型丢弃；逻辑回归 one-hot 后 894 维。

## 文件校验与注意事项

`outputs/run_manifest.json` 记录关键输入/输出 SHA-256；`validate_outputs.py` 逐项核对 12 个输出。交付时建议先运行验收。Python 3.12、LightGBM 4.7.0 与 scikit-learn 1.10.0 为实际测试环境；其他版本可能需要调整弃用参数。文档图表的数据均取自本包结果与数据资源包，原始数值见 `outputs/metrics.json` 等文件。

完整方法论证、亚组表、错误分析、局限与参考文献见 `docs/READMIT-30_解决方案报告_v1.0.docx`。
