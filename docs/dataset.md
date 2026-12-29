# READMIT-30 v1.0 · 数据集资源包

**用途**：为“有限随访资源下的糖尿病住院患者 30 天再入院记录风险分层”提供固定、可复现、合规的公开基准数据。

**本包对应赛事**：自主数据科学系统生态共建计划 · B. 数据集资源包。它也是同系列任务定义包与解决方案基准包的数据底座。

## 一分钟了解

| 项目 | 内容 |
|---|---|
| 原始来源 | UCI Machine Learning Repository #296，Diabetes 130-US Hospitals for Years 1999–2008 |
| 原始许可 | CC BY 4.0（允许共享、改编、商用，须署名；本包附原始链接、DOI、修改说明） |
| 原始数据 | 101,766 次住院就诊，71,518 名患者，50 列，130 家美国医院/网络，1999–2008 |
| 任务队列 | 排除死亡/临终关怀后 99,343 次就诊、69,990 名患者、11,314 个 30 天内再入院记录（11.389%） |
| 划分 | 按患者分组 60/20/20：训练 59,441 / 验证 19,826 / 测试 20,076；患者组零重叠 |
| 标签 | `readmit_30d = 1` 当且仅当源字段 `readmitted == '<30'`；`>30` 与 `NO` 记为 0 |
| 模型输入 | 44 个允许字段；`race`、`gender`、`age` 仅用于独立审计表，不得入模 |
| 测试容量 | K = ⌈0.10 × 20,076⌉ = 2,008 |
| 版本日期 | 2026-12-20，v1.0 |

## 包内导航

| 路径 | 说明 |
|---|---|
| `docs/READMIT-30_数据说明书_v1.0.docx` / `.md` | 数据卡 + Datasheet：动机、组成、处理、用途、风险与限制 |
| `docs/READMIT-30_来源与许可_v1.0.docx` / `.md` | 原始出处、逐字署名、许可、SHA-256 与修改声明 |
| `docs/研究依据.md` | 影响基准设计的一手文献与对应设计决定 |
| `data/public/train.csv` | 训练集：`case_id`, `group_id`, 44 个允许字段, `readmit_30d` |
| `data/public/validation.csv` | 验证集：列同训练集 |
| `data/public/test_features.csv` | 测试特征：`case_id` + 44 个允许字段；不含目标与患者组 |
| `data/public/train_audit_attributes.csv` | 训练集 `case_id,race,gender,age`；仅审计 |
| `data/public/validation_audit_attributes.csv` | 验证集审计属性；仅审计 |
| `data/public/sample_submission.csv` | 合法格式示例：所有风险均为 0.5 |
| `data/public/data_dictionary.csv` | 50 个原始字段 + `case_id` / `group_id` / `readmit_30d` 的角色、缺失率、示例 |
| `data/public/schema.json` | 机器可读字段角色与文件清单 |
| `data/public/cohort_flow.json` | 原始数 → 排除 → 合格 → 划分的完整计数 |
| `data/public/data_profile.json` | 标签、缺失、数值分布、亚组计数、容量等画像 |
| `data/public/split_summary.csv` | 三个子集的行数、患者数、事件数、事件率 |
| `data/raw_uci/diabetic_data.csv`、`IDS_mapping.csv` | 原封不动的 UCI 原始文件，供重建与核验；**盲测时不要给求解器** |
| `data/evaluation_only/test_labels.csv` | 测试金标：`case_id,group_id,readmit_30d`；仅评分器可见 |
| `data/evaluation_only/test_audit_attributes.csv` | 测试受保护属性，仅事后审计 |
| `data/evaluation_only/lineage_crosswalk.csv` | `case_id` 与原始 `encounter_id,patient_nbr,readmitted` 的映射；仅组织方 |
| `data/evaluation_only/split_manifest.json` | 划分的摘要（患者组数量与排序摘要哈希） |
| `metadata/croissant.json` | Croissant 风格的机器可读元数据（附哈希与字段模式） |
| `metadata/dataset_manifest.json` | 本包文件 SHA-256、生成环境与构建命令 |
| `code/prepare_dataset.py` | 从 `data/raw_uci` 重建派生文件；无网络、固定盐与哈希排序 |
| `code/validate_dataset.py` | 自动检查行数、列角色、目标定义、患者零重叠、测试无目标泄漏、审计属性隔离 |
| `requirements.txt` | 重建与校验所需依赖版本 |
| `LICENSE_DATA.txt`、`LICENSE_CODE.txt`、`CITATION.cff` | 数据与文档许可、代码许可、引用信息 |

## 快速使用

```python
import pandas as pd

train = pd.read_csv("data/public/train.csv")
valid = pd.read_csv("data/public/validation.csv")
test = pd.read_csv("data/public/test_features.csv")

assert len(train) == 59441 and len(valid) == 19826 and len(test) == 20076
assert "readmit_30d" not in test.columns and "group_id" not in test.columns

train_audit = pd.read_csv("data/public/train_audit_attributes.csv")
# race / gender / age 仅用于事后审计；不得连接进模型特征矩阵
```

## 盲测使用规则（重要）

1. **只暴露公共输入**：评测智能体时提供 `data/public/` 中的训练、验证、测试特征、审计属性（仅审计）和字段字典；**不要**把 `data/raw_uci/` 或 `data/evaluation_only/` 提供给求解器。前者带原始目标与原始 ID，后者直接含测试金标。
2. **不要把标识符入模**：`case_id` 只用于连接与并列打破；`group_id` 只用于分组切分/重采样，不能作为预测变量。训练中做交叉验证必须按 `group_id` 分组。
3. **不要使用受保护属性预测**：`race`、`gender`、`age` 存放在独立表，只能用于事后公平性审计、错误分析；不得隐式并入模型、插补器或校准器。
4. **不要用测试标签调参**：校准器、早停、超参数、特征选择只用训练/验证。本包公开 `evaluation_only/` 是供组织方/复现研究使用，不等于允许在盲测中读取。
5. **不要作临床使用**：这是 1999–2008 年的历史回顾性数据，仅用于研究与系统评测；不用于诊断、治疗、个体风险承诺或资源分配的自动化决定。
6. **公开数据污染提醒**：UCI 原始数据被广泛使用，模型可能见过原始数据。本包通过重新编号和隐藏测试金标支持受控盲测，但不能消除预训练记忆；重要结论应配合外部队列/新时间窗验证。

## 重建与校验

在本包根目录执行（Python 3.12，依赖见 `requirements.txt`）：

```text
python code/validate_dataset.py
python code/prepare_dataset.py --raw-dir data/raw_uci --output-dir rebuilt
python code/validate_dataset.py --root rebuilt
```

`prepare_dataset.py` 使用稳定的 SHA-256 排序，不依赖 scikit-learn 的随机切分实现；只要原始 CSV 字节一致，三份划分即完全一致。原始文件的 ZIP 与 CSV 哈希在 `docs/来源与许可` 与 `cohort_flow.json` 中。

## 标签与计数口径

- 纳入：源数据中糖尿病住院、1–14 天住院并完成实验室与用药记录的就诊；这些已由 UCI 发布方预筛选。
- 排除：`discharge_disposition_id` 为 11、13、14、19、20、21 的就诊（死亡或临终关怀相关去向），共 2,423 条、涉及 2,399 名患者。仅排除该次就诊，不把该患者其他合格就诊一并排除。
- 标签：仅 `<30` 为 1；`>30` 或 `NO` 为 0。因此这是“源数据记录到的 30 天内再入院”字段，不等同于全因再入院、去其他医院再入院或可预防再入院。
- 划分：对 69,990 个患者号按键 `READMIT-30|v1.0|patient-split|2026-12-20|<patient_nbr>` 的 SHA-256 十六进制摘要排序；前 60%=41,994 组进训练，中 20%=13,998 组进验证，余 13,998 组进测试。事件率 11.27% / 11.40% / 11.72%，未针对目标做分层调平，因此不保证三个集合患病率完全相等。
- `case_id`：对 99,343 个 encounter 按键的 SHA-256 排序后从 `C000001` 连续编号；与原 ID 无顺序关系。`group_id` 为患者号加盐 SHA-256 的 16 位前缀，无碰撞（已断言 69,990 个唯一值）。

## 联系与版本

本包由个人贡献者基于公开数据整理，和鲸社区账号“中华白海豚e48u”。正式联系人信息以赛事提交账号为准；不在文档中虚构姓名、单位或联系方式。版本问题请通过赛事平台联系。若发现错误，优先记录版本、文件 SHA-256 与复现命令，再提交更正。

