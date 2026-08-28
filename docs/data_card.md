# PandemicLLM-claude 数据卡（Data Card）

> 版本：2026-08-14 ｜ 覆盖对象：`covid19_合并.xlsx` → `data/covid19_processed.pkl` 的标签、划分与评估协议。
> 本文档用于论文方法章节与可复现性声明，所有数字由 `data/preprocess_covid19.py` 直接产出。

## 1. 数据概览

| 项目 | 值 |
|---|---|
| 原始文件 | `covid19_合并.xlsx`（5,100 行 × 36 列） |
| 实体 | 34 个省级行政区（中国大陆 + 港澳台） |
| 时间粒度 | 周（每省 150 周，2020-01-26 ~ 2022-12-04） |
| 预处理后样本 | 4,998 行（删除 t1/t3 标签缺失的末尾周） |
| 时序窗口 | lookback `in_weeks=3`（不足 3 周前补 0） |
| 目标 | 新增确诊人数（new confirmed cases）的未来趋势五分类 |

## 2. 划分协议（by_time 主协议）

按输入周「周起始日期」切分，34 个省份均出现在 train/val/test 中，时间区间互不重叠：

| split | 样本数 | 输入周范围 | 对应目标周边界（t1 / t3） |
|---|---|---|---|
| train | 3,570 | 2020-01-26 ~ 2022-01-23 | t1 ≤ 2022-01-30 / t3 ≤ 2022-02-13 |
| val | 714 | 2022-01-30 ~ 2022-06-19 | t1 ≤ 2022-06-26 / t3 ≤ 2022-07-10 |
| test | 714 | 2022-06-26 ~ 2022-11-13 | 之后 |

- 目标周边界与 dataset_717 协议一致（train/val 目标截止 2022-01-30 与 2022-06-26，t3 顺延 2 周）。
- `random` 划分为按 t1 分层随机划分（3,498/749/751），仅作敏感性分析。
- 无数据增强（base/sta/dy/sta_dy 划分一致）；结论仅声明**时间泛化**，不声明实体外推。

## 3. 标签定义与阈值来源

**定义**：对每个省份每周，`变化率 = (未来周新增确诊 − 当前周新增确诊) / max(当前周, 1)`，按未来 1 周（t1）与 3 周（t3）分别生成五类趋势标签：

| 变化率 | 类别 |
|---|---|
| > +20% | SUBSTANTIAL INCREASING |
| +10% ~ +20% | MODERATE INCREASING |
| −10% ~ +10% | STABLE |
| −20% ~ −10% | MODERATE DECREASING |
| < −20% | SUBSTANTIAL DECREASING |

**阈值来源（可引用）**：
1. Du, H., Zhao, Y., Zhao, J. et al. *Advancing real-time infectious disease forecasting using large language models*. **Nature Computational Science 5, 467–480 (2025)**. DOI: 10.1038/s43588-025-00798-6 —— 论文将趋势定义为住院率周变化的分箱：>20% / 10–20% / ±10% / −10~−20% / <−20%。
2. 官方代码库 `configs/data/covid.yaml` 的 `with_explain` prompt 逐字复述同一 bin 定义。

**采用理由**（方法章节可写）：
- **变量隔离**：本研究仅更换数据与基础模型，标签定义为控制变量，与原论文保持完全一致。
- **跨数据集可比**：同一 bin 语义下，中国数据结果可与原美国 50 州结果直接对照。
- **失衡是数据性质而非阈值缺陷**：同样的 ±10/±20 阈值在美国住院率数据上五类占比 15–29%（实测官方 `processed_v5_4.pkl`），在中国确诊数上失衡源于中国序列的"零主导 + 尖峰式"形态（42% 的周间变化 ≤ −100%）。为平衡类别而事后调阈值有选择结果的嫌疑，故保持原定义、如实报告失衡，并以阈值敏感性分析补充（见 §6）。

## 4. 标签分布

**中国数据（本数据集，±10/±20 相对变化）**：

| 类别 | t1（占比） | t3（占比） |
|---|---|---|
| SUBSTANTIAL DECREASING | 3,116（62.3%） | 3,045（60.9%） |
| SUBSTANTIAL INCREASING | 1,201（24.0%） | 1,449（29.0%） |
| STABLE | 492（9.8%） | 389（7.8%） |
| MODERATE DECREASING | 108（2.2%） | 70（1.4%） |
| MODERATE INCREASING | 81（1.6%） | 45（0.9%） |

**对照：原论文美国数据（官方 `processed_v5_4.pkl`，同阈值）**：t1 五类占比 15.2% ~ 28.6%，基本均衡 → 说明阈值本身合理，失衡为数据形态差异。

## 5. 评估协议

- 训练期间**只用 val** 评估与选模（默认 `val_mse`，即序数 MSE）；每 `eval_freq` 步评估一次。
- `save_model=True` 时，val 最优步保存 `final_model` checkpoint，训练结束后恢复之。
- **test 在训练结束后只评估一次**（含 variant / without_variant 两版），预测写入 `output/local/CovidLLM/<uid>/<alias>.csv`。
- 指标集：Accuracy、Ordinal MSE、Weighted MSE、Brier Score、**Macro-F1、Balanced Accuracy、每类召回、RPS（Ranked Probability Score）、ECE（10 等宽置信箱）**。
- 多种子：正式实验建议 ≥3 seeds，报告 mean ± SD。

## 6. 已知限制与计划中的敏感性分析

1. **标签失衡**：±10/±20 在零主导数据上产生 62% 的 SUBSTANTIAL DECREASING 多数类；已通过 Macro-F1 / Balanced Accuracy / 每类召回 / RPS 缓解评估偏差。
2. **阈值敏感性**（附录计划）：a) ±5/±15 相对变化；b) 每 10 万人率绝对周变化 ±0.005/±0.02（dataset_717 协议口径，实测 STABLE ≈ 93%）。
3. **绝对人数 vs 每 10 万人率**：当前目标用原始确诊人数，相对变化率对省份人口规模不敏感（比值不变），但绝对变化口径的对照需要 per-100k 归一化（人口列：`总人口（单位：万）`）。
4. **时间泛化声明**：34 省出现在所有 split，只能声称时间外推，不能声称未见过实体的泛化。
