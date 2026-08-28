"""
=============================================================================
PandemicLLM 数据预处理脚本
=============================================================================
功能：将 covid19_合并.xlsx（标量行格式）转换为 PandemicLLM 模型期望的 pickle 格式。

使用方法：
    cd data
    python preprocess_covid19.py                 # 5 分类（默认，原版行为）
    python preprocess_covid19.py --num-classes 3 # 3 分类（MOD 并入主类，配方修复 #15 方向 B）

输入：
    ../covid19_合并.xlsx   — 原始 Excel 数据，每行 = 一个省 × 一周，标量值

输出：
    covid19_processed.pkl       — 5 分类数据（默认）
    covid19_processed_3cls.pkl  — 3 分类数据（--num-classes 3）

数据结构说明：
    - 每个地区（省份）有 150 周数据
    - 使用滑动窗口将标量行 → 每行带过去 N 周序列（默认 in_weeks=3）
    - 从新增确诊人数变化率自动生成预测标签（5分类趋势 / 3分类趋势）
    - 自动生成文本 prompt（静态描述、动态趋势、变异株信息）

复现说明：
    修改下方的「🔧 配置区」参数即可适配不同预测目标或窗口大小。
    3/5 分类训练切换：数据侧用 --num-classes 生成对应 pkl，训练时 data_file 指向它。
=============================================================================
"""

import pickle
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from collections import OrderedDict
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 🔧 配置区 — 修改这里来适配不同的预测任务
# ============================================================================

# 输入/输出
INPUT_FILE  = "../covid19_合并.xlsx"
OUTPUT_FILE = "covid19_processed.pkl"

# 时序窗口：用过去多少周的数据来预测
IN_WEEKS = 3

# 预测目标：基于哪个指标做趋势预测
TARGET_METRIC = "新增确诊人数"  # 用于计算趋势的列

# 预测窗口：预测未来几周
FORECAST_HORIZONS = {
    "t1": 1,   # 1 周后
    "t3": 3,   # 3 周后
}

# 趋势分类阈值（变化率百分比）
# > +20% → SUBSTANTIAL INCREASING
# +10% ~ +20% → MODERATE INCREASING
# -10% ~ +10% → STABLE
# -20% ~ -10% → MODERATE DECREASING
# < -20% → SUBSTANTIAL DECREASING
TREND_THRESHOLDS = {
    "SUBSTANTIAL_INCREASE": 0.20,
    "MODERATE_INCREASE":    0.10,
    "STABLE":              -0.10,
    "MODERATE_DECREASE":   -0.20,
    # 低于 -0.20 → SUBSTANTIAL_DECREASE
}

# 标签体系（必须 5 分类，与原始项目一致）
LABEL_INFO = [
    {"label_type": "trend", "label_name": "Substantial Increasing",  "label_token": "SUBSTANTIAL INCREASING"},
    {"label_type": "trend", "label_name": "Moderate Increasing",     "label_token": "MODERATE INCREASING"},
    {"label_type": "trend", "label_name": "Stable",                  "label_token": "STABLE"},
    {"label_type": "trend", "label_name": "Moderate Decreasing",     "label_token": "MODERATE DECREASING"},
    {"label_type": "trend", "label_name": "Substantial Decreasing",  "label_token": "SUBSTANTIAL DECREASING"},
]

MSE_VAL_MAP = {
    "SUBSTANTIAL DECREASING": 0,
    "MODERATE DECREASING":    1,
    "STABLE":                  2,
    "MODERATE INCREASING":     3,
    "SUBSTANTIAL INCREASING":  4,
}

# 列角色定义（中文列名 → 角色）
STATIC_COLS_ZH = [
    "人口密度\n",                      # 实际列名带换行
    "年龄中位数",
    "人类发展指数（HDI）",
    "人均预期寿命",
    "人均生产总值（人均 GDP）",
    "低保人口占比",
    "总人口（单位：万）",
]

CONT_FIELD_EN_MAP = {
    "新增确诊人数":                               "new_cases",
    "新增治愈人数":                               "new_recovered",
    "新增死亡人数":                               "new_deaths",
    "防控严格程度指数\n（主要是防控政策）":          "stringency",
    "高风险地区占比":                              "high_risk_ratio",
}

DYNAMIC_COLS_ZH = [
    "新增确诊人数",
    "新增治愈人数",
    "新增死亡人数",
    "防控严格程度指数\n（主要是防控政策）",
    "当日新增接种剂次",
    "每百人新增首针 7 日平滑人数",
    "新增接种 7 日平滑剂次",
    "至少接种一剂人数",
    "完成全程接种人数",
    "加强针累计接种剂次",
    "平均气温",
    "平均湿度",
    "高风险地区占比",
]

# 用于生成文本 Prompt 的列（中文 → 英文显示名）
FEATURE_DISPLAY_NAMES = {
    "人口密度\n":                      "Population Density (per km²)",
    "年龄中位数":                       "Median Age",
    "人类发展指数（HDI）":              "Human Development Index",
    "人均预期寿命":                     "Life Expectancy",
    "人均生产总值（人均 GDP）":          "GDP per Capita",
    "低保人口占比":                     "Low-Income Population Ratio",
    "总人口（单位：万）":               "Total Population (10k)",
    "新增确诊人数":                     "New Confirmed Cases",
    "新增治愈人数":                     "New Recovered Cases",
    "新增死亡人数":                     "New Deaths",
    "防控严格程度指数\n（主要是防控政策）": "Containment Stringency Index",
    "当日新增接种剂次":                  "Daily New Vaccine Doses",
    "每百人新增首针 7 日平滑人数":        "New First Dose per 100 (7-day smooth)",
    "新增接种 7 日平滑剂次":             "New Vaccine Doses (7-day smooth)",
    "至少接种一剂人数":                  "At Least One Dose",
    "完成全程接种人数":                  "Fully Vaccinated",
    "加强针累计接种剂次":                "Booster Doses (Cumulative)",
    "平均气温":                         "Average Temperature (°C)",
    "平均湿度":                         "Average Humidity (%)",
    "高风险地区占比":                    "High-Risk Area Ratio",
}

# 数据划分方式
# "by_time": 按输入周时间切分（推荐用于时序预测；34 个省份均出现在 train/val/test 中）
# "random":  真随机划分（按 t1 标签分层，仅作敏感性分析对照）
SPLIT_MODE = "by_time"

# 时间切分边界（按输入周「周起始日期」划分，同一省份的时间段只出现在一个 split）
# 对应目标周边界:
#   t1: train 目标 ≤ 2022-01-30, val 目标 ≤ 2022-06-26
#   t3: train 目标 ≤ 2022-02-13, val 目标 ≤ 2022-07-10
TRAIN_CUTOFF = pd.Timestamp("2022-01-23")
VAL_CUTOFF   = pd.Timestamp("2022-06-19")

# random 划分比例（仅 random 模式使用；by_time 模式下也会生成真实 random 划分作为对照）
TRAIN_RATIO = 0.70   # 训练集比例
VAL_RATIO   = 0.15   # 验证集比例
# 测试集 = 1 - TRAIN_RATIO - VAL_RATIO

# 随机种子
SEED = 2024


# ============================================================================
# 以下为处理逻辑，通常不需要修改
# ============================================================================

# ---- 映射：中文列名 → 英文/规范化列名 ----
STATIC_COLS_EN = [
    "population_density",
    "median_age",
    "hdi",
    "life_expectancy",
    "gdp_per_capita",
    "low_income_ratio",
    "total_population_10k",
]

DYNAMIC_COLS_EN = [
    "new_confirmed",
    "new_recovered",
    "new_deaths",
    "stringency_index",
    "daily_new_vaccine_doses",
    "new_first_dose_per_100_smooth",
    "new_vaccine_doses_smooth",
    "at_least_one_dose",
    "fully_vaccinated",
    "booster_doses_cum",
    "avg_temperature",
    "avg_humidity",
    "high_risk_area_ratio",
]


def load_and_clean_data(input_path: str) -> pd.DataFrame:
    """Step 1: 加载 Excel，清洗列名和数据"""
    print("=" * 60)
    print("Step 1: 加载与清洗数据")
    print("=" * 60)

    df = pd.read_excel(input_path)
    print(f"  原始数据: {df.shape[0]} 行 × {df.shape[1]} 列")

    # 1a. 规范化列名（去除换行符和首尾空白）
    rename_map = {}
    for col in df.columns:
        clean = col.replace("\n", "").strip()
        if clean != col:
            rename_map[col] = clean
    df.rename(columns=rename_map, inplace=True)
    print(f"  规范化了 {len(rename_map)} 个列名")

    # 1b. 解析日期
    df["周起始日期"] = pd.to_datetime(df["周起始日期"])
    df["周结束日期"] = pd.to_datetime(df["周结束日期"])

    # 1c. 删除几乎全空的列（>95% 缺失）
    for col in df.columns:
        missing_rate = df[col].isna().mean()
        if missing_rate > 0.95:
            print(f"  删除缺失率 {missing_rate:.1%} 的列: {col}")
            df.drop(columns=[col], inplace=True)

    # 1d. 处理新增确诊中的负值（clip 到 0）
    neg_count = (df["新增确诊人数"] < 0).sum()
    if neg_count > 0:
        print(f"  修正 {neg_count} 个负值新增确诊 → 0")
        df["新增确诊人数"] = df["新增确诊人数"].clip(lower=0)

    # 1e. 创建兼容原始项目代码的列名
    df["state_name"] = df["省份"]
    df["Week_start"]  = df["周起始日期"]   # 原始代码需要此列名

    # 1f. 排序
    df = df.sort_values(["省份", "周起始日期"]).reset_index(drop=True)

    print(f"  清洗后: {df.shape[0]} 行 × {df.shape[1]} 列")
    print(f"  时间范围: {df['周起始日期'].min().date()} ~ {df['周起始日期'].max().date()}")
    print(f"  省份数: {df['省份'].nunique()}")
    return df


def build_time_series_windows(df: pd.DataFrame, in_weeks: int) -> pd.DataFrame:
    """Step 2: 对每个省份，将标量行转为带历史序列的行（滑动窗口）"""
    print("\n" + "=" * 60)
    print("Step 2: 构造时序窗口 (in_weeks={})".format(in_weeks))
    print("=" * 60)

    # 更新的静态/动态列名（规范化后）
    static_cols_clean = [c.replace("\n", "").strip() for c in STATIC_COLS_ZH]
    dynamic_cols_clean = [c.replace("\n", "").strip() for c in DYNAMIC_COLS_ZH]

    result_frames = []

    for province, group in df.groupby("省份"):
        group = group.sort_values("周起始日期").reset_index(drop=True)

        # 对每个动态列，生成历史窗口
        for col in dynamic_cols_clean:
            if col not in group.columns:
                continue
            values = group[col].values.astype(float)
            sequences = []
            for i in range(len(group)):
                start = max(0, i - in_weeks + 1)
                seq = values[start : i + 1].tolist()
                # 补齐到 in_weeks 长度（前面补 0）
                if len(seq) < in_weeks:
                    seq = [0.0] * (in_weeks - len(seq)) + seq
                sequences.append(seq)
            group[col] = sequences

        # 过滤掉前 in_weeks-1 行（历史数据不足），但保留以保留更多数据
        # 实际只去掉第一行（至少需要1周历史）
        # group = group.iloc[in_weeks - 1 :]
        result_frames.append(group)

    result = pd.concat(result_frames, ignore_index=True)
    print(f"  时序窗口构造完成: {result.shape[0]} 行")


    for zh_name, en_name in CONT_FIELD_EN_MAP.items():
        zh_clean = zh_name.replace("\n", "").strip()
        if zh_clean in result.columns:
            result[en_name] = result[zh_clean]
            print(f"  添加英文别名列: '{en_name}' (→ '{zh_clean}')")
    
    return result


def create_labels(df: pd.DataFrame, num_classes: int = 5) -> pd.DataFrame:
    """Step 3: 从新增确诊人数变化率自动生成趋势分类标签

    num_classes=5（默认）: 原版 5 分类（SUBSTANTIAL/MODERATE × INC/DEC + STABLE）
    num_classes=3: MOD 并入主类——>+10% → INCREASING，≥-10% → STABLE，<-10% → DECREASING
    """
    if num_classes not in (3, 5):
        raise ValueError(f'num_classes 必须为 3 或 5，实际为 {num_classes}')
    print("\n" + "=" * 60)
    print(f"Step 3: 生成预测标签（{num_classes} 分类）")
    print("=" * 60)

    metric_col = "新增确诊人数"  # 已规范化

    # 检查列存在
    if metric_col not in df.columns:
        raise ValueError(f"目标列 '{metric_col}' 不存在！可用列: {df.columns.tolist()}")

    for label_name, horizon in FORECAST_HORIZONS.items():
        label_values = []

        for province, group in df.groupby("省份"):
            group = group.sort_values("周起始日期")

            # 获取每周的"当前值"（取序列的最后一个值，即当前周的值）
            current_vals = group[metric_col].apply(
                lambda x: x[-1] if isinstance(x, list) else x
            ).values

            province_labels = []
            for i in range(len(group)):
                future_idx = i + horizon
                if future_idx >= len(group):
                    # 超出范围，用最后一个可用的
                    province_labels.append(None)
                    continue

                current = current_vals[i]
                future  = current_vals[future_idx]

                if current < 1:
                    current = 1  # 避免除零

                pct_change = (future - current) / current

                if num_classes == 3:
                    # 3 分类：MOD 并入主类（>+10% 一律 INCREASING，<-10% 一律 DECREASING）
                    if pct_change > 0.10:
                        lbl = "INCREASING"
                    elif pct_change >= -0.10:
                        lbl = "STABLE"
                    else:
                        lbl = "DECREASING"
                else:
                    if pct_change > 0.20:
                        lbl = "SUBSTANTIAL INCREASING"
                    elif pct_change > 0.10:
                        lbl = "MODERATE INCREASING"
                    elif pct_change >= -0.10:
                        lbl = "STABLE"
                    elif pct_change >= -0.20:
                        lbl = "MODERATE DECREASING"
                    else:
                        lbl = "SUBSTANTIAL DECREASING"

                province_labels.append(lbl)

            label_values.extend(province_labels)

        df[label_name] = label_values
        valid_count = sum(1 for v in label_values if v is not None)
        print(f"  {label_name} ({horizon}周后): {valid_count}/{len(label_values)} 个有效标签")

        # 打印标签分布
        series = pd.Series([v for v in label_values if v is not None])
        print(f"    分布: {series.value_counts().to_dict()}")

    # 删除没有标签的行
    before = len(df)
    df = df.dropna(subset=list(FORECAST_HORIZONS.keys())).reset_index(drop=True)
    print(f"  删除无标签行: {before} → {len(df)} 行")

    return df


def generate_text_prompts(df: pd.DataFrame) -> pd.DataFrame:
    """Step 4: 生成文本描述 Prompt"""
    print("\n" + "=" * 60)
    print("Step 4: 生成文本 Prompt")
    print("=" * 60)

    static_cols_clean  = [c.replace("\n", "").strip() for c in STATIC_COLS_ZH]
    dynamic_cols_clean = [c.replace("\n", "").strip() for c in DYNAMIC_COLS_ZH]

    # 4a. Static_description（每个省的固定描述，仅首次生成）
    print("  生成 Static_description...")
    static_cache = {}

    for province, group in df.groupby("省份"):
        row = group.iloc[0]
        parts = [f"Region: {province}"]

        for zh_col, en_col in zip(static_cols_clean, STATIC_COLS_EN):
            if zh_col not in row.index:
                continue
            val = row[zh_col]
            display = FEATURE_DISPLAY_NAMES.get(zh_col, zh_col)
            if isinstance(val, float):
                if val < 100:
                    parts.append(f"- {display}: {val:.2f}")
                else:
                    parts.append(f"- {display}: {val:,.0f}")
            else:
                parts.append(f"- {display}: {val}")

        static_cache[province] = "\n".join(parts)

    df["Static_description"] = df["省份"].map(static_cache)

    # 4b. dynamic_prompt（每周的动态描述）
    print("  生成 dynamic_prompt...")

    def make_dynamic_prompt(row):
        parts = []
        for zh_col, en_col in zip(dynamic_cols_clean, DYNAMIC_COLS_EN):
            if zh_col not in row.index:
                continue
            seq = row[zh_col]
            if isinstance(seq, list) and len(seq) >= 2:
                recent = seq[-1]
                prev = seq[-2] if len(seq) >= 2 else recent
                if isinstance(prev, (int, float)) and prev != 0:
                    change = (recent - prev) / abs(prev) * 100 if abs(prev) > 0.01 else 0
                else:
                    change = 0
                direction = (
                    "increasing" if change > 5 else
                    "decreasing" if change < -5 else "stable"
                )
                display = FEATURE_DISPLAY_NAMES.get(zh_col, zh_col)
                parts.append(f"- {display}: {recent:.2f} ({direction})")
        return "Current indicators:\n" + "\n".join(parts) if parts else ""

    df["dynamic_prompt"] = df.apply(make_dynamic_prompt, axis=1)

    # 4c. variant_prompt（从病毒/疫苗信息生成）
    print("  生成 variant_prompt...")

    def make_variant_prompt(row):
        parts = []
        virus_col = "2019-nCoV"
        vaccine_col = "疫苗种类"

        if virus_col in row.index and pd.notna(row.get(virus_col)):
            parts.append(f"Virus strain: {row[virus_col]}")

        if vaccine_col in row.index and pd.notna(row.get(vaccine_col)):
            val = str(row[vaccine_col])
            if val and val != "无" and val != "nan":
                # 截断过长的疫苗描述
                parts.append(f"Vaccine types available: {val[:200]}")

        return "\n".join(parts) if parts else ""

    df["variant_prompt"] = df.apply(make_variant_prompt, axis=1)

    # 4d. GPT 趋势描述（占位，这些列原本是用 ChatGPT API 生成的）
    # 这里用一个简单的替代方案
    print("  生成 trend 描述文本...")

    hospitalization_col = "新增确诊人数"  # 此项目中相当于原项目的 hospitalization 角色

    def make_trend_description(row, col=hospitalization_col):
        seq = row[col]
        if isinstance(seq, list) and len(seq) >= 2:
            vals = seq
            if all(isinstance(v, (int, float)) for v in vals):
                start_val = vals[0]
                end_val = vals[-1]
                if start_val > 0:
                    pct = (end_val - start_val) / start_val * 100
                else:
                    pct = 0 if end_val == 0 else 100

                if pct > 20:
                    trend = "rapidly increasing"
                elif pct > 10:
                    trend = "moderately increasing"
                elif pct > -10:
                    trend = "stable"
                elif pct > -20:
                    trend = "moderately decreasing"
                else:
                    trend = "rapidly decreasing"

                return (
                    f"The new confirmed cases have been {trend} over the past weeks, "
                    f"changing from {start_val:.1f} to {end_val:.1f}."
                )
        return ""

    df["hospitalization_per_100k_gpt_trend"] = df.apply(
        lambda r: make_trend_description(r, hospitalization_col), axis=1
    )
    df["reported_cases_per_100k_gpt_trend"] = df["hospitalization_per_100k_gpt_trend"]

    # 4e. Trend_prompt（简洁趋势摘要）
    def make_trend_prompt(row):
        seq = row[hospitalization_col]
        if isinstance(seq, list):
            return f"The most recent weekly new cases: {seq}"
        return ""
    df["Trend_prompt"] = df.apply(make_trend_prompt, axis=1)

    print("  文本 Prompt 生成完成")
    return df


def create_splits(df: pd.DataFrame, mode: str = "by_time") -> dict:
    """Step 5: 创建 train/val/test 划分
    - by_time: 按输入周时间切分（时间外推协议，34 个省份均出现在三个 split）
    - random:  按 t1 标签分层随机划分（敏感性分析用，与 by_time 各自独立生成）
    """
    print("\n" + "=" * 60)
    print("Step 5: 创建数据划分")
    print("=" * 60)

    n = len(df)
    indices = np.arange(n)

    # ---- by_time: 时间切分（主协议） ----
    week = df["周起始日期"]
    bt_train = np.where(week <= TRAIN_CUTOFF)[0]
    bt_val   = np.where((week > TRAIN_CUTOFF) & (week <= VAL_CUTOFF))[0]
    bt_test  = np.where(week > VAL_CUTOFF)[0]

    # ---- random: 真随机分层划分（敏感性分析） ----
    from sklearn.model_selection import train_test_split
    r_train, r_temp = train_test_split(indices, test_size=1 - TRAIN_RATIO, random_state=SEED, stratify=df["t1"])
    val_ratio_adjusted = VAL_RATIO / (1 - TRAIN_RATIO)
    r_val, r_test = train_test_split(r_temp, test_size=1 - val_ratio_adjusted, random_state=SEED, stratify=df["t1"].iloc[r_temp])

    by_time_dict = OrderedDict({"train": bt_train, "val": bt_val, "test": bt_test})
    random_dict  = OrderedDict({"train": r_train, "val": r_val, "test": r_test})

    for split_name, idxs in by_time_dict.items():
        sub = df.iloc[idxs]
        n_prov = sub["省份"].nunique() if "省份" in sub.columns else 0
        print(f"  [by_time] {split_name}: {len(idxs)} 行, {n_prov} 省, "
              f"{sub['周起始日期'].min().date()} ~ {sub['周起始日期'].max().date()}")
    for split_name, idxs in random_dict.items():
        sub = df.iloc[idxs]
        n_prov = sub["省份"].nunique() if "省份" in sub.columns else 0
        print(f"  [random]  {split_name}: {len(idxs)} 行, {n_prov} 省, "
              f"{sub['周起始日期'].min().date()} ~ {sub['周起始日期'].max().date()}")

    splits = {
        "by_time": by_time_dict,
        "random": random_dict,
    }

    print(f"  划分完成（主模式: {mode}）")
    return splits, by_time_dict if mode == "by_time" else random_dict


def build_label_info(num_classes: int = 5) -> pd.DataFrame:
    """按类别数构建标签元信息（model.py 的 cls_token_names 自动从它读取）。

    5 类：原版 LABEL_INFO；3 类：MOD 并入主类后的简化标签（训练侧零改动）。
    """
    if num_classes == 5:
        return pd.DataFrame(LABEL_INFO)
    return pd.DataFrame([
        {"label_type": "trend", "label_name": "Increasing", "label_token": "INCREASING"},
        {"label_type": "trend", "label_name": "Stable",     "label_token": "STABLE"},
        {"label_type": "trend", "label_name": "Decreasing", "label_token": "DECREASING"},
    ])


def build_mse_map(num_classes: int = 5) -> dict:
    """按类别数构建 MSE 数值映射（顺序与 label_info 一致）。"""
    if num_classes == 5:
        return dict(MSE_VAL_MAP)
    return {"DECREASING": 0, "STABLE": 1, "INCREASING": 2}


def build_label_info_and_mse_map(num_classes: int = 5):
    """Step 6: 构建标签元信息"""
    print("\n" + "=" * 60)
    print("Step 6: 构建标签元信息（{} 分类）".format(num_classes))
    print("=" * 60)

    label_info = build_label_info(num_classes)
    mse_val_map = build_mse_map(num_classes)
    print(f"  Label info:\n{label_info.to_string()}")

    print(f"\n  MSE val map: {mse_val_map}")

    return label_info, mse_val_map


def package_and_save(df, label_info, mse_val_map, splits, split_dict, output_path):
    """Step 7: 打包成 EasyDict 并保存为 pickle"""
    print("\n" + "=" * 60)
    print("Step 7: 打包保存")
    print("=" * 60)

    from easydict import EasyDict

    # 构建 splits EasyDict
    splits_ed = EasyDict(splits)

    # 所有增强版本的 splits 复用同一个（无增强数据时）
    package = EasyDict({
        "sta_dy_aug_data": df,
        "base_splits": splits_ed,
        "sta_aug_splits": splits_ed,
        "dy_aug_splits": splits_ed,
        "sta_dy_aug_splits": splits_ed,
        "label_info": label_info,
        "mse_val_map": mse_val_map,
    })

    with open(output_path, "wb") as f:
        pickle.dump(package, f, protocol=4)

    file_size_mb = Path(output_path).stat().st_size / (1024 * 1024)
    print(f"  ✅ 保存成功: {output_path} ({file_size_mb:.1f} MB)")
    print(f"  DataFrame: {df.shape[0]} 行 × {df.shape[1]} 列")
    print(f"  标签列: {[c for c in df.columns if c.startswith('t')]}")

    return package


def verify_output(output_path):
    """Step 8: 验证输出文件可以正确加载"""
    print("\n" + "=" * 60)
    print("Step 8: 验证输出文件")
    print("=" * 60)

    import pickle as pkl
    with open(output_path, "rb") as f:
        data = pkl.load(f)

    df = data.sta_dy_aug_data
    print(f"  ✅ 加载成功")
    print(f"  DataFrame: {df.shape}")

    # 检查关键列
    for col in ["state_name", "Static_description", "dynamic_prompt", "t1", "t3"]:
        if col in df.columns:
            print(f"  ✅ 列 '{col}' 存在, dtype={df[col].dtype}")
        else:
            print(f"  ⚠️  列 '{col}' 缺失")

    # 检查 splits（时间切分应满足：同省份出现在所有 split；日期区间互不重叠）
    for mode in ["by_time", "random"]:
        for split_name in ["train", "val", "test"]:
            idx = data.base_splits[mode][split_name]
            sub = df.iloc[idx]
            n_prov = sub["state_name"].nunique() if "state_name" in sub.columns else 0
            date_rng = (f"{sub['周起始日期'].min().date()} ~ {sub['周起始日期'].max().date()}"
                        if "周起始日期" in sub.columns else "N/A")
            print(f"  ✅ {mode}/{split_name}: {len(idx)} 行, {n_prov} 省, {date_rng}")

    # 检查标签
    print(f"  ✅ Label info: {data.label_info.shape[0]} classes")
    print(f"  ✅ MSE val map: {len(data.mse_val_map)} entries")

    # 检查动态列是否为 list（用实际存在的列名）
    dynamic_col = "新增确诊人数"
    sample_dynamic = df.iloc[0][dynamic_col]
    if isinstance(sample_dynamic, list):
        print(f"  ✅ 动态列 '{dynamic_col}' 存储为 list, 示例长度={len(sample_dynamic)}, 值={sample_dynamic}")
    else:
        print(f"  ⚠️  动态列不是 list! 类型={type(sample_dynamic)}, 值={sample_dynamic}")

    # 检查标签分布
    for lbl_col in ["t1", "t3"]:
        if lbl_col in df.columns:
            vc = df[lbl_col].value_counts()
            print(f"  📊 {lbl_col} 分布: {dict(vc)}")

    return data


def main():
    """主流程"""
    start_time = datetime.now()
    print("=" * 60)
    print("PandemicLLM 数据预处理")
    print(f"开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # 确保在 data/ 目录下运行
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    # ---- 参数：分类数（5 类默认；3 类 = 配方修复 #15 方向 B，MOD 并入主类）----
    parser = argparse.ArgumentParser(description="PandemicLLM 数据预处理")
    parser.add_argument('--num-classes', type=int, choices=[3, 5], default=5,
                        help='标签分类数：5（默认，原版）或 3（MOD 并入主类）')
    args = parser.parse_args()
    num_classes = args.num_classes

    input_path  = INPUT_FILE
    output_path = OUTPUT_FILE if num_classes == 5 else f"covid19_processed_{num_classes}cls.pkl"

    # ---- Step 1: 加载与清洗 ----
    df = load_and_clean_data(input_path)

    # ---- Step 2: 构造时序窗口 ----
    df = build_time_series_windows(df, IN_WEEKS)

    # ---- Step 3: 生成标签 ----
    df = create_labels(df, num_classes=num_classes)

    # ---- Step 4: 生成文本 Prompt ----
    df = generate_text_prompts(df)

    # ---- Step 5: 数据划分 ----
    splits, split_dict = create_splits(df, mode=SPLIT_MODE)

    # ---- Step 6: 标签元信息 ----
    label_info, mse_val_map = build_label_info_and_mse_map(num_classes)

    # ---- Step 7: 打包保存 ----
    package = package_and_save(df, label_info, mse_val_map, splits, split_dict, output_path)

    # ---- Step 8: 验证 ----
    verify_output(output_path)

    elapsed = (datetime.now() - start_time).total_seconds()
    print(f"\n{'=' * 60}")
    print(f"✅ 全部完成！耗时 {elapsed:.1f} 秒")
    print(f"输出文件: {output_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
