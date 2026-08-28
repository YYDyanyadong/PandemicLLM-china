"""
analyze_results.py — 把训练 run 的输出 CSV 转换成画图所需的全部结构化数据。

用法:
    cd PandemicLLM-claude/src/scripts
    python analyze_results.py <run输出目录或CSV路径> [--out DIR] [--plot]

输入:
    output/local/CovidLLM/<uid>-<alias>/<alias>.csv
    （每样本一行：省份、周起始日期、t1/t3 标签、pred/confidence 及
      pred_without_variant/confidence_without_variant，confidence 为五类概率 dict）

输出（默认 <输入目录>/analysis/，也可 --out 指定）:
    metrics_summary.json          全套指标（acc/ordinal mse/wmse/brier/macro_f1/
                                  balanced_acc/rps/ece + 每类 precision/recall/f1）
    confusion_matrix.csv          混淆矩阵（with/without variant 两份）
    per_class_metrics.csv         每类 precision/recall/f1
    per_week_metrics.csv          每周 acc/mse/样本数（画时间趋势图）
    per_province_metrics.csv      每省 acc/mse/样本数（画实体性能图）
    calibration.csv               10 等宽箱校准数据（画校准曲线）
    prediction_distribution.csv   预测类别分布
    --plot 时额外生成 PNG 图（需 pip install matplotlib）
"""
import os
import sys
import ast
import json
import argparse

root_path = os.path.abspath(os.path.dirname(__file__)).split('src')[0]
os.chdir(root_path)
sys.path.append(root_path + 'src')

import numpy as np
import pandas as pd

from covid_llm.metrics import (
    calc_acc, calc_mse_from_cls_labels, calc_weighted_mse_from_cls_labels,
    calc_brier_score, calc_macro_f1, calc_balanced_acc, calc_per_class_recall,
    calc_rps, calc_ece,
)

# 标签 → 序数值映射（5 类原版 / 3 类合并版，按 CSV 中实际标签自动识别）
MSE_VAL_MAP_5 = {
    'SUBSTANTIAL DECREASING': 0,
    'MODERATE DECREASING': 1,
    'STABLE': 2,
    'MODERATE INCREASING': 3,
    'SUBSTANTIAL INCREASING': 4,
}
MSE_VAL_MAP_3 = {'DECREASING': 0, 'STABLE': 1, 'INCREASING': 2}
MSE_VAL_MAP = MSE_VAL_MAP_5
CLASS_ORDER = list(MSE_VAL_MAP_5.keys())


def resolve_maps(labels):
    """按 CSV 中实际出现的标签选择映射表（5 类 / 3 类），避免 NoneType 报错。"""
    uniq = set(labels)
    if uniq <= set(MSE_VAL_MAP_3):
        return MSE_VAL_MAP_3, list(MSE_VAL_MAP_3)
    if uniq <= set(MSE_VAL_MAP_5):
        return MSE_VAL_MAP_5, list(MSE_VAL_MAP_5)
    raise ValueError(f'无法识别的标签集合: {uniq}')
VARIANTS = [('', 'with_variant'), ('_without_variant', 'without_variant')]


def parse_conf(x):
    if isinstance(x, str):
        try:
            return ast.literal_eval(x)
        except Exception:
            return {}
    return x if isinstance(x, dict) else {}


def detect_target(csv_path):
    m = os.path.basename(os.path.dirname(os.path.abspath(csv_path)))
    for t in ['t1', 't3']:
        if f'-{t}-' in m or m.startswith(f'{t}-'):
            return t
    return 't1'


def load_and_clean(csv_path, target):
    df = pd.read_csv(csv_path)
    for col in df.columns:
        if col.startswith('confidence'):
            df[col] = df[col].apply(parse_conf)
    week_col = 'Week_start' if 'Week_start' in df.columns else '周起始日期'
    prov_col = '省份' if '省份' in df.columns else 'state_name'
    assert target in df.columns, f'标签列 {target} 不在 CSV 中: {df.columns.tolist()}'
    return df, week_col, prov_col


def compute_metrics(label, pred, confidence):
    ord_label = np.vectorize(dict(MSE_VAL_MAP).get)(label)
    ord_pred = np.vectorize(dict(MSE_VAL_MAP).get)(pred)
    abs_err = np.abs(ord_label - ord_pred)
    m = {
        'acc': float(calc_acc(label, pred)),
        'mse': float(calc_mse_from_cls_labels(label, pred, MSE_VAL_MAP)),
        'wmse': float(calc_weighted_mse_from_cls_labels(label, confidence, MSE_VAL_MAP)),
        'brier': float(calc_brier_score(label, confidence, MSE_VAL_MAP)),
        'macro_f1': float(calc_macro_f1(label, pred)),
        'balanced_acc': float(calc_balanced_acc(label, pred)),
        'rps': float(calc_rps(label, confidence, MSE_VAL_MAP)),
        'ece': float(calc_ece(label, pred, confidence)),
        'ordinal_mae': float(abs_err.mean()),                      # 平均错档数
        'severe_error_rate': float((abs_err >= 2).mean()),         # 跨≥2级的严重错误率（E8）
        'n': int(len(label)),
        'per_class_recall': calc_per_class_recall(label, pred, CLASS_ORDER),
    }
    return m


def build_coverage_curve(df, target, thresholds=(0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)):
    """置信度阈值-覆盖率曲线数据（E8）：按预测类别置信度筛选，报告覆盖率与保留样本准确率。"""
    rows = []
    for sfx, vname in VARIANTS:
        pred_c, conf_c = f'pred{sfx}', f'confidence{sfx}'
        sub = df[(df[pred_c].notna()) & (df[conf_c].notna())]
        conf_p = np.array([c.get(p, np.nan) for p, c in zip(sub[pred_c], sub[conf_c])])
        correct = (sub[pred_c] == sub[target]).values
        for t in thresholds:
            kept = conf_p >= t
            rows.append({
                'variant': vname, 'threshold': t,
                'n_total': int(len(sub)), 'n_kept': int(kept.sum()),
                'coverage': float(kept.mean()),
                'accuracy': float(correct[kept].mean()) if kept.sum() > 0 else float('nan'),
            })
    return pd.DataFrame(rows)


def build_confusion(label, pred):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(label, pred, labels=CLASS_ORDER)
    return pd.DataFrame(cm, index=CLASS_ORDER, columns=CLASS_ORDER)


def build_per_class(label, pred):
    rows = []
    for cls in CLASS_ORDER:
        tp = ((pred == cls) & (label == cls)).sum()
        fp = ((pred == cls) & (label != cls)).sum()
        fn = ((label == cls) & (pred != cls)).sum()
        rows.append({
            'class': cls,
            'support': int((label == cls).sum()),
            'precision': float(tp / (tp + fp)) if (tp + fp) > 0 else float('nan'),
            'recall': float(tp / (tp + fn)) if (tp + fn) > 0 else float('nan'),
            'f1': float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else float('nan'),
        })
    return pd.DataFrame(rows)


def build_per_group(df, group_col, week_col, target):
    rows = []
    for gname, g in df.groupby(group_col):
        row = {'group': gname}
        for sfx, vname in VARIANTS:
            pred_c, conf_c = f'pred{sfx}', f'confidence{sfx}'
            sub = g[(g[pred_c].notna()) & (g[conf_c].notna())]
            if len(sub) == 0:
                continue
            row[f'n_{vname}'] = int(len(sub))
            row[f'acc_{vname}'] = float(calc_acc(sub[target].values, sub[pred_c].values))
            row[f'mse_{vname}'] = float(calc_mse_from_cls_labels(sub[target].values, sub[pred_c].values, MSE_VAL_MAP))
        if row.get(f'n_with_variant') or row.get(f'n_without_variant'):
            rows.append(row)
    return pd.DataFrame(rows)


def build_calibration(df, target, n_bins=10):
    rows = []
    for sfx, vname in VARIANTS:
        pred_c, conf_c = f'pred{sfx}', f'confidence{sfx}'
        sub = df[(df[pred_c].notna()) & (df[conf_c].notna())].copy()
        sub['conf_p'] = [c.get(p, np.nan) for p, c in zip(sub[pred_c], sub[conf_c])]
        sub['correct'] = (sub[pred_c] == sub[target]).astype(float)
        sub = sub[sub['conf_p'].notna()]
        for b in range(n_bins):
            lo, hi = b / n_bins, (b + 1) / n_bins
            in_bin = (sub['conf_p'] >= lo) & (sub['conf_p'] <= hi) if b == n_bins - 1 \
                else (sub['conf_p'] >= lo) & (sub['conf_p'] < hi)
            s = sub[in_bin]
            if len(s) == 0:
                continue
            rows.append({
                'variant': vname, 'bin': b, 'lo': lo, 'hi': hi, 'n': int(len(s)),
                'avg_confidence': float(s['conf_p'].mean()),
                'accuracy': float(s['correct'].mean()),
                'gap': float(abs(s['conf_p'].mean() - s['correct'].mean())),
            })
    return pd.DataFrame(rows)


def make_plots(df, week_col, prov_col, target, out_dir):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('[提示] 未安装 matplotlib，跳过画图。安装: pip install matplotlib')
        return

    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

    # 1. 混淆矩阵（with_variant）
    sub = df[df['pred'].notna()]
    cm = build_confusion(sub[target].values, sub['pred'].values)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm.values, cmap='Blues')
    ax.set_xticks(range(len(CLASS_ORDER)), [c.replace(' ', '\n') for c in CLASS_ORDER], fontsize=8)
    ax.set_yticks(range(len(CLASS_ORDER)), CLASS_ORDER, fontsize=8)
    for i in range(len(CLASS_ORDER)):
        for j in range(len(CLASS_ORDER)):
            ax.text(j, i, cm.values[i, j], ha='center', va='center', fontsize=9)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    ax.set_title('Confusion Matrix (test)')
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(f'{out_dir}/confusion_matrix.png', dpi=150)
    plt.close(fig)

    # 2. 校准曲线
    cal = build_calibration(df, target)
    fig, ax = plt.subplots(figsize=(6, 5))
    for vname, c in cal.groupby('variant'):
        ax.plot(c['avg_confidence'], c['accuracy'], 'o-', label=vname)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='perfect')
    ax.set_xlabel('Predicted confidence'); ax.set_ylabel('Accuracy')
    ax.set_title('Calibration curve (10 bins)')
    ax.legend(); fig.tight_layout()
    fig.savefig(f'{out_dir}/calibration_curve.png', dpi=150)
    plt.close(fig)

    # 3. 按周 acc 趋势
    pw = build_per_group(df, week_col, week_col, target)
    if len(pw):
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(pd.to_datetime(pw['group']), pw['acc_with_variant'], 'o-', label='with_variant')
        ax.plot(pd.to_datetime(pw['group']), pw['acc_without_variant'], 's--', label='without_variant')
        ax.set_xlabel('Week'); ax.set_ylabel('Accuracy')
        ax.set_title('Test accuracy per week')
        ax.legend(); fig.tight_layout()
        fig.savefig(f'{out_dir}/per_week_acc.png', dpi=150)
        plt.close(fig)

    # 4. 每省 acc 条形图
    pp = build_per_group(df, prov_col, week_col, target)
    if len(pp):
        pp = pp.sort_values('acc_with_variant')
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh(pp['group'].astype(str), pp['acc_with_variant'])
        ax.set_xlabel('Accuracy'); ax.set_title('Test accuracy per province')
        fig.tight_layout()
        fig.savefig(f'{out_dir}/per_province_acc.png', dpi=150)
        plt.close(fig)

    # 5. 置信度阈值-覆盖率曲线（E8）
    cov = build_coverage_curve(df, target)
    fig, ax = plt.subplots(figsize=(6, 5))
    for vname, c in cov.groupby('variant'):
        ax.plot(c['coverage'], c['accuracy'], 'o-', label=vname)
        for _, r in c.iterrows():
            if r['threshold'] in (0.3, 0.5, 0.7, 0.9):
                ax.annotate(f"{r['threshold']:.1f}", (r['coverage'], r['accuracy']),
                            textcoords='offset points', xytext=(6, -4), fontsize=7)
    ax.set_xlabel('Coverage (fraction of samples kept)')
    ax.set_ylabel('Accuracy on kept samples')
    ax.set_title('Confidence threshold vs coverage & accuracy')
    ax.legend(); fig.tight_layout()
    fig.savefig(f'{out_dir}/coverage_curve.png', dpi=150)
    plt.close(fig)
    print(f'已生成 PNG 图到 {out_dir}/')


def main():
    ap = argparse.ArgumentParser(description='训练 run 输出 → 画图数据')
    ap.add_argument('run_dir_or_csv', help='run 输出目录或 CSV 路径')
    ap.add_argument('--out', default=None, help='输出目录（默认 <输入目录>/analysis）')
    ap.add_argument('--plot', action='store_true', help='同时生成 PNG 图')
    ap.add_argument('--target', default=None, help='标签列 t1/t3（默认从目录名自动识别）')
    args = ap.parse_args()

    if args.run_dir_or_csv.endswith('.csv'):
        csv_path = args.run_dir_or_csv
    else:
        csvs = [os.path.join(args.run_dir_or_csv, f)
                for f in os.listdir(args.run_dir_or_csv) if f.endswith('.csv')]
        assert len(csvs) == 1, f'run 目录中应有且只有一个 CSV: {csvs}'
        csv_path = csvs[0]
    target = args.target or detect_target(csv_path)
    out_dir = args.out or os.path.join(os.path.dirname(os.path.abspath(csv_path)), 'analysis')
    os.makedirs(out_dir, exist_ok=True)

    df, week_col, prov_col = load_and_clean(csv_path, target)
    # 按实际标签自动识别 5 类 / 3 类映射（3 类：配方修复 #15 方向 B）
    global MSE_VAL_MAP, CLASS_ORDER
    MSE_VAL_MAP, CLASS_ORDER = resolve_maps(df[target].dropna().unique())
    print(f'CSV: {csv_path}\n目标: {target} | 行数: {len(df)} | 输出: {out_dir}\n')
    print(f'识别到 {len(CLASS_ORDER)} 类: {CLASS_ORDER}\n')

    summary = {'target': target, 'csv': csv_path, 'variants': {}}
    for sfx, vname in VARIANTS:
        pred_c, conf_c = f'pred{sfx}', f'confidence{sfx}'
        sub = df[(df[pred_c].notna()) & (df[conf_c].notna())]
        if len(sub) == 0:
            print(f'[警告] {vname}: 无预测样本，跳过')
            continue
        label, pred = sub[target].values, sub[pred_c].values
        conf = sub[conf_c].values
        m = compute_metrics(label, pred, conf)
        summary['variants'][vname] = m
        build_confusion(label, pred).to_csv(f'{out_dir}/confusion_matrix{sfx}.csv')
        build_per_class(label, pred).to_csv(f'{out_dir}/per_class_metrics{sfx}.csv')
        # 控制台摘要
        print(f'--- {vname} (n={m["n"]}) ---')
        for k in ['acc', 'mse', 'wmse', 'brier', 'macro_f1', 'balanced_acc', 'rps', 'ece', 'ordinal_mae', 'severe_error_rate']:
            print(f'  {k:<16} {m[k]:.4f}')
        print()

    build_per_group(df, week_col, week_col, target).to_csv(f'{out_dir}/per_week_metrics.csv', index=False)
    build_per_group(df, prov_col, week_col, target).to_csv(f'{out_dir}/per_province_metrics.csv', index=False)
    build_calibration(df, target).to_csv(f'{out_dir}/calibration.csv', index=False)
    build_coverage_curve(df, target).to_csv(f'{out_dir}/coverage_curve.csv', index=False)

    # 预测分布
    pd_rows = []
    for sfx, vname in VARIANTS:
        pred_c = f'pred{sfx}'
        vc = df[pred_c].value_counts(dropna=True)
        for cls in CLASS_ORDER:
            pd_rows.append({'variant': vname, 'class': cls, 'count': int(vc.get(cls, 0))})
    pd.DataFrame(pd_rows).to_csv(f'{out_dir}/prediction_distribution.csv', index=False)

    with open(f'{out_dir}/metrics_summary.json', 'w') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f'✅ 数据文件已写入 {out_dir}/')
    if args.plot:
        make_plots(df, week_col, prov_col, target, out_dir)


if __name__ == '__main__':
    main()
