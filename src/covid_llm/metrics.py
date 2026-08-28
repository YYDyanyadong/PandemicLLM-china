import numpy as np
from sklearn.metrics import mean_squared_error, f1_score, balanced_accuracy_score


def calc_acc(label, pred):
    return np.mean(label == pred) if len(label) == len(pred) else -1


def calc_mse_from_cls_labels(label, pred, val_map):
    val_map_func = np.vectorize(dict(val_map).get)
    y_true, y_pred = val_map_func(label), val_map_func(pred)
    return mean_squared_error(y_true, y_pred)

# weighted mse
def calc_weighted_mse_from_cls_labels(label, confidence, val_map):
    assert len(confidence) > 0
    val_map_func = np.vectorize(dict(val_map).get)
    labels = val_map_func(label)

    res = []
    for i, conf in enumerate(confidence):
        cur_label = labels[i]
        cur_res = 0
        for k,v in conf.items():
            
            # if no matched label, wmse is set to 16
            if np.isnan(v):
                cur_res = 16
                break
            
            k = dict(val_map).get(k)
            diff = k-cur_label
            cur_res += v*(diff**2)
            
        res.append(cur_res)
    res = np.array(res)
    return res.sum()/len(res)


# brier score
def calc_brier_score(label, confidence, val_map):
    assert len(confidence) > 0
    val_map_func = np.vectorize(dict(val_map).get)
    labels = val_map_func(label)

    res = []
    for i, conf in enumerate(confidence):
        cur_label = labels[i]
        cur_res = 0
        for k,v in conf.items():
            # if no matched label, bs is set to 5
            if np.isnan(v):
                cur_res = 5
                break
            k = dict(val_map).get(k)
            cur_res += (v-(k==cur_label))**2
        res.append(cur_res)
    res = np.array(res)
    return res.sum()/len(res)


def calc_macro_f1(label, pred):
    """Macro-F1: 五类 F1 的算术平均，对类别不均衡稳健。"""
    return f1_score(label, pred, average='macro', zero_division=0)


def calc_balanced_acc(label, pred):
    """Balanced Accuracy: 每类召回率的算术平均。"""
    return balanced_accuracy_score(label, pred)


def calc_per_class_recall(label, pred, class_names):
    """每个类别的召回率（按 class_names 顺序返回 dict）。"""
    recalls = {}
    for cls in class_names:
        tp = int(np.sum((np.asarray(pred) == cls) & (np.asarray(label) == cls)))
        fn = int(np.sum((np.asarray(label) == cls) & (np.asarray(pred) != cls)))
        recalls[cls] = tp / (tp + fn) if (tp + fn) > 0 else float('nan')
    return recalls


def calc_rps(label, confidence, val_map):
    """Ranked Probability Score: 有序五类上的累积概率平方误差，值域 [0, 1]。

    RPS = (1/(K-1)) * Σ_k (F_k - O_k)²，
    其中 F_k = 预测概率在前 k 类的累积和，O_k = 真实类别的累积 one-hot。
    与论文的序数误差口径一致（mse/wmse 同序）。
    """
    labels = np.vectorize(dict(val_map).get)(label)
    n_classes = len(val_map)
    rps_list = []
    for i, conf in enumerate(confidence):
        # 生成失败（概率为 NaN）的样本按最大可能误差 1.0 处理
        if any(np.isnan(v) for v in conf.values()):
            rps_list.append(1.0)
            continue
        probs = np.zeros(n_classes)
        for k, v in conf.items():
            probs[dict(val_map)[k]] = v
        cum_probs = np.cumsum(probs)
        cum_true = np.zeros(n_classes)
        cum_true[int(labels[i]):] = 1.0
        rps_list.append(np.sum((cum_probs - cum_true) ** 2) / (n_classes - 1))
    return float(np.mean(rps_list)) if rps_list else float('nan')


def calc_ece(label, pred, confidence, n_bins=10):
    """Expected Calibration Error: 按预测类别置信度的等宽分箱校准误差。

    对每个样本取预测类别的置信度，分 n_bins 个等宽箱，计算
    Σ (箱内样本占比 × |箱内平均置信度 - 箱内准确率|)。
    温度等后处理只允许在 val 上拟合，test 仅报告一次。
    """
    confs = []
    corrects = []
    for i, (conf, p) in enumerate(zip(confidence, pred)):
        if conf is None or p not in conf or np.isnan(conf.get(p, np.nan)):
            continue
        confs.append(conf[p])
        corrects.append(1.0 if p == label[i] else 0.0)
    confs = np.asarray(confs, dtype=float)
    corrects = np.asarray(corrects, dtype=float)
    if len(confs) == 0:
        return float('nan')
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        in_bin = (confs >= lo) & (confs <= hi) if b == n_bins - 1 else (confs >= lo) & (confs < hi)
        if in_bin.sum() == 0:
            continue
        ece += (in_bin.sum() / len(confs)) * abs(confs[in_bin].mean() - corrects[in_bin].mean())
    return float(ece)


def calc_prediction_distribution(pred, class_names):
    unique, counts = np.unique(pred, return_counts=True)
    res = {val: cnt / len(pred)
           for val, cnt in zip(unique, counts)}
    # Set non-predicted labels to 0 frequency
    for cls in class_names:
        res[cls] = res.get(cls, 0)
    return res


def calc_prediction_class_distribution(confidence):
    distribution = {}
    for rows in confidence:
        for k,v in rows.items():
            if k not in distribution.keys():
                distribution[k] = [[v]]
            else:
                distribution[k].append([v])
    return distribution
