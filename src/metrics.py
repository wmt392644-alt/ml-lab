# -*- coding: utf-8 -*-
"""评价指标：分类（准确率 / 混淆矩阵 / P-R-F1）、回归（MSE / RMSE / R²）、聚类（惯性）。

所有函数都用 Python 标准库实现，输入是普通列表，方便在不同算法之间复用。
"""


# ======================================================================
# 分类
# ======================================================================
def accuracy(gold, predicted):
    return sum(1 for a, b in zip(gold, predicted) if a == b) / len(gold)


def confusion_matrix(gold, predicted, labels):
    matrix = [[0] * len(labels) for _ in labels]
    index = {label: i for i, label in enumerate(labels)}
    for actual, guess in zip(gold, predicted):
        matrix[index[actual]][index[guess]] += 1
    return matrix


def per_class_metrics(matrix, labels):
    out = {}
    n = len(labels)
    for i, label in enumerate(labels):
        tp = matrix[i][i]
        predicted_positive = sum(matrix[r][i] for r in range(n))
        actual_positive = sum(matrix[i])
        precision = tp / predicted_positive if predicted_positive else 0.0
        recall = tp / actual_positive if actual_positive else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        out[label] = {"precision": precision, "recall": recall, "f1": f1,
                      "support": actual_positive}
    return out


def leave_one_out(rows, predict_fn):
    """留一交叉验证：每次留一条当测试，其余训练；返回准确率与逐条预测。

    小样本教学数据用 LOO 比单次留出集更稳，参数扫描时尤其重要。
    """
    correct = 0
    predictions = []
    for i, row in enumerate(rows):
        rest = rows[:i] + rows[i + 1:]
        guess = predict_fn(rest, row)
        predictions.append(guess)
        correct += int(guess == row["label"])
    return {"accuracy": correct / len(rows), "predictions": predictions}


# ======================================================================
# 回归
# ======================================================================
def regression_metrics(actual, predicted):
    n = len(actual)
    errors = [(a - p) ** 2 for a, p in zip(actual, predicted)]
    mean_actual = sum(actual) / n
    baseline = sum((a - mean_actual) ** 2 for a in actual)
    mse = sum(errors) / n
    return {
        "mse": mse,
        "rmse": mse ** 0.5,
        "r2": 1 - sum(errors) / baseline if baseline else None,
        "max_abs_error": max(abs(a - p) for a, p in zip(actual, predicted)),
        "residuals": [a - p for a, p in zip(actual, predicted)],
    }


# ======================================================================
# 聚类
# ======================================================================
def squared_distance(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def inertia(points, labels, centers):
    """簇内平方和：越小说明簇越紧。"""
    return sum(squared_distance(point, centers[label])
               for point, label in zip(points, labels))


def cluster_sizes(labels):
    """每个簇的样本数（噪声点用 -1 表示，单独统计）。"""
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return counts


# ======================================================================
# 交叉验证（小样本教学数据用）
# ======================================================================
def stratified_folds(rows, k=5, seed=42):
    """分层 K 折：每个折里的类别比例尽量和整体一致。

    为什么需要：本章教学数据是按类别排好序存放的，直接切 train/test
    会让测试集只含部分类别、且训练集内部顺序有偏；分层打乱后再切折，
    参数比较才不会被"数据顺序"这个无关变量影响。
    """
    import random
    rng = random.Random(seed)
    groups = {}
    for row in rows:
        groups.setdefault(row["label"], []).append(row)
    for items in groups.values():
        rng.shuffle(items)
    folds = [[] for _ in range(k)]
    for items in groups.values():
        for index, row in enumerate(items):
            folds[index % k].append(row)
    result = []
    for i in range(k):
        test = folds[i]
        train = [row for j, fold in enumerate(folds) if j != i for row in fold]
        result.append((train, test))
    return result


def cross_validate(rows, fit_predict, k=5, seed=42):
    """K 折交叉验证：fit_predict(训练集, 待测样本) -> 预测标签。"""
    correct = 0
    total = 0
    predictions = []
    for train, test in stratified_folds(rows, k=k, seed=seed):
        for row in test:
            guess = fit_predict(train, row)
            predictions.append(guess)
            correct += int(guess == row["label"])
            total += 1
    return {"accuracy": correct / total, "predictions": predictions, "k": k}