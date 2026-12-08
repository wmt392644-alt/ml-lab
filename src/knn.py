# -*- coding: utf-8 -*-
"""K 近邻（KNN）：分类场景为手写数字字形（0 / 1 两类）。

思想：不训练参数，预测时找距离最近的 k 个训练样本，让它们"投票"。
实现要点：
* 平方欧氏距离与欧氏距离排序一致，可以不开方，省一点计算；
* k 必须是奇数之外还可能有票数相同的情况，这里按"最近邻先出现者优先"打破平局；
* 额外实现距离加权投票（权重 1/(d+ε)），作为对照。
"""
from collections import Counter


def squared_distance(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def nearest_neighbors(train_rows, query, k):
    """返回按距离升序的 k 个 (距离, 训练样本)。"""
    distances = [(squared_distance(row["x"], query), row) for row in train_rows]
    distances.sort(key=lambda item: item[0])
    return distances[:k]


def predict(train_rows, query, k=3, weighted=False):
    """KNN 预测：投票（可选距离加权），返回 (类别, 邻居列表)。"""
    neighbors = nearest_neighbors(train_rows, query, k)
    if not neighbors:
        raise ValueError("训练集为空")
    if weighted:
        votes = {}
        for distance, row in neighbors:
            weight = 1.0 / (distance + 1e-9)
            votes[row["label"]] = votes.get(row["label"], 0.0) + weight
        label = max(sorted(votes), key=votes.get)
    else:
        counts = Counter(row["label"] for _, row in neighbors)
        # 票数相同时取"最近邻里先出现"的类别，保证结果可复现
        label = max((row["label"] for _, row in neighbors), key=counts.get)
    return label, neighbors


def accuracy(train_rows, test_rows, k=3, weighted=False):
    if not test_rows:
        return 0.0
    hits = 0
    for row in test_rows:
        label, _ = predict(train_rows, row["x"], k=k, weighted=weighted)
        hits += int(label == row["label"])
    return hits / len(test_rows)
