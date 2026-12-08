# -*- coding: utf-8 -*-
"""聚类算法：K-means 与 DBSCAN（场景：门店配送分区 / 同心环密度）。

* K-means：先定 k 个中心，反复"分配 → 更新均值"，直到稳定；用惯性（簇内平方和）
  画肘部图选 k。本实现支持 k-means++ 式初始化与多次重启取最优，避免局部最优。
* DBSCAN：按"半径 eps 内至少有 MinPts 个点"识别核心点，再从核心点向外扩展成簇，
  扩展不到的点标记为噪声。不需要预先指定簇数，能发现任意形状。
"""
import random


# ======================================================================
# 通用
# ======================================================================
def squared_distance(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def distance(a, b):
    return squared_distance(a, b) ** 0.5


# ======================================================================
# K-means
# ======================================================================
def _initial_centers(points, k, rng, plus_plus=True):
    if not plus_plus:
        # 等距挑 k 个点做初始中心（和参考实现一致，便于复现）
        return [list(points[i * len(points) // k]) for i in range(k)]
    # k-means++：第 1 个中心随机，之后按距离平方概率挑最"远"的点
    centers = [list(rng.choice(points))]
    while len(centers) < k:
        weights = [min(squared_distance(point, center) for center in centers)
                   for point in points]
        total = sum(weights)
        if total <= 0:
            centers.append(list(rng.choice(points)))
            continue
        threshold = rng.random() * total
        acc = 0.0
        for point, weight in zip(points, weights):
            acc += weight
            if acc >= threshold:
                centers.append(list(point))
                break
    return centers


def kmeans(points, k, steps=20, restarts=5, seed=42, plus_plus=True):
    """返回 {centers, labels, inertia, history(每次迭代的惯性)}。"""
    rng = random.Random(seed)
    best = None
    for _ in range(restarts):
        centers = _initial_centers(points, k, rng, plus_plus)
        history = []
        labels = [0] * len(points)
        for _ in range(steps):
            labels = [min(range(k), key=lambda j: squared_distance(point, centers[j]))
                      for point in points]
            for j in range(k):
                group = [point for point, label in zip(points, labels) if label == j]
                if group:  # 空簇没有均值，保留上一轮中心
                    centers[j] = [sum(values) / len(group) for values in zip(*group)]
            history.append(sum(squared_distance(point, centers[label])
                               for point, label in zip(points, labels)))
        labels = [min(range(k), key=lambda j: squared_distance(point, centers[j]))
                  for point in points]
        inertia = sum(squared_distance(point, centers[label])
                      for point, label in zip(points, labels))
        if best is None or inertia < best["inertia"]:
            best = {"centers": centers, "labels": labels, "inertia": inertia,
                    "history": history, "k": k}
    return best


# ======================================================================
# DBSCAN
# ======================================================================
def dbscan(points, eps=0.2, min_points=4):
    """返回 {labels, core, neighborhoods, n_clusters, n_noise}。"""
    neighborhoods = [
        [j for j, other in enumerate(points)
         if squared_distance(point, other) <= eps ** 2]
        for point in points
    ]
    core = [len(group) >= min_points for group in neighborhoods]
    labels = [-1] * len(points)
    cluster = 0
    for i, is_core in enumerate(core):
        if not is_core or labels[i] != -1:
            continue
        labels[i] = cluster
        queue = [i]
        for point_index in queue:
            for j in neighborhoods[point_index]:
                if labels[j] != -1:
                    continue
                labels[j] = cluster
                if core[j]:
                    queue.append(j)
        cluster += 1
    return {
        "labels": labels,
        "core": core,
        "neighborhoods": neighborhoods,
        "n_clusters": cluster,
        "n_noise": labels.count(-1),
    }
