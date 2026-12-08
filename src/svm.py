# -*- coding: utf-8 -*-
"""支持向量机（简化 SMO 实现）：线性核与 RBF 核（场景：同心环 / 数字字形）。

思想：在特征空间里找一个"间隔最大"的分界面；对线性不可分的数据，用核函数
把样本隐式映射到高维空间，让分界面在那里变平。
本实现用简化的 SMO：每次挑一对 alpha 更新，保持 Σα_i·y_i = 0；
教学数据规模很小（≤40 条），直接算完整 Gram 矩阵即可。
"""
import math


def kernel(x, z, kind="rbf", gamma=3.0):
    if kind == "linear":
        return sum(a * b for a, b in zip(x, z))
    if kind == "rbf":
        return math.exp(-gamma * sum((a - b) ** 2 for a, b in zip(x, z)))
    raise ValueError("未知核函数：%r" % (kind,))


class SVM(object):

    def __init__(self, kind="rbf", c=2.0, gamma=3.0, max_sweeps=200, tolerance=1e-3):
        self.kind = kind
        self.c = c
        self.gamma = gamma
        self.max_sweeps = max_sweeps
        self.tolerance = tolerance
        self.support = []      # [(点, α·y)]
        self.b = 0.0
        self.sweeps = 0

    # ------------------------------------------------------------------
    def _gram(self, x):
        return [[kernel(a, b, self.kind, self.gamma) for b in x] for a in x]

    def fit(self, x, y, verbose=False):
        """x: 特征列表；y: ±1 标签。"""
        n = len(x)
        gram = self._gram(x)
        alpha = [0.0] * n
        b = 0.0
        quiet = 0
        sweep = 0
        for sweep in range(self.max_sweeps):
            changed = 0
            for i in range(n):
                scores = [sum(a * label * k for a, label, k in zip(alpha, y, row)) + b
                          for row in gram]
                ei = scores[i] - y[i]
                violated = ((y[i] * ei < -self.tolerance and alpha[i] < self.c) or
                            (y[i] * ei > self.tolerance and alpha[i] > 0))
                if not violated:
                    continue
                options = sorted((j for j in range(n) if j != i),
                                 key=lambda j: -abs(ei - (scores[j] - y[j])))
                for j in options:
                    ej = scores[j] - y[j]
                    ai, aj = alpha[i], alpha[j]
                    if y[i] == y[j]:
                        low, high = max(0.0, ai + aj - self.c), min(self.c, ai + aj)
                    else:
                        low, high = max(0.0, aj - ai), min(self.c, self.c + aj - ai)
                    eta = gram[i][i] + gram[j][j] - 2 * gram[i][j]
                    if high - low < 1e-8 or eta < 1e-12:
                        continue
                    new_j = max(low, min(high, aj + y[j] * (ei - ej) / eta))
                    if abs(new_j - aj) < 1e-6:
                        continue
                    new_i = ai + y[i] * y[j] * (aj - new_j)
                    di, dj = new_i - ai, new_j - aj
                    bi = b - ei - y[i] * di * gram[i][i] - y[j] * dj * gram[i][j]
                    bj = b - ej - y[i] * di * gram[i][j] - y[j] * dj * gram[j][j]
                    b = bi if 0 < new_i < self.c else bj if 0 < new_j < self.c else (bi + bj) / 2
                    alpha[i], alpha[j] = new_i, new_j
                    changed += 1
                    break
            if changed == 0:
                quiet += 1
            else:
                quiet = 0
            if quiet >= 3:
                break
        self.sweeps = sweep + 1
        self.support = [(point, a * label) for point, a, label in zip(x, alpha, y) if a > 1e-6]
        self.b = b
        return self

    # ------------------------------------------------------------------
    def score(self, query):
        return self.b + sum(weight * kernel(point, query, self.kind, self.gamma)
                            for point, weight in self.support)

    def predict_one(self, query):
        return 1 if self.score(query) >= 0 else 0

    def predict(self, rows):
        return [self.predict_one(row["x"]) for row in rows]

    def evaluate(self, rows):
        if not rows:
            return 0.0
        return sum(int(self.predict_one(row["x"]) == row["label"]) for row in rows) / len(rows)
