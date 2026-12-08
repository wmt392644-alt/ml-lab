# -*- coding: utf-8 -*-
"""线性回归：梯度下降与闭式解两种训练方式（场景：二手房价格估计）。

模型：ŷ = w·x + b，损失函数 J(w,b) = (1/2n)Σ(ŷ_i - y_i)²。
* 梯度下降：每次沿梯度反方向更新，记录损失曲线，方便观察学习率的影响；
* 闭式解：对标准化后的单特征数据，用最小二乘公式直接算出 w、b，作为"标准答案"。
"""
import math


class LinearRegression(object):

    def __init__(self):
        self.w = 0.0
        self.b = 0.0
        self.history = []      # 每一步的损失（用于画学习曲线）

    # ------------------------------------------------------------------
    # 梯度下降
    # ------------------------------------------------------------------
    def fit_gradient_descent(self, xs, ys, rate=0.1, steps=200):
        n = len(xs)
        ws = [0.0] * len(xs[0]) if xs and isinstance(xs[0], (list, tuple)) else None
        self.history = []
        if ws is None:  # 单特征（本实验的场景）
            for _ in range(steps):
                errors = [self.w * x + self.b - y for x, y in zip(xs, ys)]
                dw = sum(error * x for error, x in zip(errors, xs)) / n
                db = sum(errors) / n
                self.w -= rate * dw
                self.b -= rate * db
                self.history.append(self.loss(xs, ys))
            return self
        # 多特征版本（保留给扩展实验）
        for _ in range(steps):
            errors = [sum(w * v for w, v in zip(ws, x)) + self.b - y for x, y in zip(xs, ys)]
            for j in range(len(ws)):
                ws[j] -= rate * sum(error * x[j] for error, x in zip(errors, xs)) / n
            self.b -= rate * sum(errors) / n
            self.history.append(self.loss(xs, ys))
        self.w = ws
        return self

    # ------------------------------------------------------------------
    # 闭式解（单特征最小二乘）
    # ------------------------------------------------------------------
    def fit_closed_form(self, xs, ys):
        n = len(xs)
        mean_x = sum(xs) / n
        mean_y = sum(ys) / n
        sxx = sum((x - mean_x) ** 2 for x in xs)
        sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
        self.w = sxy / sxx if sxx else 0.0
        self.b = mean_y - self.w * mean_x
        self.history = []
        return self

    # ------------------------------------------------------------------
    # 预测与损失
    # ------------------------------------------------------------------
    def predict_one(self, x):
        if isinstance(x, (list, tuple)):
            return sum(w * v for w, v in zip(self.w, x)) + self.b
        return self.w * x + self.b

    def predict(self, xs):
        return [self.predict_one(x) for x in xs]

    def loss(self, xs, ys):
        """返回 (1/2n)Σ(ŷ-y)²。"""
        n = len(xs)
        if not n:
            return 0.0
        return sum((self.predict_one(x) - y) ** 2 for x, y in zip(xs, ys)) / (2 * n)
