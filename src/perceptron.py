# -*- coding: utf-8 -*-
"""感知机：逐样本学习的线性二分类器（场景：数字字形 0 / 1）。

思想：模型是 w·x + b，预测 score >= 0 为正类；
遇到分错的样本就沿样本方向修正一次，直到所有样本分对或跑满轮数。
本实现记录每一轮的更新次数与准确率，方便展示"逐样本学习"的过程。
"""


class Perceptron(object):

    def __init__(self, dimension):
        self.w = [0.0] * dimension
        self.b = 0.0
        self.trace = []          # 每一步的更新记录
        self.epoch_accuracy = []  # 每一轮训练集准确率

    def score(self, x):
        return sum(w * v for w, v in zip(self.w, x)) + self.b

    def predict_one(self, x):
        return 1 if self.score(x) >= 0 else 0

    def evaluate(self, rows):
        if not rows:
            return 0.0
        return sum(int(self.predict_one(row["x"]) == row["label"]) for row in rows) / len(rows)

    def fit(self, rows, epochs=20, rate=0.1, shuffle=False, seed=42):
        import random
        rng = random.Random(seed)
        order = list(rows)
        for epoch in range(epochs):
            if shuffle:
                rng.shuffle(order)
            updates = 0
            for row in order:
                prediction = self.predict_one(row["x"])
                error = row["label"] - prediction
                if error == 0:
                    continue
                self.w = [w + rate * error * v for w, v in zip(self.w, row["x"])]
                self.b += rate * error
                updates += 1
                self.trace.append({
                    "epoch": epoch + 1, "label": row["label"],
                    "predicted": prediction, "error": error,
                })
            self.epoch_accuracy.append(self.evaluate(rows))
            if updates == 0:      # 没有分错的样本 → 已经线性可分，提前停
                break
        return self

    def predict(self, rows):
        return [self.predict_one(row["x"]) for row in rows]
