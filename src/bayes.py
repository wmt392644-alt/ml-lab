# -*- coding: utf-8 -*-
"""多项式朴素贝叶斯：影评情感分类（生成式模型）。

思想：用贝叶斯公式反向计算 P(情感 | 词)，假设"给定情感时各个词条件独立"
（朴素假设）。似然用词频（多项式模型），并用拉普拉斯平滑 alpha 处理
训练集里没出现的词。

实现两个细节：
* 所有概率取对数再相加，避免大量小概率连乘下溢；
* 归一化时先减去最大值，防止 exp 溢出。
"""
import math
from collections import Counter


class MultinomialNB(object):

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.class_prior = {}
        self.word_log_prob = {}
        self.vocabulary = []

    def fit(self, rows, vocabulary):
        self.vocabulary = list(vocabulary)
        class_counts = Counter(row["label"] for row in rows)
        for label in class_counts:
            word_counts = Counter()
            for row in rows:
                if row["label"] != label:
                    continue
                word_counts.update(row["words"])
            total_words = sum(word_counts.values())
            denominator = total_words + self.alpha * len(self.vocabulary)
            self.word_log_prob[label] = {
                word: math.log((word_counts[word] + self.alpha) / denominator)
                for word in self.vocabulary
            }
            self.class_prior[label] = class_counts[label] / len(rows)
        return self

    # ------------------------------------------------------------------
    def score(self, words):
        """返回每个类别的对数后验（未归一化）。"""
        scores = {}
        for label, prior in self.class_prior.items():
            total = math.log(prior)
            terms = self.word_log_prob[label]
            for word, count in words.items():
                total += count * terms.get(word, 0.0)
            scores[label] = total
        return scores

    def predict_proba(self, words):
        scores = self.score(words)
        high = max(scores.values())
        weights = {label: math.exp(value - high) for label, value in scores.items()}
        total = sum(weights.values())
        return {label: value / total for label, value in weights.items()}

    def predict_one(self, row):
        scores = self.score(row["words"])
        return max(sorted(scores), key=scores.get)

    def predict(self, rows):
        return [self.predict_one(row) for row in rows]

    def evaluate(self, rows):
        if not rows:
            return 0.0
        return sum(int(self.predict_one(row) == row["label"]) for row in rows) / len(rows)

    # ------------------------------------------------------------------
    def top_words(self, label, other, n=8):
        """对类别 label 而言最有区分度的词（对数几率差）。"""
        terms_label = self.word_log_prob[label]
        terms_other = self.word_log_prob[other]
        scored = [(word, terms_label[word] - terms_other[word]) for word in self.vocabulary]
        scored.sort(key=lambda item: -item[1])
        return {
            "towards": scored[:n],
            "against": scored[-n:][::-1],
        }
