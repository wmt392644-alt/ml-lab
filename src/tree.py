# -*- coding: utf-8 -*-
"""决策树（二分裂 + 基尼指数）：影评情感分类，规则可以直接读出来。

思想：每次挑一个"最能降低不纯度"的问题（某个词是否出现）把数据一分为二，
递归直到深度用完或节点纯净。每个叶子就是一条 IF–THEN 规则。

和常见的多路离散 ID3 不同，本实验的特征是"词是否出现"，天然适合二叉分裂，
因此用基尼指数（Gini）衡量不纯度——它和熵的信息增益是同类思想，
但计算更便宜，也是 CART 的做法。
"""
from collections import Counter


def gini(labels):
    total = len(labels)
    if not total:
        return 0.0
    return 1 - sum((count / total) ** 2 for count in Counter(labels).values())


def majority(labels):
    counts = Counter(labels)
    return max(sorted(counts), key=counts.get)


class TreeNode(object):
    """树节点：叶子只存类别与训练分布；内部节点多存分裂词和左右子树。"""

    __slots__ = ("label", "count", "counts", "word", "gain", "yes", "no", "depth")

    def __init__(self, label, counts):
        self.label = label
        self.counts = counts
        self.count = sum(counts.values())
        self.word = None
        self.gain = 0.0
        self.yes = None
        self.no = None
        self.depth = 0

    def is_leaf(self):
        return self.word is None

    def confidence(self, label=None):
        """叶子置信度 = 训练样本里该叶多数类的比例（训练频率，不是概率）。"""
        label = self.label if label is None else label
        return self.counts.get(label, 0) / self.count if self.count else 0.0


class DecisionTree(object):

    def __init__(self, max_depth=3, min_leaf=1):
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.root = None

    def fit(self, rows, vocabulary):
        self.root = self._grow(rows, vocabulary, 0)
        return self

    def _grow(self, rows, vocabulary, depth):
        labels = [row["label"] for row in rows]
        node = TreeNode(majority(labels), Counter(labels))
        node.depth = depth
        if len(set(labels)) <= 1 or depth >= self.max_depth or not vocabulary:
            return node
        parent_gini = gini(labels)
        best_gain, best_word, best_groups = 1e-12, None, None
        for word in vocabulary:
            yes = [row for row in rows if row["words"].get(word, 0) > 0]
            no = [row for row in rows if row["words"].get(word, 0) == 0]
            if len(yes) < self.min_leaf or len(no) < self.min_leaf:
                continue
            remaining = (len(yes) * gini([r["label"] for r in yes]) +
                         len(no) * gini([r["label"] for r in no])) / len(rows)
            gain = parent_gini - remaining
            if gain > best_gain:
                best_gain, best_word, best_groups = gain, word, (yes, no)
        if best_word is None:
            return node
        yes, no = best_groups
        node.word = best_word
        node.gain = best_gain
        remaining_vocab = [w for w in vocabulary if w != best_word]
        node.yes = self._grow(yes, remaining_vocab, depth + 1)
        node.no = self._grow(no, remaining_vocab, depth + 1)
        return node

    # ------------------------------------------------------------------
    def predict_one(self, row):
        node = self.root
        path = []
        while not node.is_leaf():
            branch = "yes" if row["words"].get(node.word, 0) > 0 else "no"
            path.append((node.word, branch))
            node = node.yes if branch == "yes" else node.no
        return node.label, path, node

    def predict(self, rows):
        return [self.predict_one(row)[0] for row in rows]

    def evaluate(self, rows):
        if not rows:
            return 0.0
        return sum(int(self.predict_one(row)[0] == row["label"]) for row in rows) / len(rows)

    # ------------------------------------------------------------------
    def rules(self, node=None, conditions=None):
        """导出所有 IF–THEN 规则。"""
        node = node or self.root
        conditions = conditions or []
        if node.is_leaf():
            return [{"conditions": conditions, "label": node.label,
                     "count": node.count, "confidence": node.confidence()}]
        out = []
        out.extend(self.rules(node.yes, conditions + [(node.word, "出现")]))
        out.extend(self.rules(node.no, conditions + [(node.word, "未出现")]))
        return out

    def size(self):
        def walk(node):
            if node.is_leaf():
                return {"nodes": 1, "leaves": 1, "depth": 0}
            children = [walk(node.yes), walk(node.no)]
            return {"nodes": 1 + sum(c["nodes"] for c in children),
                    "leaves": sum(c["leaves"] for c in children),
                    "depth": 1 + max(c["depth"] for c in children)}
        return walk(self.root)

    def to_dict(self):
        def walk(node):
            out = {"label": node.label, "n": node.count,
                   "counts": dict(node.counts),
                   "confidence": round(node.confidence(), 4)}
            if node.is_leaf():
                out["leaf"] = True
            else:
                out.update({
                    "leaf": False, "word": node.word, "gain": round(node.gain, 6),
                    "yes": walk(node.yes), "no": walk(node.no),
                })
            return out
        return walk(self.root)
