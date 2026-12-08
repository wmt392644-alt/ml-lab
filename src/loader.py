# -*- coding: utf-8 -*-
"""读取第 5 章机器学习实验室的教学数据，并做统一的数据预处理。

data.json 包含 5 个教学场景（均为自编或合成的小规模数据）：

    stores  (40 条二维坐标)              门店位置，用于聚类（K-means / DBSCAN）
    houses  (30 条：面积、价格、是否笔误)  房价回归（含 1 条缺失面积、1 条价格笔误）
    digits  (40 条 5×7 像素 + 0/1 标签)   手写数字字形二分类（KNN / SVM / 感知机）
    rings   (40 条二维坐标 + 0/1 标签)    同心环数据（线性核 vs RBF 核对照）
    reviews (24 条分词后的影评 + pos/neg) 影评情感分类（决策树 / 朴素贝叶斯）

预处理约定（写进报告的实验设计）：
* 房价回归：缺失面积用训练集中位数填补；价格按 100 万为单位、面积做 z-score 标准化；
  "笔误"样本（typo=True）在"清洗后"设置里剔除，用来对比异常值的影响；
* 数字字形：35 维像素压缩成 2 维特征（墨迹占比、最外侧两列墨迹占比），便于可视化；
* 所有分类实验的留出集与训练集按 data 里给的 split 字段划分，不重新洗牌；
* 小样本场景额外做留一交叉验证（LOO），让参数扫描的结论更稳。
"""
import json
import math
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "data.json"


def load_raw(path=None):
    path = Path(path) if path else DATA
    return json.loads(path.read_text(encoding="utf-8"))


# ======================================================================
# 通用小工具
# ======================================================================
def split_train_test(rows):
    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    return train, test


def median(values):
    values = sorted(values)
    n = len(values)
    if n == 0:
        return 0.0
    return values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2


def mean(values):
    return sum(values) / len(values) if values else 0.0


def std(values):
    if not values:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / len(values))


# ======================================================================
# 一、房价回归
# ======================================================================
def load_houses(clean_typo=True, path=None):
    """返回 (训练集, 测试集, 预处理信息)。

    每条记录变成 {"area": 原始面积, "x": 标准化面积, "price": 价格(万元), "typo": bool}
    """
    raw = load_raw(path)["houses"]
    train, test = split_train_test(raw)
    # 缺失面积用训练集中位数填补（测试集也用同一个值，避免数据泄漏）
    fill = median([row["area"] for row in train if row.get("area") is not None])
    if clean_typo:
        train = [row for row in train if not row.get("typo")]
    areas_train = [fill if row["area"] is None else row["area"] for row in train]
    center = mean(areas_train)
    scale = std(areas_train) or 1.0

    def encode(row):
        area = fill if row["area"] is None else row["area"]
        return {
            "area": area,
            "x": (area - center) / scale,
            "price": row["price"],
            "typo": bool(row.get("typo")),
        }

    info = {
        "fill_area": fill,
        "center": center,
        "scale": scale,
        "clean_typo": clean_typo,
        "dropped_typo": sum(1 for row in raw if row.get("typo")) if clean_typo else 0,
        "train_rows": len(train),
        "test_rows": len(test),
    }
    return [encode(row) for row in train], [encode(row) for row in test], info


# ======================================================================
# 二、数字字形二分类
# ======================================================================
def digit_features(pixels):
    """把 5×7=35 维像素压缩成 2 维教学特征。

    x1 = 墨迹占比（所有像素均值）
    x2 = 最外侧两列的墨迹占比（反映字形外框粗细）
    """
    total = sum(pixels) / len(pixels)
    outer = sum(pixels[5 * row + col] for row in range(7) for col in (0, 4)) / 14.0
    return [total, outer]


def load_digits(path=None):
    rows = load_raw(path)["digits"]
    train, test = split_train_test(rows)
    def encode(row):
        return {"x": digit_features(row["pixels"]), "label": row["label"],
                "pixels": row["pixels"]}
    return [encode(row) for row in train], [encode(row) for row in test]


# ======================================================================
# 三、同心环数据（核函数对照）
# ======================================================================
def load_rings(path=None):
    rows = load_raw(path)["rings"]
    train, test = split_train_test(rows)
    def encode(row):
        return {"x": list(row["x"]), "label": row["label"]}
    return [encode(row) for row in train], [encode(row) for row in test]


# ======================================================================
# 四、影评情感（词频特征）
# ======================================================================
def load_reviews(path=None):
    """返回训练 / 测试记录，每条带上词频字典和标签。"""
    rows = load_raw(path)["reviews"]
    train, test = split_train_test(rows)

    def encode(row):
        counts = {}
        for word in row["words"]:
            counts[word] = counts.get(word, 0) + 1
        return {"words": counts, "word_list": list(row["words"]), "label": row["label"]}

    return [encode(row) for row in train], [encode(row) for row in test]


def review_vocabulary(train_rows):
    """词表：训练集里出现过的词（排序保证可复现）。"""
    return sorted({word for row in train_rows for word in row["words"]})


# ======================================================================
# 五、门店坐标（聚类）
# ======================================================================
def load_stores(path=None):
    return [list(point) for point in load_raw(path)["stores"]]
