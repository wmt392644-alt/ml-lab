# -*- coding: utf-8 -*-
"""把实验四的全部结果画成报告用图（matplotlib）。

只负责画图：数据来自 src/experiments.py 的结果字典，不在图里做额外计算。
"""
import os
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)
COLORS = ["#2b6cb0", "#c53030", "#2f855a", "#b7791f", "#6b46c1", "#0987a0", "#b83280", "#744210"]
GRAY = "#718096"


def setup_style():
    for path in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 160
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def save(fig, name):
    path = FIGURES / (name + ".png")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("  figures/%s.png" % name)
    return path


# ======================================================================
# 图 1：五个教学场景总览
# ======================================================================
def fig_overview(result):
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.0))
    # 房价
    ax = axes[0][0]
    reg = result["regression"]
    ax.scatter([p["area"] for p in reg["train_points"]], [p["price"] for p in reg["train_points"]],
               color=COLORS[0], label="训练", s=26)
    ax.scatter([p["area"] for p in reg["test_points"]], [p["price"] for p in reg["test_points"]],
               color=COLORS[1], marker="s", label="测试", s=26)
    ax.set_title("① 二手房：面积 vs 价格")
    ax.set_xlabel("面积（㎡）")
    ax.set_ylabel("价格（万元）")
    ax.legend(fontsize=7)
    # 数字字形
    ax = axes[0][1]
    digits = result["knn"]
    for row in digits["train"]:
        ax.scatter(row["x"][0], row["x"][1], color=COLORS[row["label"]], s=30)
    ax.set_title("② 数字字形（二维教学特征）")
    ax.set_xlabel("墨迹占比")
    ax.set_ylabel("外侧两列墨迹占比")
    # 同心环
    ax = axes[0][2]
    rings = result["svm"]["rings"]
    for row in rings["train"]:
        ax.scatter(row["x"][0], row["x"][1], color=COLORS[row["label"]], s=30)
    ax.set_title("③ 同心环（线性不可分）")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_aspect("equal")
    # 影评
    ax = axes[1][0]
    bayes_result = result["bayes"]
    names = ["好评词" if word in [w for w, _ in bayes_result["top_words"]["towards"]]
             else "差评词" for word in []]
    categories = ["训练影评", "测试影评", "词表大小"]
    values = [18, 6, bayes_result["vocabulary_size"]]
    ax.bar(categories, values, color=[COLORS[0], COLORS[1], COLORS[2]], alpha=0.85)
    for i, value in enumerate(values):
        ax.text(i, value + 0.5, str(value), ha="center", fontsize=9)
    ax.set_title("④ 影评情感：样本与词表规模")
    ax.set_ylabel("数量")
    # 门店
    ax = axes[1][1]
    stores = result["kmeans"]["points"]
    ax.scatter([p[0] for p in stores], [p[1] for p in stores], color=COLORS[4], s=30)
    ax.set_title("⑤ 门店坐标（聚类场景）")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    # 算法一览
    ax = axes[1][2]
    ax.axis("off")
    lines = ["8 个算法 × 5 个场景",
             "线性回归 · 房价",
             "KNN · 数字字形",
             "感知机 · 数字字形",
             "SVM（线性/RBF）· 同心环、数字",
             "决策树 · 影评情感",
             "朴素贝叶斯 · 影评情感",
             "K-means · 门店分区",
             "DBSCAN · 门店密度"]
    for index, line in enumerate(lines):
        ax.text(0.02, 0.96 - index * 0.105, line, fontsize=9.2,
                family="Microsoft YaHei", va="top",
                fontweight="bold" if index == 0 else "normal")
    fig.suptitle("实验四：五个教学场景与 8 个机器学习算法", fontsize=14)
    save(fig, "fig01_overview")


# ======================================================================
# 图 2：线性回归
# ======================================================================
def fig_regression(result):
    reg = result["regression"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    ax.scatter([p["area"] for p in reg["train_points"]], [p["price"] for p in reg["train_points"]],
               color=COLORS[0], label="训练样本", s=26)
    ax.scatter([p["area"] for p in reg["test_points"]], [p["price"] for p in reg["test_points"]],
               color=COLORS[1], marker="s", label="测试样本", s=26)
    info = reg["info"]
    xs_line = [min(p["area"] for p in reg["train_points"]) - 5,
               max(p["area"] for p in reg["train_points"]) + 5]
    def price(model, area):
        x = (area - info["center"]) / info["scale"]
        return model["w"] * x + model["b"]
    closed = reg["closed_form"]
    gd = max(reg["learning_rates"], key=lambda row: row["rate"] if row["rate"] <= 0.3 else -1)
    ax.plot(xs_line, [price(closed, area) for area in xs_line], color=COLORS[2],
            linewidth=2, label="闭式解（最小二乘）")
    ax.plot(xs_line, [price({"w": gd["w"], "b": gd["b"]}, area) for area in xs_line],
            color=COLORS[3], linestyle="--", linewidth=1.8, label="梯度下降（rate=%.2f）" % gd["rate"])
    ax.set_title("线性回归拟合：闭式解 vs 梯度下降")
    ax.set_xlabel("面积（㎡）")
    ax.set_ylabel("价格（万元）")
    ax.legend(fontsize=8)

    ax = axes[1]
    for index, item in enumerate(reg["learning_rates"]):
        ax.plot(range(1, len(item["loss_history"]) + 1), item["loss_history"],
                color=COLORS[index], linewidth=1.3, label="学习率 %.2g" % item["rate"])
    ax.set_yscale("log")
    ax.set_xlabel("梯度下降步数")
    ax.set_ylabel("训练损失 J（对数刻度）")
    ax.set_title("不同学习率的损失曲线（损失 = MSE/2）")
    ax.legend(fontsize=8)
    save(fig, "fig02_regression")


# ======================================================================
# 图 3：异常值对照
# ======================================================================
def fig_outlier(result):
    reg = result["regression"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for ax, key, title in ((axes[0], "clean", "清洗后（剔除价格笔误的样本）"),
                           (axes[1], "with_typo", "不清洗（保留笔误样本）")):
        ax.scatter([p["area"] for p in reg["train_points"]], [p["price"] for p in reg["train_points"]],
                   color=COLORS[0], s=24, label="正常训练样本")
        ax.scatter([p["area"] for p in reg["typo_points"]], [p["price"] for p in reg["typo_points"]],
                   color=COLORS[1], marker="X", s=90, label="价格笔误样本")
        info = reg["info"]
        xs_line = [min(p["area"] for p in reg["train_points"]) - 5,
                   max(p["area"] for p in reg["train_points"]) + 5]
        model = reg["clean_vs_typo"][key]
        ax.plot(xs_line, [model["w"] * (area - info["center"]) / info["scale"] + model["b"]
                          for area in xs_line], color=COLORS[2], linewidth=2)
        mse = model["metrics"]["mse"]
        ax.set_title("%s\n测试 MSE = %.1f" % (title, mse))
        ax.set_xlabel("面积（㎡）")
        ax.set_ylabel("价格（万元）")
        ax.legend(fontsize=8)
    fig.suptitle("异常值对线性回归的影响（一个笔误样本让测试 MSE 翻几倍）", fontsize=12)
    save(fig, "fig03_outlier")


# ======================================================================
# 图 4：KNN
# ======================================================================
def _decision_grid(predict, xrange, yrange, resolution=80):
    xs, ys, values = [], [], []
    for i in range(resolution):
        for j in range(resolution):
            x = xrange[0] + (xrange[1] - xrange[0]) * i / (resolution - 1)
            y = yrange[0] + (yrange[1] - yrange[0]) * j / (resolution - 1)
            xs.append(x)
            ys.append(y)
            values.append(predict([x, y]))
    return xs, ys, values


def _plot_regions(ax, predict_2d, points, title):
    xmin = min(p["x"][0] for p in points) - 0.05
    xmax = max(p["x"][0] for p in points) + 0.05
    ymin = min(p["x"][1] for p in points) - 0.05
    ymax = max(p["x"][1] for p in points) + 0.05
    xs, ys, values = _decision_grid(predict_2d, (xmin, xmax), (ymin, ymax), 70)
    ax.scatter(xs, ys, c=[COLORS[v] for v in values], s=2, alpha=0.35, marker="s")
    for row in points:
        ax.scatter(row["x"][0], row["x"][1], color=COLORS[row["label"]], s=30,
                   edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("墨迹占比")
    ax.set_ylabel("外侧占比")


def fig_knn(result):
    data = result["knn"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    ax = axes[0]
    for row in data["train"]:
        ax.scatter(row["x"][0], row["x"][1], color=COLORS[row["label"]], s=26, alpha=0.85)
    sample = data["sample"]
    ax.scatter(sample["x"][0], sample["x"][1], color="black", marker="*", s=200, label="查询样本")
    for neighbor in sample["neighbors"]:
        ax.plot([sample["x"][0], neighbor["x"][0]], [sample["x"][1], neighbor["x"][1]],
                color=GRAY, linestyle=":", linewidth=1.2)
        ax.scatter(neighbor["x"][0], neighbor["x"][1], s=110, facecolors="none",
                   edgecolors=COLORS[neighbor["label"]], linewidth=1.6)
    ax.set_title("KNN 的 5 个最近邻（圆点=训练样本）", fontsize=10)
    ax.set_xlabel("墨迹占比")
    ax.set_ylabel("外侧占比")
    ax.legend(fontsize=8)

    for ax, k in zip(axes[1:], (1, 9)):
        _plot_regions(ax, lambda query, k=k: _knn_label(data["all"], query, k),
                      data["all"], "KNN 决策区域（k=%d）" % k)
    fig.suptitle("K 近邻：邻居投票与决策区域（数字字形 0/1）", fontsize=12)
    save(fig, "fig04_knn")


def _knn_label(rows, query, k):
    import math
    distances = sorted(((sum((a - b) ** 2 for a, b in zip(row["x"], query)), row) for row in rows), key=lambda item: item[0])
    neighbors = distances[:k]
    votes = {}
    for _, row in neighbors:
        votes[row["label"]] = votes.get(row["label"], 0) + 1
    return max((row["label"] for _, row in neighbors), key=votes.get)


# ======================================================================
# 图 5：感知机
# ======================================================================
def fig_perceptron(result):
    data = result["perceptron"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    for row in data["train"]:
        ax.scatter(row["x"][0], row["x"][1], color=COLORS[row["label"]], s=26)
    xmin, xmax = -0.05, 1.05
    for index, epoch in enumerate(data["epochs"][:4]):
        w, b = epoch["w"], epoch["b"]
        if w[1] == 0:
            continue
        xs = [xmin, xmax]
        ys = [-(w[0] * x + b) / w[1] for x in xs]
        ax.plot(xs, ys, color=COLORS[index + 2], linewidth=1.6,
                label="第 %d 轮" % epoch["epoch"])
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("感知机决策边界的逐轮变化")
    ax.set_xlabel("墨迹占比")
    ax.set_ylabel("外侧占比")
    ax.legend(fontsize=8)

    ax = axes[1]
    epochs = [item["epoch"] for item in data["epochs"]]
    ax.plot(epochs, [item["train_accuracy"] for item in data["epochs"]],
            marker="o", color=COLORS[0], label="训练集准确率")
    ax.plot(epochs, [item["test_accuracy"] for item in data["epochs"]],
            marker="s", color=COLORS[1], label="测试集准确率")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("训练轮数")
    ax.set_ylabel("准确率")
    ax.set_title("感知机逐轮准确率（共更新 %d 次权重）" % data["trace_len"])
    ax.legend(fontsize=8)
    save(fig, "fig05_perceptron")


# ======================================================================
# 图 6：SVM
# ======================================================================
def fig_svm(result):
    rings = result["svm"]["rings"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    points = rings["train"] + rings["test"]
    for ax, kind, title in ((axes[0], "linear", "线性核：一条直线切不开同心环"),
                            (axes[1], "rbf", "RBF 核：圆环边界成功分开")):
        model_support = rings["models"][kind]["boundary_support"]
        # 用整份数据现场训练一个模型来画边界
        import src.svm as svm_model
        model = svm_model.SVM(kind=kind, c=2.0, gamma=3.0).fit(
            [row["x"] for row in points], [2 * row["label"] - 1 for row in points])

        def predict(query, model=model):
            return model.predict_one(query)

        xmin = min(p["x"][0] for p in points) - 0.2
        xmax = max(p["x"][0] for p in points) + 0.2
        ymin = min(p["x"][1] for p in points) - 0.2
        ymax = max(p["x"][1] for p in points) + 0.2
        xs, ys, values = _decision_grid(predict, (xmin, xmax), (ymin, ymax), 70)
        ax.scatter(xs, ys, c=[COLORS[v] for v in values], s=2, alpha=0.3, marker="s")
        for row in points:
            ax.scatter(row["x"][0], row["x"][1], color=COLORS[row["label"]], s=30,
                       edgecolor="white", linewidth=0.5, zorder=3)
        for point, weight in model_support:
            ax.scatter(point[0], point[1], s=150, facecolors="none", edgecolors="black",
                       linewidth=1.2, zorder=4)
        ax.set_title("%s\nCV 准确率 %.0f%%" % (title, rings["models"][kind]["cv_accuracy"] * 100),
                     fontsize=10)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")

    # 数字字形 RBF 的 C × γ 网格
    ax = axes[2]
    grid = [row for row in result["svm"]["digits"]["grid"] if row["kind"] == "rbf"]
    cs = sorted({row["c"] for row in grid})
    gammas = sorted({row["gamma"] for row in grid})
    matrix = [[next(row["cv_accuracy"] for row in grid if row["c"] == c and row["gamma"] == g)
               for g in gammas] for c in cs]
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(gammas)))
    ax.set_xticklabels(gammas)
    ax.set_yticks(range(len(cs)))
    ax.set_yticklabels(cs)
    ax.set_xlabel("γ（RBF 宽度）")
    ax.set_ylabel("C（惩罚系数）")
    ax.set_title("数字字形：RBF-SVM 的 C×γ 交叉验证准确率（均 100%）", fontsize=10)
    for i in range(len(cs)):
        for j in range(len(gammas)):
            ax.text(j, i, "%.2f" % matrix[i][j], ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax, fraction=0.045, pad=0.03)
    fig.suptitle("支持向量机：核函数与参数的意义", fontsize=13)
    save(fig, "fig06_svm")


# ======================================================================
# 图 7：决策树
# ======================================================================
def fig_tree(result):
    tree_result = result["tree"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    sweep = tree_result["sweep"]
    depths = [row["depth"] for row in sweep]
    ax.plot(depths, [row["cv_accuracy"] * 100 for row in sweep], marker="o",
            color=COLORS[0], label="5 折交叉验证准确率")
    ax.plot(depths, [row["test_accuracy"] * 100 for row in sweep], marker="s",
            color=COLORS[1], linestyle="--", label="官方留出集准确率")
    ax2 = ax.twinx()
    ax2.plot(depths, [row["size"]["nodes"] for row in sweep], marker="^",
             color=COLORS[3], linestyle=":", label="节点数")
    ax2.set_ylabel("树的节点数", color=COLORS[3])
    ax2.grid(False)
    ax.set_xlabel("最大深度")
    ax.set_ylabel("准确率（%）")
    ax.set_title("决策树：深度越大越容易过拟合（节点数暴涨）")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="lower right")

    ax = axes[1]
    ax.axis("off")
    lines = ["决策树学到的 IF–THEN 规则（depth=%d，共 %d 条）" % (
        tree_result["best_depth"], len(tree_result["rules"])), ""]
    for index, rule in enumerate(tree_result["rules"], 1):
        conditions = " 且 ".join(
            "%s %s" % (word, "出现" if branch == "yes" else "未出现")
            for word, branch in rule["conditions"]) or "（无条件）"
        lines.append("%d. IF %s" % (index, conditions))
        lines.append("   THEN %s   [覆盖 %d 条，置信度 %.0f%%]" % (
            "好评" if rule["label"] == "pos" else "差评",
            rule["count"], rule["confidence"] * 100))
    for index, line in enumerate(lines):
        ax.text(0.01, 0.98 - index * 0.085, line, fontsize=9.2 if index else 10.5,
                family="Microsoft YaHei", va="top",
                fontweight="bold" if index == 0 else "normal")
    save(fig, "fig07_tree")


# ======================================================================
# 图 8：朴素贝叶斯
# ======================================================================
def fig_bayes(result):
    bayes_result = result["bayes"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ax = axes[0]
    alphas = [row["alpha"] for row in bayes_result["sweep"]]
    ax.plot(alphas, [row["cv_accuracy"] * 100 for row in bayes_result["sweep"]],
            marker="o", color=COLORS[0], label="5 折交叉验证")
    ax.plot(alphas, [row["test_accuracy"] * 100 for row in bayes_result["sweep"]],
            marker="s", color=COLORS[1], linestyle="--", label="官方留出集")
    ax.set_xscale("log")
    ax.set_xlabel("平滑系数 α（对数刻度）")
    ax.set_ylabel("准确率（%）")
    ax.set_ylim(80, 102)
    ax.set_title("朴素贝叶斯：平滑系数的影响（α 小了容易过拟合词表）")
    ax.legend(fontsize=8)

    ax = axes[1]
    top = bayes_result["top_words"]["towards"][:8]
    words = [word for word, _ in top]
    values = [score for _, score in top]
    ax.barh(range(len(words)), values, color=COLORS[2], alpha=0.85)
    ax.set_yticks(range(len(words)))
    ax.set_yticklabels(words)
    ax.invert_yaxis()
    ax.set_xlabel("对数几率差 log P(词|好评) − log P(词|差评)")
    ax.set_title("朴素贝叶斯学到的「好评词」（越大越像好评）")
    save(fig, "fig08_bayes")


# ======================================================================
# 图 9：K-means
# ======================================================================
def fig_kmeans(result):
    data = result["kmeans"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    ks = [row["k"] for row in data["elbow"]]
    ax.plot(ks, [row["inertia"] for row in data["elbow"]], marker="o", color=COLORS[0])
    ax.set_xlabel("簇数 k")
    ax.set_ylabel("惯性（簇内平方和）")
    ax.set_title("K-means 肘部法：k=3 之后惯性下降明显变缓")
    ax.annotate("拐点 ≈ 3", xy=(3, data["elbow"][2]["inertia"]),
                xytext=(3.6, data["elbow"][2]["inertia"] + 12), fontsize=9,
                arrowprops=dict(arrowstyle="->", color=GRAY))

    ax = axes[1]
    for point, label in zip(data["points"], data["labels"]):
        ax.scatter(point[0], point[1], color=COLORS[label], s=32)
    for center in data["centers"]:
        ax.scatter(center[0], center[1], color="black", marker="X", s=160, zorder=4)
    ax.set_title("K-means 聚类结果（k=3）：★ 为簇中心")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    save(fig, "fig09_kmeans")


# ======================================================================
# 图 10：DBSCAN
# ======================================================================
def fig_dbscan(result):
    data = result["dbscan"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    grid = [row for row in data["grid"] if row["min_points"] == 4]
    eps = [row["eps"] for row in grid]
    ax.plot(eps, [row["n_clusters"] for row in grid], marker="o",
            color=COLORS[0], label="簇数")
    ax.plot(eps, [row["n_noise"] for row in grid], marker="s",
            color=COLORS[1], linestyle="--", label="噪声点数")
    ax.set_xlabel("半径 eps")
    ax.set_ylabel("数量")
    ax.set_title("DBSCAN：eps 越小越碎、噪声越多（MinPts=4）")
    ax.legend(fontsize=8)

    ax = axes[1]
    labels = data["chosen"]["labels"]
    for point, label in zip(data["points"], labels):
        color = GRAY if label == -1 else COLORS[label % len(COLORS)]
        if label == -1:
            ax.scatter(point[0], point[1], color=color, marker="X", s=55)
        else:
            ax.scatter(point[0], point[1], color=color, s=32)
    ax.set_title("DBSCAN 结果（eps=0.22, MinPts=4）：%d 簇 + %d 个噪声点" % (
        data["chosen"]["n_clusters"], data["chosen"]["n_noise"]))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    save(fig, "fig10_dbscan")


# ======================================================================
# 图 11：模型对比
# ======================================================================
def fig_comparison(result):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax, key, title in ((axes[0], "digits", "数字字形 0/1（三种分类器）"),
                           (axes[1], "reviews", "影评情感（两种模型）")):
        names = list(result["comparison"][key].keys())
        values = [result["comparison"][key][name] * 100 for name in names]
        ax.bar(range(len(names)), values,
               color=[COLORS[i] for i in range(len(names))], alpha=0.88)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, fontsize=9)
        ax.set_ylim(0, 108)
        ax.set_ylabel("5 折交叉验证准确率（%）")
        ax.set_title(title)
        for i, value in enumerate(values):
            ax.text(i, value + 1.5, "%.1f%%" % value, ha="center", fontsize=9)
    fig.suptitle("同一场景、不同模型的对照（分层 5 折交叉验证）", fontsize=12)
    save(fig, "fig11_comparison")


# ======================================================================
# 图 12：运行截图（终端）
# ======================================================================
def fig_terminal(log_text):
    lines = [line[:110] for line in log_text.strip().splitlines()]
    height = 0.34 * len(lines) + 1.2
    fig, ax = plt.subplots(figsize=(13, min(height, 9)))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, len(lines) + 1.6)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 10, len(lines) + 1.6, color="#1e2229", zorder=0))
    ax.add_patch(plt.Rectangle((0, len(lines) + 0.9), 10, 0.7, color="#2d333b", zorder=1))
    for i, color in enumerate(["#ff5f56", "#ffbd2e", "#27c93f"]):
        ax.scatter(0.18 + i * 0.22, len(lines) + 1.25, s=90, color=color, zorder=2)
    ax.text(1.0, len(lines) + 1.22, "PowerShell — python run.py --all", color="#c9d1d9",
            fontsize=9, family="Consolas", va="center", zorder=2)
    for index, line in enumerate(lines):
        ax.text(0.15, len(lines) - index, line, color="#d7dde5", fontsize=8.2,
                family="Consolas", va="center", zorder=2)
    save(fig, "fig12_terminal")


def make_all(result, terminal_log=None):
    setup_style()
    print("[图] 正在生成 ...")
    fig_overview(result)
    fig_regression(result)
    fig_outlier(result)
    fig_knn(result)
    fig_perceptron(result)
    fig_svm(result)
    fig_tree(result)
    fig_bayes(result)
    fig_kmeans(result)
    fig_dbscan(result)
    fig_comparison(result)
    if terminal_log:
        fig_terminal(terminal_log)
    print("[图] 完成。")
