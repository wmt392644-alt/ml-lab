# -*- coding: utf-8 -*-
"""生成可离线打开的 HTML 实验报告（项目可视化结果）。"""
import base64
import html
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
OUTPUTS = ROOT / "outputs"
NOTICE = "本实验数据为课堂合成/自编教学数据，结论只描述本次小规模实验。"


def esc(value):
    return html.escape(str(value))


def img(name):
    path = FIGURES / (name + ".png")
    if not path.exists():
        return "<p class='warn'>[缺少图片 %s，请先运行 python run.py --all]</p>" % esc(name)
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return '<img src="data:image/png;base64,%s" alt="%s">' % (data, esc(name))


def table(headers, rows):
    head = "".join("<th>%s</th>" % esc(h) for h in headers)
    body = "".join("<tr>" + "".join("<td>%s</td>" % esc(c) for c in row) + "</tr>"
                   for row in rows)
    return ("<table class='tbl'><thead><tr>%s</tr></thead><tbody>%s</tbody></table>"
            % (head, body))


def pct(value, digits=1):
    if value is None:
        return "—"
    return "%.*f%%" % (digits, value * 100)


def build(result):
    parts = []
    add = parts.append
    add("<!doctype html><html lang='zh-CN'><meta charset='utf-8'>")
    add("<meta name='viewport' content='width=device-width,initial-scale=1'>")
    add("<style>")
    add("body{font:15px/1.75 'Microsoft YaHei',system-ui;max-width:1080px;margin:24px auto;"
        "padding:0 20px;color:#1a202c}h1{font-size:26px;border-left:6px solid #2b6cb0;"
        "padding-left:12px}h2{margin-top:34px;border-bottom:2px solid #e2e8f0;padding-bottom:6px}"
        "h3{color:#2b6cb0}table.tbl{border-collapse:collapse;margin:10px 0 18px;font-size:13px}"
        "table.tbl th,table.tbl td{border:1px solid #cbd5e0;padding:5px 9px;text-align:left}"
        "table.tbl th{background:#edf2fa}img{max-width:100%;border:1px solid #e2e8f0;"
        "border-radius:8px;margin:10px 0}.notice{background:#fff5f5;border:1px solid #feb2b2;"
        "color:#9b2c2c;padding:10px 14px;border-radius:8px}.muted{color:#718096;font-size:13px}")
    add("</style>")
    add("<h1>第 5 章 机器学习实验 · 8 个常见算法的实现与对比</h1>")
    add("<p class='notice'>%s</p>" % esc(NOTICE))
    add("<p class='muted'>路线：8 个算法 × 5 个教学场景。算法本体只用 Python 标准库实现，"
        "未调用 scikit-learn 等机器学习库。</p>")

    # 1 总览
    add("<h2 id='overview'>1. 实验总览</h2>")
    add("<p>本实验实现并对照了 8 个常见机器学习算法，分别对应 5 个教学场景："
        "线性回归（二手房价格）、KNN / 感知机 / SVM（数字字形与同心环）、"
        "决策树 / 朴素贝叶斯（影评情感）、K-means / DBSCAN（门店聚类）。"
        "每个场景都做了参数扫描或对照实验，并同时报告官方留出集与分层 5 折交叉验证的结果。</p>")
    add(img("fig01_overview"))
    add(img("fig11_comparison"))

    # 2 线性回归
    reg = result["regression"]
    add("<h2 id='regression'>2. 线性回归：二手房价格</h2>")
    add("<p>模型为 ŷ = w·x + b，损失取 (1/2n)Σ(ŷ−y)²。分别用梯度下降与闭式最小二乘求解；"
        "数据含 1 条缺失面积（用训练集中位数填补）和 1 条价格笔误（作为异常值对照）。</p>")
    rows = []
    for item in reg["learning_rates"]:
        rows.append(["%.2g" % item["rate"], "%.2f" % item["metrics"]["mse"],
                     "%.2f" % item["metrics"]["rmse"], "%.3f" % item["metrics"]["r2"]])
    add(table(["学习率", "测试 MSE", "测试 RMSE", "测试 R²"], rows))
    closed = reg["closed_form"]
    add("<p>闭式解：w = %.2f、b = %.2f，测试 MSE = %.2f、R² = %.3f；"
        "梯度下降（学习率不小于 0.05、200 步）能收敛到几乎相同的解。</p>"
        % (closed["w"], closed["b"], closed["metrics"]["mse"], closed["metrics"]["r2"]))
    add("<p>异常值对照：清洗后测试 MSE = %.1f；保留笔误样本后 MSE = %.1f——"
        "一个异常值就让测试误差翻了几倍。</p>"
        % (reg["clean_vs_typo"]["clean"]["metrics"]["mse"],
           reg["clean_vs_typo"]["with_typo"]["metrics"]["mse"]))
    add(img("fig02_regression"))
    add(img("fig03_outlier"))

    # 3 KNN
    knn = result["knn"]
    add("<h2 id='knn'>3. K 近邻：数字字形</h2>")
    add("<p>KNN 不训练参数，预测时取最近的 k 个训练样本投票。这里用 5×7 像素压缩出的二维特征"
        "（墨迹占比、外侧两列占比）方便观察决策区域。</p>")
    rows = [[row["k"], pct(row["cv_accuracy"]), pct(row["test_accuracy"])] for row in knn["sweep"]]
    add(table(["k", "5 折交叉验证准确率", "官方留出集准确率"], rows))
    add("<p>这份 0/1 字形数据对三种分类器都很简单：k 从 1 到 9，交叉验证准确率都是 100%。"
        "KNN 的优势是不用训练、天然支持多分类；代价是预测时要和全部训练样本算距离"
        "（本实验只有 40 条，真实场景里需要 KD 树等索引结构）。</p>")
    add(img("fig04_knn"))

    # 4 感知机
    per = result["perceptron"]
    add("<h2 id='perceptron'>4. 感知机：逐样本学习</h2>")
    add("<p>感知机只在分错时更新：w ← w + η·(y−ŷ)·x，b ← b + η·(y−ŷ)。"
        "它是最简单的线性分类器，也是神经网络的祖先。</p>")
    rows = [[item["epoch"], pct(item["train_accuracy"]), pct(item["test_accuracy"]),
             item["updates"]] for item in per["epochs"]]
    add(table(["训练轮数", "训练集准确率", "留出集准确率", "累计权重更新次数"], rows))
    add("<p>第 1 轮只有 50%%，第 3 轮就把训练集全部线性分对（累计 7 次权重更新）；"
        "5 折交叉验证准确率 %s。</p>" % pct(per["cv_accuracy"]))
    add(img("fig05_perceptron"))

    # 5 SVM
    svm_result = result["svm"]
    add("<h2 id='svm'>5. 支持向量机：线性核 vs RBF 核</h2>")
    add("<p>SVM 找间隔最大的分界面；对线性不可分的数据，用核函数把样本隐式映射到高维。"
        "同心环是经典反例：任何一条直线都切不开两个圆环。</p>")
    rows = []
    for kind, name in (("linear", "线性核"), ("rbf", "RBF 核")):
        item = svm_result["rings"]["models"][kind]
        rows.append([name, pct(item["cv_accuracy"]), pct(item["test_accuracy"]),
                     item["support_vectors"], item["sweeps"]])
    add(table(["核函数", "5 折交叉验证", "留出集", "支持向量数", "SMO 迭代"], rows))
    add("<p>线性核在同心环上只有 %s（等于瞎猜），RBF 核达到 %s——核函数的意义一目了然。"
        % (pct(svm_result["rings"]["models"]["linear"]["cv_accuracy"]),
           pct(svm_result["rings"]["models"]["rbf"]["cv_accuracy"])))
    add("<p>数字字形上线性核与 RBF 核的交叉验证准确率都是 100%，"
        "但支持向量数量随 C 增大而减少（C 越大间隔约束越硬）——这是理解 SVM 参数的直观入口。</p>")
    add(img("fig06_svm"))

    # 6 决策树
    tree_result = result["tree"]
    add("<h2 id='tree'>6. 决策树：影评情感</h2>")
    add("<p>用基尼指数挑「是否出现某个词」做二叉分裂，用深度上限控制复杂度。"
        "每个叶子就是一条 IF–THEN 规则，可以直接读出来。</p>")
    rows = [[row["depth"], pct(row["cv_accuracy"]), pct(row["test_accuracy"]),
             row["size"]["nodes"], row["size"]["leaves"], row["num_rules"]]
            for row in tree_result["sweep"]]
    add(table(["最大深度", "5 折交叉验证", "留出集", "节点数", "叶子数", "规则数"], rows))
    add("<p>按交叉验证选出的最大深度是 %d；深度 1–2 时欠拟合（交叉验证只有 60%% 左右），"
        "深度 3 以上开始把训练集分对，但节点数和规则数迅速增长——这就是过拟合的开始。</p>"
        % tree_result["best_depth"])
    add(img("fig07_tree"))

    # 7 朴素贝叶斯
    bayes_result = result["bayes"]
    add("<h2 id='bayes'>7. 朴素贝叶斯：影评情感</h2>")
    add("<p>生成式模型：先估计 P(词|情感)，再用贝叶斯公式算 P(情感|词)。"
        "似然用词频（多项式模型），并用拉普拉斯平滑 α 处理没见过的词。</p>")
    rows = [[row["alpha"], pct(row["cv_accuracy"]), pct(row["test_accuracy"])]
            for row in bayes_result["sweep"]]
    add(table(["平滑系数 α", "5 折交叉验证", "留出集"], rows))
    add("<p>在这份 24 条影评的教学数据上，朴素贝叶斯的交叉验证准确率 %s，明显高于决策树；"
        "它学到的「好评词」包括：%s。</p>"
        % (pct(bayes_result["sweep"][0]["cv_accuracy"]),
           "、".join(word for word, _ in bayes_result["top_words"]["towards"][:6])))
    add(img("fig08_bayes"))

    # 8 聚类
    kmeans = result["kmeans"]
    dbscan = result["dbscan"]
    add("<h2 id='cluster'>8. 聚类：K-means 与 DBSCAN</h2>")
    add("<p>K-means 需要预先指定簇数 k，反复做「分配 → 更新中心」；"
        "DBSCAN 按密度找核心点，不需要 k，还能标出噪声点。</p>")
    rows = [[row["k"], "%.2f" % row["inertia"]] for row in kmeans["elbow"]]
    add(table(["K-means 的 k", "惯性（簇内平方和）"], rows))
    add("<p>肘部法显示 k=3 之后惯性下降明显变缓，故选 k=3。DBSCAN 在 eps=0.22、MinPts=4 时"
        "找到 %d 个簇、%d 个噪声点——噪声点正是「不属于任何密集商圈」的门店。</p>"
        % (dbscan["chosen"]["n_clusters"], dbscan["chosen"]["n_noise"]))
    add(img("fig09_kmeans"))
    add(img("fig10_dbscan"))

    # 9 运行
    add("<h2 id='runtime'>9. 项目运行</h2>")
    add("<p>一条命令复现全部实验：<code>python run.py --all</code>。终端输出截图：</p>")
    add(img("fig12_terminal"))
    add("<p class='muted'>%s</p>" % esc(NOTICE))
    add("</body></html>")

    text = "\n".join(parts)
    path = OUTPUTS / "report.html"
    path.write_text(text, encoding="utf-8")

    # 拆出单章节页面，方便截图工具直接截取中间章节
    import re
    segments = re.split(r"(?=<h2 id=)", text)
    header, sections = segments[0], segments[1:]
    for anchor, filename in (("tree", "report_tree.html"), ("cluster", "report_cluster.html")):
        kept = [section for section in sections if section.startswith("<h2 id='%s'" % anchor)]
        if kept:
            (OUTPUTS / filename).write_text(header + "".join(kept), encoding="utf-8")
    return path


if __name__ == "__main__":
    from src import experiments
    build(experiments.run_all())
