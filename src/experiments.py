# -*- coding: utf-8 -*-
"""全部实验：8 个算法 × 5 个教学场景，统一收集成结构化结果。

实验设计原则：
* 分类任务：数据是按类别排序存放的，先保留官方 train/test 划分的结果，
  再用**分层 5 折交叉验证**复核——教学数据只有 24~40 条，单次留出集波动很大；
* 参数扫描：每次只改一个参数，其余固定（控制变量法）；
* 聚类任务：没有标签，用惯性（簇内平方和）/ 聚类数 / 噪声数观察参数影响。
"""
from src import bayes, clustering, knn, loader, metrics, perceptron, regression, svm, tree

CV_K = 5


# ======================================================================
# 一、线性回归：二手房价格
# ======================================================================
def experiment_regression():
    train, test, info = loader.load_houses(clean_typo=True)
    raw_train, raw_test, raw_info = loader.load_houses(clean_typo=False)
    xs = [row["x"] for row in train]
    ys = [row["price"] for row in train]
    actual = [row["price"] for row in test]

    learning_curves = []
    for rate in (0.01, 0.05, 0.1, 0.3, 0.6):
        model = regression.LinearRegression().fit_gradient_descent(xs, ys, rate=rate, steps=200)
        prediction = model.predict([row["x"] for row in test])
        learning_curves.append({
            "rate": rate,
            "loss_history": model.history,
            "metrics": metrics.regression_metrics(actual, prediction),
            "w": model.w, "b": model.b,
        })

    closed = regression.LinearRegression().fit_closed_form(xs, ys)
    closed_metrics = metrics.regression_metrics(actual, closed.predict([row["x"] for row in test]))

    steps_curve = []
    for steps in (1, 2, 5, 10, 20, 50, 100, 200):
        model = regression.LinearRegression().fit_gradient_descent(xs, ys, rate=0.1, steps=steps)
        prediction = model.predict([row["x"] for row in test])
        steps_curve.append({"steps": steps,
                            "metrics": metrics.regression_metrics(actual, prediction),
                            "w": model.w, "b": model.b})

    clean_model = regression.LinearRegression().fit_gradient_descent(xs, ys, rate=0.2, steps=500)
    clean_prediction = clean_model.predict([row["x"] for row in test])
    typo_model = regression.LinearRegression().fit_gradient_descent(
        [row["x"] for row in raw_train], [row["price"] for row in raw_train],
        rate=0.2, steps=500)
    typo_prediction = typo_model.predict([row["x"] for row in test])

    return {
        "info": info,
        "raw_info": raw_info,
        "train_points": [{"area": row["area"], "price": row["price"], "x": row["x"]} for row in train],
        "test_points": [{"area": row["area"], "price": row["price"], "x": row["x"]} for row in test],
        "typo_points": [{"area": row["area"], "price": row["price"], "x": row["x"]}
                        for row in raw_train if row.get("typo")],
        "learning_rates": learning_curves,
        "steps_curve": steps_curve,
        "closed_form": {"metrics": closed_metrics, "w": closed.w, "b": closed.b},
        "clean_vs_typo": {
            "clean": {"metrics": metrics.regression_metrics(actual, clean_prediction),
                      "w": clean_model.w, "b": clean_model.b},
            "with_typo": {"metrics": metrics.regression_metrics(actual, typo_prediction),
                          "w": typo_model.w, "b": typo_model.b},
        },
    }


# ======================================================================
# 二、KNN：数字字形 0/1
# ======================================================================
def experiment_knn():
    train, test = loader.load_digits()
    all_rows = train + test
    sweep = []
    for k in (1, 2, 3, 4, 5, 6, 7, 9):
        cv = metrics.cross_validate(
            all_rows, lambda rest, row, k=k: knn.predict(rest, row["x"], k=k)[0], k=CV_K)
        sweep.append({
            "k": k,
            "cv_accuracy": cv["accuracy"],
            "test_accuracy": knn.accuracy(train, test, k=k),
        })
    sample = test[0]
    neighbors = knn.nearest_neighbors(train, sample["x"], k=5)
    return {
        "train": [{"x": row["x"], "label": row["label"]} for row in train],
        "test": [{"x": row["x"], "label": row["label"]} for row in test],
        "all": [{"x": row["x"], "label": row["label"]} for row in all_rows],
        "sweep": sweep,
        "sample": {"x": sample["x"], "label": sample["label"],
                   "neighbors": [{"x": row["x"], "label": row["label"], "distance": d}
                                 for d, row in neighbors]},
    }


# ======================================================================
# 三、感知机：数字字形 0/1
# ======================================================================
def experiment_perceptron():
    train, test = loader.load_digits()
    all_rows = train + test
    model = perceptron.Perceptron(2)
    epochs = []
    for epoch in range(10):
        model.fit(train, epochs=1, rate=0.1)   # 每次只学 1 轮，权重接着上一轮继续更新
        epochs.append({"epoch": epoch + 1,
                       "train_accuracy": model.evaluate(train),
                       "test_accuracy": model.evaluate(test),
                       "w": list(model.w), "b": model.b,
                       "updates": len(model.trace)})
    cv = metrics.cross_validate(
        all_rows,
        lambda rest, row: perceptron.Perceptron(2).fit(rest, epochs=20, rate=0.1).predict_one(row["x"]),
        k=CV_K)
    return {
        "train": [{"x": row["x"], "label": row["label"]} for row in train],
        "test": [{"x": row["x"], "label": row["label"]} for row in test],
        "epochs": epochs,
        "trace_len": len(model.trace),
        "train_accuracy": model.evaluate(train),
        "test_accuracy": model.evaluate(test),
        "cv_accuracy": cv["accuracy"],
    }


# ======================================================================
# 四、SVM：同心环（核函数对照）+ 数字字形
# ======================================================================
def _fit_svm(rows, kind, c, gamma):
    return svm.SVM(kind=kind, c=c, gamma=gamma).fit(
        [row["x"] for row in rows], [2 * row["label"] - 1 for row in rows])


def experiment_svm():
    ring_train, ring_test = loader.load_rings()
    ring_all = ring_train + ring_test
    rings = {}
    for kind in ("linear", "rbf"):
        model = _fit_svm(ring_train, kind, 2.0, 3.0)
        model_all = _fit_svm(ring_all, kind, 2.0, 3.0)
        cv = metrics.cross_validate(
            ring_all, lambda rest, row, kind=kind: _fit_svm(rest, kind, 2.0, 3.0).predict_one(row["x"]),
            k=CV_K)
        rings[kind] = {
            "test_accuracy": model.evaluate(ring_test),
            "train_accuracy": model.evaluate(ring_train),
            "cv_accuracy": cv["accuracy"],
            "support_vectors": len(model.support),
            "sweeps": model.sweeps,
            "boundary_support": model_all.support,
        }

    digit_train, digit_test = loader.load_digits()
    digit_all = digit_train + digit_test
    grid = []
    for kind, c_values, gamma_values in (
            ("linear", (0.5, 2.0, 5.0), (1.0,)),
            ("rbf", (0.5, 2.0, 5.0), (0.5, 1.0, 3.0, 10.0))):
        for c in c_values:
            for gamma in gamma_values:
                cv = metrics.cross_validate(
                    digit_all,
                    lambda rest, row, kind=kind, c=c, gamma=gamma:
                    _fit_svm(rest, kind, c, gamma).predict_one(row["x"]),
                    k=CV_K)
                model = _fit_svm(digit_train, kind, c, gamma)
                grid.append({"kind": kind, "c": c, "gamma": gamma,
                             "cv_accuracy": cv["accuracy"],
                             "test_accuracy": model.evaluate(digit_test),
                             "support": len(model.support)})
    best = max(grid, key=lambda row: (row["cv_accuracy"], -row["c"], -row["gamma"]))
    return {
        "rings": {
            "train": [{"x": row["x"], "label": row["label"]} for row in ring_train],
            "test": [{"x": row["x"], "label": row["label"]} for row in ring_test],
            "models": rings,
        },
        "digits": {
            "train": [{"x": row["x"], "label": row["label"]} for row in digit_train],
            "test": [{"x": row["x"], "label": row["label"]} for row in digit_test],
            "grid": grid,
            "best": best,
        },
    }


# ======================================================================
# 五、决策树：影评情感
# ======================================================================
def experiment_tree():
    train, test = loader.load_reviews()
    all_rows = train + test
    vocabulary = loader.review_vocabulary(train)
    vocabulary_all = loader.review_vocabulary(all_rows)
    sweep = []
    for depth in (1, 2, 3, 4, 5):
        cv = metrics.cross_validate(
            all_rows,
            lambda rest, row, depth=depth:
            tree.DecisionTree(max_depth=depth).fit(rest, vocabulary_all).predict_one(row)[0],
            k=CV_K)
        model = tree.DecisionTree(max_depth=depth).fit(train, vocabulary)
        sweep.append({
            "depth": depth,
            "size": model.size(),
            "train_accuracy": model.evaluate(train),
            "test_accuracy": model.evaluate(test),
            "cv_accuracy": cv["accuracy"],
            "num_rules": len(model.rules()),
        })
    best_depth = max(sweep, key=lambda row: (row["cv_accuracy"], -row["size"]["nodes"]))
    model = tree.DecisionTree(max_depth=best_depth["depth"]).fit(train, vocabulary)
    return {
        "sweep": sweep,
        "best_depth": best_depth["depth"],
        "rules": model.rules(),
        "tree": model.to_dict(),
        "size": model.size(),
        "test_accuracy": model.evaluate(test),
        "vocabulary": vocabulary,
    }


# ======================================================================
# 六、朴素贝叶斯：影评情感
# ======================================================================
def experiment_bayes():
    train, test = loader.load_reviews()
    all_rows = train + test
    vocabulary = loader.review_vocabulary(train)
    vocabulary_all = loader.review_vocabulary(all_rows)
    sweep = []
    for alpha in (0.01, 0.1, 0.5, 1.0, 2.0, 5.0):
        cv = metrics.cross_validate(
            all_rows,
            lambda rest, row, alpha=alpha:
            bayes.MultinomialNB(alpha=alpha).fit(rest, vocabulary_all).predict_one(row),
            k=CV_K)
        model = bayes.MultinomialNB(alpha=alpha).fit(train, vocabulary)
        sweep.append({"alpha": alpha, "test_accuracy": model.evaluate(test),
                      "cv_accuracy": cv["accuracy"]})
    best = max(sweep, key=lambda row: (row["cv_accuracy"], -row["alpha"]))
    model = bayes.MultinomialNB(alpha=best["alpha"]).fit(train, vocabulary)
    sample = test[0]
    return {
        "sweep": sweep,
        "best_alpha": best["alpha"],
        "test_accuracy": model.evaluate(test),
        "top_words": model.top_words("pos", "neg"),
        "sample": {
            "words": sample["word_list"],
            "label": sample["label"],
            "posterior": model.predict_proba(sample["words"]),
        },
        "vocabulary_size": len(vocabulary),
    }


# ======================================================================
# 七、K-means：门店配送分区
# ======================================================================
def experiment_kmeans():
    points = loader.load_stores()
    elbow = []
    for k in range(1, 7):
        result = clustering.kmeans(points, k, steps=20, restarts=5)
        elbow.append({"k": k, "inertia": result["inertia"]})
    result = clustering.kmeans(points, 3, steps=20, restarts=5)
    return {
        "points": points,
        "elbow": elbow,
        "best_k": 3,
        "centers": result["centers"],
        "labels": result["labels"],
        "inertia": result["inertia"],
        "history": result["history"],
    }


# ======================================================================
# 八、DBSCAN：门店密度
# ======================================================================
def experiment_dbscan():
    points = loader.load_stores()
    grid = []
    for eps in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4):
        for min_points in (2, 3, 4, 5):
            result = clustering.dbscan(points, eps=eps, min_points=min_points)
            grid.append({"eps": eps, "min_points": min_points,
                         "n_clusters": result["n_clusters"], "n_noise": result["n_noise"]})
    chosen = clustering.dbscan(points, eps=0.22, min_points=4)
    return {
        "points": points,
        "grid": grid,
        "chosen": {"eps": 0.22, "min_points": 4,
                   "labels": chosen["labels"], "n_clusters": chosen["n_clusters"],
                   "n_noise": chosen["n_noise"], "core": chosen["core"]},
    }


# ======================================================================
# 汇总
# ======================================================================
def run_all(verbose=True):
    result = {}
    steps = [
        ("regression", "线性回归（二手房价格）", experiment_regression),
        ("knn", "K 近邻（数字字形）", experiment_knn),
        ("perceptron", "感知机（数字字形）", experiment_perceptron),
        ("svm", "支持向量机（同心环 / 数字字形）", experiment_svm),
        ("tree", "决策树（影评情感）", experiment_tree),
        ("bayes", "朴素贝叶斯（影评情感）", experiment_bayes),
        ("kmeans", "K-means（门店分区）", experiment_kmeans),
        ("dbscan", "DBSCAN（门店密度）", experiment_dbscan),
    ]
    for key, title, func in steps:
        result[key] = func()
        if verbose:
            print("  [完成] %s" % title)

    def _pick(rows, key, value, field):
        for row in rows:
            if row[key] == value:
                return row[field]
        return None

    result["comparison"] = {
        "digits": {
            "KNN (k=3)": _pick(result["knn"]["sweep"], "k", 3, "cv_accuracy"),
            "感知机": result["perceptron"]["cv_accuracy"],
            "SVM (RBF, C=2, γ=3)": next(
                row["cv_accuracy"] for row in result["svm"]["digits"]["grid"]
                if row["kind"] == "rbf" and row["c"] == 2.0 and row["gamma"] == 3.0),
        },
        "reviews": {
            "决策树 (depth=%d)" % result["tree"]["best_depth"]: next(
                row["cv_accuracy"] for row in result["tree"]["sweep"]
                if row["depth"] == result["tree"]["best_depth"]),
            "朴素贝叶斯 (alpha=%s)" % result["bayes"]["best_alpha"]: next(
                row["cv_accuracy"] for row in result["bayes"]["sweep"]
                if row["alpha"] == result["bayes"]["best_alpha"]),
        },
        "inertia": {str(row["k"]): row["inertia"] for row in result["kmeans"]["elbow"]},
    }
    return result
