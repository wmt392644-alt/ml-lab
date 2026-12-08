# -*- coding: utf-8 -*-
"""算法自测：验证 8 个机器学习算法的核心性质没写错。

运行：python -m unittest discover -s tests -v
（只用标准库 unittest）
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import (bayes, clustering, knn, loader, metrics, perceptron, regression,  # noqa: E402
                 svm, tree)


class TestData(unittest.TestCase):
    def test_dataset_shapes(self):
        train, test, _ = loader.load_houses()
        self.assertEqual(len(test), 6)
        digit_train, digit_test = loader.load_digits()
        self.assertEqual(len(digit_train) + len(digit_test), 40)
        review_train, review_test = loader.load_reviews()
        self.assertEqual(len(review_train), 18)
        self.assertEqual(len(review_test), 6)

    def test_digit_features_range(self):
        for row in loader.load_digits()[0]:
            for value in row["x"]:
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)


class TestRegression(unittest.TestCase):
    def setUp(self):
        self.train, self.test, self.info = loader.load_houses()
        xs = [row["x"] for row in self.train]
        ys = [row["price"] for row in self.train]
        self.model = regression.LinearRegression().fit_gradient_descent(xs, ys, rate=0.1, steps=200)

    def test_closed_form_matches_gradient_descent(self):
        xs = [row["x"] for row in self.train]
        ys = [row["price"] for row in self.train]
        closed = regression.LinearRegression().fit_closed_form(xs, ys)
        self.assertAlmostEqual(self.model.w, closed.w, places=1)
        self.assertAlmostEqual(self.model.b, closed.b, places=0)

    def test_loss_decreases(self):
        self.assertLess(self.model.history[-1], self.model.history[0])

    def test_r2_high(self):
        prediction = self.model.predict([row["x"] for row in self.test])
        result = metrics.regression_metrics([row["price"] for row in self.test], prediction)
        self.assertGreater(result["r2"], 0.9)


class TestClassifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = loader.load_digits()

    def test_knn_predicts_known_label(self):
        for row in self.test:
            label, neighbors = knn.predict(self.train, row["x"], k=3)
            self.assertIn(label, (0, 1))
            self.assertEqual(len(neighbors), 3)

    def test_knn_neighbors_sorted(self):
        _, neighbors = knn.predict(self.train, self.test[0]["x"], k=5)
        distances = [item[0] for item in neighbors]
        self.assertEqual(distances, sorted(distances))

    def test_perceptron_converges(self):
        model = perceptron.Perceptron(2).fit(self.train, epochs=30, rate=0.1)
        self.assertEqual(model.evaluate(self.train), 1.0)

    def test_svm_kernel_shapes(self):
        self.assertAlmostEqual(svm.kernel([1, 0], [1, 0], "linear", 1.0), 1.0)
        self.assertAlmostEqual(svm.kernel([0, 0], [1, 0], "rbf", 1.0), 0.36787944117, places=6)


class TestCategoricalModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = loader.load_reviews()
        cls.vocabulary = loader.review_vocabulary(cls.train)

    def test_tree_rules_cover_training_rows(self):
        model = tree.DecisionTree(max_depth=3).fit(self.train, self.vocabulary)
        rules = model.rules()
        self.assertEqual(sum(rule["count"] for rule in rules), len(self.train))
        for rule in rules:
            self.assertGreaterEqual(rule["confidence"], 0.0)
            self.assertLessEqual(rule["confidence"], 1.0)

    def test_bayes_posterior_normalized(self):
        model = bayes.MultinomialNB(alpha=1.0).fit(self.train, self.vocabulary)
        for row in self.test:
            posterior = model.predict_proba(row["words"])
            self.assertAlmostEqual(sum(posterior.values()), 1.0, places=9)
            self.assertEqual(len(posterior), 2)


class TestClustering(unittest.TestCase):
    def test_kmeans_groups_size(self):
        points = loader.load_stores()
        result = clustering.kmeans(points, 3, steps=20, restarts=3)
        self.assertEqual(len(result["labels"]), len(points))
        self.assertEqual(len(result["centers"]), 3)
        self.assertGreater(result["inertia"], 0)

    def test_dbscan_labels(self):
        points = loader.load_stores()
        result = clustering.dbscan(points, eps=0.22, min_points=4)
        self.assertEqual(result["n_clusters"], 3)
        self.assertEqual(result["n_noise"], 4)
        self.assertEqual(len(result["labels"]), len(points))


class TestCrossValidation(unittest.TestCase):
    def test_stratified_folds_cover_all_rows(self):
        train, test = loader.load_digits()
        rows = train + test
        folds = metrics.stratified_folds(rows, k=5)
        seen = sum(len(items) for _, items in folds)
        self.assertEqual(seen, len(rows))
        for _, fold in folds:
            labels = {row["label"] for row in fold}
            self.assertEqual(labels, {0, 1})

    def test_loo_accuracy_range(self):
        train, _ = loader.load_digits()
        result = metrics.leave_one_out(train, lambda rest, row: knn.predict(rest, row["x"], k=3)[0])
        self.assertGreaterEqual(result["accuracy"], 0.0)
        self.assertLessEqual(result["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
