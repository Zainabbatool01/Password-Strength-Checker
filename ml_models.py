"""
Pure Python Machine Learning Library (Standard Library Only)
Implements from scratch with ZERO third-party dependencies (no Scikit-Learn, no Joblib, no NumPy):
- StandardScaler
- GaussianNaiveBayes
- MultinomialLogisticRegression (Softmax + Mini-Batch SGD)
- DecisionTreeClassifier (CART with Gini impurity)
- RandomForestClassifier (Bagged ensemble of CART trees)
- JSON model serialization & deserialization
"""

import json
import math
import random
from collections import Counter


class StandardScaler:
    """Standardizes features by removing the mean and scaling to unit variance."""

    def __init__(self, means=None, stds=None):
        self.means = means or []
        self.stds = stds or []

    def fit(self, X: list[list[float]]) -> "StandardScaler":
        n = len(X)
        d = len(X[0])
        means = [0.0] * d
        for row in X:
            for j in range(d):
                means[j] += row[j]
        means = [m / n for m in means]

        variances = [0.0] * d
        for row in X:
            for j in range(d):
                diff = row[j] - means[j]
                variances[j] += diff * diff
        stds = [math.sqrt(v / n) if v > 1e-12 else 1.0 for v in variances]

        self.means = means
        self.stds = stds
        return self

    def transform_one(self, row: list[float]) -> list[float]:
        return [(row[j] - self.means[j]) / self.stds[j] for j in range(len(self.means))]

    def transform(self, X: list[list[float]]) -> list[list[float]]:
        means = self.means
        stds = self.stds
        d = len(means)
        return [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in X]

    def to_dict(self) -> dict:
        return {"means": self.means, "stds": self.stds}

    @classmethod
    def from_dict(cls, data: dict) -> "StandardScaler":
        return cls(means=data["means"], stds=data["stds"])


class GaussianNaiveBayes:
    """Multiclass Gaussian Naive Bayes classifier implemented from scratch."""

    def __init__(self, classes=None, log_priors=None, means=None, variances=None):
        self.classes = classes or []
        self.log_priors = log_priors or {}
        self.means = means or {}
        self.variances = variances or {}

    def fit(self, X: list[list[float]], y: list[int]) -> "GaussianNaiveBayes":
        n = len(X)
        d = len(X[0])
        class_counts = Counter(y)
        self.classes = sorted(class_counts.keys())
        self.log_priors = {c: math.log(class_counts[c] / n) for c in self.classes}

        sums = {c: [0.0] * d for c in self.classes}
        for row, lbl in zip(X, y):
            s = sums[lbl]
            for j in range(d):
                s[j] += row[j]
        self.means = {c: [sums[c][j] / class_counts[c] for j in range(d)] for c in self.classes}

        var_sums = {c: [0.0] * d for c in self.classes}
        for row, lbl in zip(X, y):
            m = self.means[lbl]
            vs = var_sums[lbl]
            for j in range(d):
                diff = row[j] - m[j]
                vs[j] += diff * diff
        self.variances = {
            c: [(var_sums[c][j] / class_counts[c]) + 1e-6 for j in range(d)]
            for c in self.classes
        }
        return self

    def predict_proba_one(self, row: list[float]) -> list[float]:
        log_probs = []
        d = len(row)
        for c in self.classes:
            lp = self.log_priors[c]
            m = self.means[c]
            v = self.variances[c]
            for j in range(d):
                diff = row[j] - m[j]
                lp += -0.5 * (math.log(2.0 * math.pi * v[j]) + (diff * diff) / v[j])
            log_probs.append(lp)
        max_lp = max(log_probs)
        exps = [math.exp(lp - max_lp) for lp in log_probs]
        total = sum(exps)
        return [e / total for e in exps]

    def predict_one(self, row: list[float]) -> int:
        probs = self.predict_proba_one(row)
        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        return self.classes[best_idx]

    def predict(self, X: list[list[float]]) -> list[int]:
        return [self.predict_one(row) for row in X]

    def to_dict(self) -> dict:
        return {
            "type": "GaussianNaiveBayes",
            "classes": self.classes,
            "log_priors": {str(k): v for k, v in self.log_priors.items()},
            "means": {str(k): v for k, v in self.means.items()},
            "variances": {str(k): v for k, v in self.variances.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GaussianNaiveBayes":
        return cls(
            classes=data["classes"],
            log_priors={int(k): v for k, v in data["log_priors"].items()},
            means={int(k): v for k, v in data["means"].items()},
            variances={int(k): v for k, v in data["variances"].items()},
        )


class MultinomialLogisticRegression:
    """Softmax Logistic Regression trained via Mini-Batch SGD in pure Python."""

    def __init__(self, n_classes=3, lr=0.15, epochs=6, batch_size=256, l2=1e-4, random_state=42, weights=None, biases=None):
        self.n_classes = n_classes
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.random_state = random_state
        self.weights = weights or []
        self.biases = biases or []

    @staticmethod
    def _softmax(logits: list[float]) -> list[float]:
        m = max(logits)
        exps = [math.exp(z - m) for z in logits]
        s = sum(exps)
        return [e / s for e in exps]

    def fit(self, X: list[list[float]], y: list[int]) -> "MultinomialLogisticRegression":
        n = len(X)
        d = len(X[0])
        k = self.n_classes
        self.weights = [[0.0] * d for _ in range(k)]
        self.biases = [0.0] * k

        rng = random.Random(self.random_state)
        # Use up to 120,000 shuffled samples per epoch for fast pure-Python convergence
        indices = list(range(n))
        sample_limit = min(n, 120000)

        for epoch in range(self.epochs):
            rng.shuffle(indices)
            epoch_indices = indices[:sample_limit]
            lr_now = self.lr / (1.0 + 0.25 * epoch)

            for start in range(0, len(epoch_indices), self.batch_size):
                batch_idx = epoch_indices[start : start + self.batch_size]
                bs = len(batch_idx)
                grad_w = [[0.0] * d for _ in range(k)]
                grad_b = [0.0] * k

                for idx in batch_idx:
                    row = X[idx]
                    lbl = y[idx]
                    logits = [
                        self.biases[c] + sum(self.weights[c][j] * row[j] for j in range(d))
                        for c in range(k)
                    ]
                    probs = self._softmax(logits)
                    for c in range(k):
                        err = probs[c] - (1.0 if c == lbl else 0.0)
                        grad_b[c] += err
                        gw = grad_w[c]
                        for j in range(d):
                            gw[j] += err * row[j]

                inv_bs = 1.0 / bs
                for c in range(k):
                    self.biases[c] -= lr_now * grad_b[c] * inv_bs
                    w_c = self.weights[c]
                    gw_c = grad_w[c]
                    for j in range(d):
                        w_c[j] -= lr_now * (gw_c[j] * inv_bs + self.l2 * w_c[j])
        return self

    def predict_proba_one(self, row: list[float]) -> list[float]:
        d = len(row)
        logits = [
            self.biases[c] + sum(self.weights[c][j] * row[j] for j in range(d))
            for c in range(self.n_classes)
        ]
        return self._softmax(logits)

    def predict_one(self, row: list[float]) -> int:
        probs = self.predict_proba_one(row)
        return max(range(self.n_classes), key=lambda c: probs[c])

    def predict(self, X: list[list[float]]) -> list[int]:
        return [self.predict_one(row) for row in X]

    def to_dict(self) -> dict:
        return {
            "type": "MultinomialLogisticRegression",
            "n_classes": self.n_classes,
            "weights": self.weights,
            "biases": self.biases,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MultinomialLogisticRegression":
        return cls(
            n_classes=data["n_classes"],
            weights=data["weights"],
            biases=data["biases"],
        )


class DecisionTreeClassifier:
    """
    CART Decision Tree Classifier using Gini impurity implemented from scratch.
    Stores the trained tree as a clean, serializable JSON dictionary.
    """

    def __init__(self, max_depth=8, min_samples_split=10, n_classes=3, max_features=None, random_state=42, tree=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_classes = n_classes
        self.max_features = max_features
        self.random_state = random_state
        self.tree = tree

    @staticmethod
    def _gini_from_counts(counts: list[int], total: int) -> float:
        if total == 0:
            return 0.0
        inv = 1.0 / total
        return 1.0 - sum((c * inv) ** 2 for c in counts)

    def _best_split(self, X, y, indices, feature_indices):
        n = len(indices)
        k = self.n_classes
        parent_counts = [0] * k
        for i in indices:
            parent_counts[y[i]] += 1
        parent_gini = self._gini_from_counts(parent_counts, n)
        if parent_gini == 0.0:
            return None, None, 0.0

        best_gain = 0.0
        best_feat = None
        best_thresh = None

        for feat in feature_indices:
            # Group class counts by distinct feature value (fast O(n) + sort unique values)
            val_counts: dict[float, list[int]] = {}
            for i in indices:
                v = X[i][feat]
                bucket = val_counts.get(v)
                if bucket is None:
                    bucket = [0] * k
                    val_counts[v] = bucket
                bucket[y[i]] += 1

            if len(val_counts) <= 1:
                continue

            sorted_vals = sorted(val_counts.keys())
            # Subsample candidate thresholds if a continuous feature has >40 unique values
            left_counts = [0] * k
            left_total = 0
            right_counts = parent_counts[:]
            right_total = n

            step = max(1, len(sorted_vals) // 40)
            for idx_v in range(len(sorted_vals) - 1):
                v = sorted_vals[idx_v]
                b = val_counts[v]
                for c in range(k):
                    left_counts[c] += b[c]
                    right_counts[c] -= b[c]
                b_sum = sum(b)
                left_total += b_sum
                right_total -= b_sum

                if idx_v % step != 0 and idx_v != len(sorted_vals) - 2:
                    continue
                if left_total == 0 or right_total == 0:
                    continue

                g_left = self._gini_from_counts(left_counts, left_total)
                g_right = self._gini_from_counts(right_counts, right_total)
                weighted_gini = (left_total * g_left + right_total * g_right) / n
                gain = parent_gini - weighted_gini
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = 0.5 * (v + sorted_vals[idx_v + 1])

        return best_feat, best_thresh, best_gain

    def _build_node(self, X, y, indices, depth, rng):
        k = self.n_classes
        counts = [0] * k
        for i in indices:
            counts[y[i]] += 1
        total = len(indices)
        probs = [round(c / total, 6) for c in counts]
        pred_class = max(range(k), key=lambda c: counts[c])

        if depth >= self.max_depth or total < self.min_samples_split or max(counts) == total:
            return {"leaf": True, "class": pred_class, "probs": probs}

        d = len(X[0])
        all_feats = list(range(d))
        if self.max_features is not None and self.max_features < d:
            feat_subset = rng.sample(all_feats, self.max_features)
        else:
            feat_subset = all_feats

        best_feat, best_thresh, best_gain = self._best_split(X, y, indices, feat_subset)
        if best_feat is None or best_gain <= 1e-9:
            return {"leaf": True, "class": pred_class, "probs": probs}

        left_idx = [i for i in indices if X[i][best_feat] <= best_thresh]
        right_idx = [i for i in indices if X[i][best_feat] > best_thresh]
        if not left_idx or not right_idx:
            return {"leaf": True, "class": pred_class, "probs": probs}

        return {
            "leaf": False,
            "feature": best_feat,
            "threshold": round(float(best_thresh), 6),
            "left": self._build_node(X, y, left_idx, depth + 1, rng),
            "right": self._build_node(X, y, right_idx, depth + 1, rng),
        }

    def fit(self, X: list[list[float]], y: list[int], indices: list[int] | None = None) -> "DecisionTreeClassifier":
        rng = random.Random(self.random_state)
        use_indices = indices if indices is not None else list(range(len(X)))
        self.tree = self._build_node(X, y, use_indices, 0, rng)
        return self

    def predict_proba_one(self, row: list[float]) -> list[float]:
        node = self.tree
        while not node["leaf"]:
            if row[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["probs"]

    def predict_one(self, row: list[float]) -> int:
        node = self.tree
        while not node["leaf"]:
            if row[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["class"]

    def predict(self, X: list[list[float]]) -> list[int]:
        return [self.predict_one(row) for row in X]

    def to_dict(self) -> dict:
        return {
            "type": "DecisionTreeClassifier",
            "n_classes": self.n_classes,
            "tree": self.tree,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DecisionTreeClassifier":
        return cls(n_classes=data["n_classes"], tree=data["tree"])


class RandomForestClassifier:
    """Bagged Ensemble of CART Decision Trees implemented from scratch in pure Python."""

    def __init__(self, n_estimators=15, max_depth=8, min_samples_split=10, sample_size=60000, n_classes=3, random_state=42, trees=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.sample_size = sample_size
        self.n_classes = n_classes
        self.random_state = random_state
        self.trees = trees or []

    def fit(self, X: list[list[float]], y: list[int]) -> "RandomForestClassifier":
        n = len(X)
        d = len(X[0])
        max_feats = max(1, int(math.sqrt(d)))
        rng = random.Random(self.random_state)
        self.trees = []
        boot_n = min(n, self.sample_size)

        for t in range(self.n_estimators):
            boot_indices = [rng.randrange(n) for _ in range(boot_n)]
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                n_classes=self.n_classes,
                max_features=max_feats,
                random_state=self.random_state + t + 1,
            )
            tree.fit(X, y, indices=boot_indices)
            self.trees.append(tree)
        return self

    def predict_proba_one(self, row: list[float]) -> list[float]:
        k = self.n_classes
        avg = [0.0] * k
        for tree in self.trees:
            p = tree.predict_proba_one(row)
            for c in range(k):
                avg[c] += p[c]
        inv = 1.0 / len(self.trees)
        return [a * inv for a in avg]

    def predict_one(self, row: list[float]) -> int:
        probs = self.predict_proba_one(row)
        return max(range(self.n_classes), key=lambda c: probs[c])

    def predict(self, X: list[list[float]]) -> list[int]:
        return [self.predict_one(row) for row in X]

    def to_dict(self) -> dict:
        return {
            "type": "RandomForestClassifier",
            "n_classes": self.n_classes,
            "trees": [t.to_dict() for t in self.trees],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RandomForestClassifier":
        trees = [DecisionTreeClassifier.from_dict(td) for td in data["trees"]]
        return cls(n_estimators=len(trees), n_classes=data["n_classes"], trees=trees)


MODEL_REGISTRY = {
    "GaussianNaiveBayes": GaussianNaiveBayes,
    "MultinomialLogisticRegression": MultinomialLogisticRegression,
    "DecisionTreeClassifier": DecisionTreeClassifier,
    "RandomForestClassifier": RandomForestClassifier,
}


def save_model_json(filepath: str, model_name: str, model, scaler: StandardScaler, feature_names: list[str], uses_scaler: bool) -> None:
    payload = {
        "model_name": model_name,
        "uses_scaler": uses_scaler,
        "feature_names": feature_names,
        "scaler": scaler.to_dict(),
        "model": model.to_dict(),
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_model_json(filepath: str) -> dict:
    with open(filepath, "r", encoding="utf-8") as f:
        payload = json.load(f)
    scaler = StandardScaler.from_dict(payload["scaler"])
    model_cls = MODEL_REGISTRY[payload["model"]["type"]]
    model = model_cls.from_dict(payload["model"])
    return {
        "model_name": payload["model_name"],
        "uses_scaler": payload["uses_scaler"],
        "feature_names": payload["feature_names"],
        "scaler": scaler,
        "model": model,
    }
