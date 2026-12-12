"""Core analysis utilities for the production-cut defect project.

The module deliberately relies on NumPy and pandas only.  It implements the
small amount of modelling machinery required by the coursework so every
calculation remains inspectable and reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


SEED = 42


def load_and_clean(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Load Cut.csv, remove exact duplicates and constant input columns."""
    raw = pd.read_csv(path)
    duplicate_rows = int(raw.duplicated().sum())
    clean = raw.drop_duplicates().reset_index(drop=True)
    target = "Y"
    constant_columns = [c for c in clean.columns if c != target and clean[c].nunique() <= 1]
    clean = clean.drop(columns=constant_columns)
    summary = {
        "raw_rows": int(len(raw)),
        "duplicate_rows_removed": duplicate_rows,
        "analysis_rows": int(len(clean)),
        "input_features": int(clean.shape[1] - 1),
        "constant_columns_removed": constant_columns,
        "positive_cases": int(clean[target].sum()),
        "positive_rate": float(clean[target].mean()),
        "missing_values": int(clean.isna().sum().sum()),
    }
    return clean, summary


def stratified_split(y: np.ndarray, test_size: float = 0.2, seed: int = SEED):
    """Return stratified train and test indices using a fixed random seed."""
    rng = np.random.default_rng(seed)
    train, test = [], []
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        rng.shuffle(idx)
        cut = int(round(len(idx) * test_size))
        test.extend(idx[:cut])
        train.extend(idx[cut:])
    return np.array(train), np.array(test)


def standardise_fit(x: np.ndarray):
    """Calculate training-set means and standard deviations for scaling."""
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std == 0] = 1.0
    return mean, std


class LogisticRegressionGD:
    """Binary logistic regression trained by weighted gradient descent."""

    def __init__(self, learning_rate=0.08, epochs=3500, l2=0.02):
        self.learning_rate, self.epochs, self.l2 = learning_rate, epochs, l2

    def fit(self, x: np.ndarray, y: np.ndarray):
        """Estimate class-weighted coefficients from the training records."""
        xb = np.column_stack([np.ones(len(x)), x])
        self.weights = np.zeros(xb.shape[1])
        counts = np.bincount(y.astype(int))
        sample_w = np.where(y == 1, len(y) / (2 * counts[1]), len(y) / (2 * counts[0]))
        for _ in range(self.epochs):
            score = np.clip(xb @ self.weights, -30, 30)
            prob = 1 / (1 + np.exp(-score))
            grad = xb.T @ ((prob - y) * sample_w) / len(y)
            grad[1:] += self.l2 * self.weights[1:] / len(y)
            self.weights -= self.learning_rate * grad
        return self

    def predict_proba(self, x):
        """Return the estimated probability of the defect class for each row."""
        xb = np.column_stack([np.ones(len(x)), x])
        return 1 / (1 + np.exp(-np.clip(xb @ self.weights, -30, 30)))


class GaussianNB:
    """Gaussian naive Bayes with class priors estimated from training data."""

    def fit(self, x, y):
        """Estimate class priors and feature distributions from training data."""
        self.classes = np.unique(y)
        self.mean = np.vstack([x[y == c].mean(axis=0) for c in self.classes])
        self.var = np.vstack([x[y == c].var(axis=0) + 1e-8 for c in self.classes])
        self.prior = np.array([(y == c).mean() for c in self.classes])
        return self

    def predict_proba(self, x):
        """Return posterior probabilities for the defect class."""
        logs = []
        for i in range(2):
            ll = -0.5 * np.sum(np.log(2 * np.pi * self.var[i]) + (x - self.mean[i]) ** 2 / self.var[i], axis=1)
            logs.append(ll + np.log(self.prior[i]))
        logs = np.column_stack(logs)
        logs -= logs.max(axis=1, keepdims=True)
        probs = np.exp(logs)
        return probs[:, 1] / probs.sum(axis=1)


@dataclass
class Node:
    probability: float
    feature: int | None = None
    threshold: float | None = None
    left: "Node | None" = None
    right: "Node | None" = None


class DecisionTree:
    """Compact CART classifier used as the base learner of the random forest."""

    def __init__(self, max_depth=7, min_leaf=12, max_features=None, seed=SEED):
        self.max_depth, self.min_leaf = max_depth, min_leaf
        self.max_features, self.rng = max_features, np.random.default_rng(seed)

    @staticmethod
    def _gini(y):
        if len(y) == 0:
            return 0.0
        p = y.mean()
        return 2 * p * (1 - p)

    def fit(self, x, y):
        """Grow one decision tree from the supplied training sample."""
        self.root = self._build(x, y, 0)
        return self

    def _build(self, x, y, depth):
        """Recursively select splits that reduce weighted Gini impurity."""
        node = Node(float(y.mean()))
        if depth >= self.max_depth or len(y) < 2 * self.min_leaf or y.min() == y.max():
            return node
        n_features = x.shape[1]
        m = self.max_features or max(1, int(math.sqrt(n_features)))
        candidates = self.rng.choice(n_features, min(m, n_features), replace=False)
        parent = self._gini(y)
        best = (0.0, None, None, None)
        for j in candidates:
            qs = np.unique(np.quantile(x[:, j], np.linspace(0.1, 0.9, 9)))
            for threshold in qs:
                left = x[:, j] <= threshold
                nl, nr = int(left.sum()), int((~left).sum())
                if nl < self.min_leaf or nr < self.min_leaf:
                    continue
                impurity = (nl * self._gini(y[left]) + nr * self._gini(y[~left])) / len(y)
                gain = parent - impurity
                if gain > best[0]:
                    best = (gain, j, float(threshold), left)
        if best[1] is None:
            return node
        _, j, threshold, left = best
        node.feature, node.threshold = j, threshold
        node.left = self._build(x[left], y[left], depth + 1)
        node.right = self._build(x[~left], y[~left], depth + 1)
        return node

    def predict_proba(self, x):
        """Traverse the fitted tree and return leaf defect probabilities."""
        out = np.empty(len(x))
        for i, row in enumerate(x):
            node = self.root
            while node.feature is not None:
                node = node.left if row[node.feature] <= node.threshold else node.right
            out[i] = node.probability
        return out


class RandomForest:
    """Bootstrap aggregation of randomly decorrelated CART trees."""

    def __init__(self, n_trees=120, max_depth=7, min_leaf=12, seed=SEED):
        self.n_trees, self.max_depth, self.min_leaf, self.seed = n_trees, max_depth, min_leaf, seed

    def fit(self, x, y):
        """Fit bootstrap decision trees using reproducible random seeds."""
        rng = np.random.default_rng(self.seed)
        self.trees = []
        for i in range(self.n_trees):
            idx = rng.integers(0, len(y), len(y))
            tree = DecisionTree(self.max_depth, self.min_leaf, seed=self.seed + i)
            self.trees.append(tree.fit(x[idx], y[idx]))
        return self

    def predict_proba(self, x):
        """Average probabilities across all fitted decision trees."""
        return np.mean([tree.predict_proba(x) for tree in self.trees], axis=0)


def roc_auc(y, score):
    """Compute ROC-AUC using the probability-of-correct-ranking definition."""
    pos, neg = score[y == 1], score[y == 0]
    return float((sum((p > neg).sum() + 0.5 * (p == neg).sum() for p in pos)) / (len(pos) * len(neg)))


def average_precision(y, score):
    """Compute average precision from labels ordered by predicted risk."""
    order = np.argsort(-score)
    ys = y[order]
    precision = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    return float((precision * ys).sum() / max(1, ys.sum()))


def metrics(y, score, threshold=0.5):
    """Calculate classification metrics and confusion-matrix counts."""
    pred = (score >= threshold).astype(int)
    tp, tn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    fp, fn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {"accuracy": (tp + tn) / len(y), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(1e-12, precision + recall),
            "roc_auc": roc_auc(y, score), "pr_auc": average_precision(y, score),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def permutation_importance(model, x, y, names, repeats=8):
    """Measure feature importance as the drop in test ROC-AUC after shuffling."""
    rng = np.random.default_rng(SEED)
    baseline = roc_auc(y, model.predict_proba(x))
    values = []
    for j, name in enumerate(names):
        drops = []
        for _ in range(repeats):
            altered = x.copy()
            rng.shuffle(altered[:, j])
            drops.append(baseline - roc_auc(y, model.predict_proba(altered)))
        values.append((name, float(np.mean(drops)), float(np.std(drops))))
    return sorted(values, key=lambda z: z[1], reverse=True)


def _font(size=24, bold=False):
    """Load an available TrueType font for generated result figures."""
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def bar_chart(labels, values, path, title, xlabel, colour="#146C94"):
    """Create a clean horizontal bar chart with Pillow."""
    w, h = 1500, 850
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    d.text((70, 35), title, font=_font(36, True), fill="#172B4D")
    left, top, right, bottom = 420, 130, 1420, 750
    maxv = max(values) * 1.12 if max(values) > 0 else 1
    for i, (label, val) in enumerate(zip(labels, values)):
        y = top + i * ((bottom - top) / len(labels))
        bh = min(54, (bottom - top) / len(labels) * 0.62)
        d.text((60, y), str(label)[:42], font=_font(22), fill="#263238")
        x2 = left + (right - left) * val / maxv
        d.rounded_rectangle((left, y, x2, y + bh), radius=8, fill=colour)
        d.text((x2 + 12, y + 8), f"{val:.3f}", font=_font(20, True), fill="#263238")
    d.line((left, bottom + 20, right, bottom + 20), fill="#90A4AE", width=2)
    d.text((left, bottom + 45), xlabel, font=_font(22), fill="#455A64")
    img.save(path)


def save_outputs(data_path: str | Path, output_dir: str | Path):
    """Run the end-to-end experiment and save metrics, tables and figures."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    data, summary = load_and_clean(data_path)
    names = [c for c in data.columns if c != "Y"]
    x, y = data[names].to_numpy(float), data["Y"].to_numpy(int)
    train, test = stratified_split(y)
    mean, std = standardise_fit(x[train])
    xtr, xte = (x[train] - mean) / std, (x[test] - mean) / std
    ytr, yte = y[train], y[test]

    prevalence_score = np.full(len(yte), ytr.mean())
    models = {
        "Prevalence baseline": None,
        "Logistic regression": LogisticRegressionGD().fit(xtr, ytr),
        "Gaussian naive Bayes": GaussianNB().fit(xtr, ytr),
        "Random forest": RandomForest().fit(xtr, ytr),
    }
    scores, rows = {}, []
    for name, model in models.items():
        score = prevalence_score if model is None else model.predict_proba(xte)
        scores[name] = score
        rows.append({"model": name, **metrics(yte, score)})
    results = pd.DataFrame(rows)
    results.to_csv(out / "model_metrics.csv", index=False)

    forest = models["Random forest"]
    importance = permutation_importance(forest, xte, yte, names)
    pd.DataFrame(importance, columns=["feature", "mean_auc_drop", "std_auc_drop"]).to_csv(out / "permutation_importance.csv", index=False)

    grouped = data.groupby("Y")[names].mean().T
    grouped.columns = ["non_defect_mean", "defect_mean"]
    grouped["standardised_mean_difference"] = (grouped.defect_mean - grouped.non_defect_mean) / data[names].std()
    grouped.sort_values("standardised_mean_difference", key=np.abs, ascending=False).to_csv(out / "class_mean_comparison.csv")

    bar_chart(results.model.tolist()[1:], results.pr_auc.tolist()[1:], out / "model_pr_auc.png",
              "Model comparison on the held-out test set", "PR-AUC (higher is better)")
    top = importance[:8]
    bar_chart([z[0] for z in top][::-1], [max(0, z[1]) for z in top][::-1], out / "feature_importance.png",
              "Most influential production variables", "Mean decrease in ROC-AUC after permutation", "#E07A5F")
    bar_chart(["Non-defect", "Defect"], [1 - summary["positive_rate"], summary["positive_rate"]], out / "class_balance.png",
              "Class distribution after data cleaning", "Share of records", "#3D9970")

    payload = {"data_summary": summary, "train_rows": int(len(train)), "test_rows": int(len(test)),
               "metrics": rows, "top_features": [dict(feature=a, mean_auc_drop=b, std_auc_drop=c) for a, b, c in importance[:10]]}
    (out / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
