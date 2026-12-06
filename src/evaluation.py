import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from src.data import classes

labels = list(classes)
quartileLabels = ["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]
smallGroup = 100


def toArrays(yTrue, yPred):
    yTrue = np.asarray(yTrue, dtype=object)
    yPred = np.asarray(yPred, dtype=object)
    if len(yTrue) != len(yPred):
        raise ValueError(f"length mismatch: {len(yTrue)} true labels, {len(yPred)} predictions")
    for name, y in (("yTrue", yTrue), ("yPred", yPred)):
        bad = set(y) - set(labels)
        if bad:
            raise ValueError(f"{name} has labels outside {labels}: {sorted(map(str, bad))}")
    return yTrue, yPred


def overallMetrics(yTrue, yPred):
    yTrue, yPred = toArrays(yTrue, yPred)
    return {
        "n": len(yTrue),
        "accuracy": accuracy_score(yTrue, yPred),
        "balanced_accuracy": balanced_accuracy_score(yTrue, yPred),
        "macro_f1": f1_score(yTrue, yPred, average="macro", labels=labels, zero_division=0),
    }


def perClassMetrics(yTrue, yPred):
    yTrue, yPred = toArrays(yTrue, yPred)
    precision, recall, f1, support = precision_recall_fscore_support(
        yTrue, yPred, labels=labels, zero_division=0)
    return pd.DataFrame({"precision": precision, "recall": recall, "f1": f1, "support": support},
                        index=labels)


def slicedMetrics(yTrue, yPred, groups):
    yTrue, yPred = toArrays(yTrue, yPred)
    groups = pd.Series(np.asarray(groups, dtype=object)).fillna("MISSING").astype(str).to_numpy()
    if len(groups) != len(yTrue):
        raise ValueError(f"length mismatch: {len(yTrue)} labels, {len(groups)} groups")
    rows = {}
    for group in sorted(set(groups)):
        mask = groups == group
        # small groups often miss a class
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
            warnings.filterwarnings("ignore", message="A single label was found")
            row = overallMetrics(yTrue[mask], yPred[mask])
        row["actual_prison_rate"] = np.mean(yTrue[mask] == "PRISON")
        row["predicted_prison_rate"] = np.mean(yPred[mask] == "PRISON")
        row["small"] = row["n"] < smallGroup
        rows[group] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def incomeQuartile(values, trainValues):
    cuts = trainValues.quantile([0.25, 0.5, 0.75]).to_list()
    return pd.cut(values, bins=[-np.inf, *cuts, np.inf], labels=quartileLabels, right=True)


def plotConfusionMatrix(yTrue, yPred, title):
    yTrue, yPred = toArrays(yTrue, yPred)
    # rows add up to 1
    matrix = confusion_matrix(yTrue, yPred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                    color="white" if matrix[i, j] > 0.5 else "black")
    fig.tight_layout()
    return fig


bootMetrics = {
    "macro_f1": lambda t, p: f1_score(t, p, average="macro", labels=labels, zero_division=0),
    "balanced_accuracy": balanced_accuracy_score,
}


def bootMetric(metric):
    if metric not in bootMetrics:
        raise ValueError(f"unknown metric {metric!r}, expected one of {list(bootMetrics)}")
    return bootMetrics[metric]


def percentileCi(scores, level):
    lo, hi = np.quantile(scores, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def bootstrapCi(yTrue, yPred, metric="macro_f1", nBoot=1000, seed=3337, level=0.95):
    score = bootMetric(metric)
    yTrue, yPred = toArrays(yTrue, yPred)
    draws = np.random.default_rng(seed).integers(0, len(yTrue), size=(nBoot, len(yTrue)))
    return percentileCi([score(yTrue[idx], yPred[idx]) for idx in draws], level)


def bootstrapDiffCi(yTrue, yPredA, yPredB, metric="macro_f1", nBoot=1000, seed=3337, level=0.95):
    score = bootMetric(metric)
    yTrue, yPredA = toArrays(yTrue, yPredA)
    _, yPredB = toArrays(yTrue, yPredB)
    draws = np.random.default_rng(seed).integers(0, len(yTrue), size=(nBoot, len(yTrue)))
    # same rows for both models
    diffs = [score(yTrue[idx], yPredA[idx]) - score(yTrue[idx], yPredB[idx]) for idx in draws]
    return percentileCi(diffs, level)


def evaluate(yTrue, yPred, slices=None):
    return {
        "overall": overallMetrics(yTrue, yPred),
        "per_class": perClassMetrics(yTrue, yPred),
        "slices": {name: slicedMetrics(yTrue, yPred, groups) for name, groups in (slices or {}).items()},
    }
