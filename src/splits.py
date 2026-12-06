import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data import repoRoot, target

randomSeed = 3337
splitsPath = repoRoot / "data/processed/splits.csv"
splitNames = ("train", "validation", "test")


def makeSplits(df, seed=randomSeed):
    ids = df["case_id"].to_numpy()
    labels = df[target].to_numpy()
    restIds, testIds, restLabels, _ = train_test_split(
        ids, labels, test_size=0.15, stratify=labels, random_state=seed)
    trainIds, valIds, trainLabels, _ = train_test_split(
        restIds, restLabels, test_size=0.15 / 0.85, stratify=restLabels, random_state=seed)

    folds = pd.Series(-1, index=trainIds)
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (_, foldIdx) in enumerate(kfold.split(trainIds, trainLabels)):
        folds.iloc[foldIdx] = fold

    splits = pd.concat([
        pd.DataFrame({"case_id": trainIds, "split": "train", "fold": folds.to_numpy()}),
        pd.DataFrame({"case_id": valIds, "split": "validation", "fold": -1}),
        pd.DataFrame({"case_id": testIds, "split": "test", "fold": -1}),
    ])
    splits["fold"] = splits["fold"].astype("int64")
    return splits.sort_values("case_id").reset_index(drop=True)


def saveSplits(splits, path=splitsPath):
    path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(path, index=False)


def loadSplits(path=splitsPath):
    return pd.read_csv(path, dtype={"case_id": str, "split": str, "fold": "int64"})


def attachSplits(df, splits):
    tableIds = set(df["case_id"])
    splitIds = set(splits["case_id"])
    if tableIds != splitIds:
        raise ValueError(
            f"case_id mismatch: {len(tableIds - splitIds)} in table but not in splits, "
            f"{len(splitIds - tableIds)} in splits but not in table")
    return df.merge(splits[["case_id", "split", "fold"]], on="case_id", how="left", validate="one_to_one")


def getSplit(df, name, allowTest=False):
    if name not in splitNames:
        raise ValueError(f"unknown split {name!r}, expected one of {splitNames}")
    if name == "test" and not allowTest:
        raise ValueError("the test set is held out, pass allowTest=True only for the final evaluation")
    return df[df["split"] == name].reset_index(drop=True)
