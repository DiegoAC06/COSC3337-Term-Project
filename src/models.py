from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data import target
from src.features import buildPreprocessor, featureColumns
from src.splits import randomSeed

modelNames = ("logreg", "tree", "mlp")

paramGrids = {
    "logreg": {"model__C": [0.01, 0.1, 1.0, 10.0]},
    "tree": {"model__max_depth": [4, 6, 8, 12], "model__min_samples_leaf": [20, 50, 100]},
    "mlp": {"model__hidden_layer_sizes": [(32, 32), (64, 32), (64, 64)], "model__alpha": [1e-4, 1e-3, 1e-2]},
}

# filled in by the tuning notebooks
bestParams = {
    "mlp": {"model__alpha": 0.001, "model__hidden_layer_sizes": (32, 32)},
    "logreg": {"model__C": 10.0},
    "tree": {"model__max_depth": 12, "model__min_samples_leaf": 50},
}


def baseModel(modelName):
    if modelName == "logreg":
        return LogisticRegression(max_iter=2000, random_state=randomSeed)
    if modelName == "tree":
        return DecisionTreeClassifier(random_state=randomSeed)
    if modelName == "mlp":
        return MLPClassifier(early_stopping=True, validation_fraction=0.1, n_iter_no_change=10,
                             max_iter=300, random_state=randomSeed)
    raise ValueError(f"unknown model {modelName!r}, expected one of {modelNames}")


def makePipeline(modelName, featureSet, **params):
    pipeline = Pipeline([("prep", buildPreprocessor(featureSet)), ("model", baseModel(modelName))])
    return pipeline.set_params(**params)


def tune(modelName, featureSet, trainDf, paramGrid=None, nJobs=-1):
    if (trainDf["fold"] < 0).any():
        raise ValueError("fold is -1 for some rows, tune only on the training split")
    search = GridSearchCV(makePipeline(modelName, featureSet), paramGrid or paramGrids[modelName],
                          scoring="f1_macro", cv=PredefinedSplit(trainDf["fold"]), refit=True, n_jobs=nJobs)
    return search.fit(trainDf[featureColumns(featureSet)], trainDf[target])
