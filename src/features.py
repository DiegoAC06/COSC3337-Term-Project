from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

leakageColumns = frozenset({
    "case_id", "sentence_raw", "sentence_type", "sentence_days",
    "log_sentence_days", "custodial", "severity3",
})

offenseCategorical = ["level", "offense_group", "court", "race", "ethnicity", "sex"]
offenseNumeric = ["log_bond", "age_at_offense"]

featureSets = {
    "full": {
        "categorical": offenseCategorical + ["counsel_group"],
        "numeric": offenseNumeric + ["log_zip_income"],
    },
    "no_ses": {
        "categorical": offenseCategorical,
        "numeric": offenseNumeric,
    },
}


def featureColumns(featureSet):
    if featureSet not in featureSets:
        raise ValueError(f"unknown feature set {featureSet!r}, expected one of {list(featureSets)}")
    spec = featureSets[featureSet]
    return spec["categorical"] + spec["numeric"]


def buildPreprocessor(featureSet):
    featureColumns(featureSet)
    spec = featureSets[featureSet]
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("categorical", categorical, spec["categorical"]),
        ("numeric", numeric, spec["numeric"]),
    ], remainder="drop")
