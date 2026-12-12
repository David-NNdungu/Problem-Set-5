"""Preprocessing, prediction metrics, and assumption-based retention values."""
from __future__ import annotations

import json
from typing import Any
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
    f1_score, log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

class TrainingRows(BaseEstimator, TransformerMixin):
    """Record row identities at fit time without changing the predictors."""
    def fit(self, X: pd.DataFrame, y: Any = None) -> TrainingRows:
        if not isinstance(X, pd.DataFrame) or not X.index.is_unique:
            raise ValueError("Use a DataFrame with unique customer indices.")
        self.fit_indices_ = frozenset(X.index)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X

def build_pipeline(numeric: list[str], categorical: list[str], family: str = "logistic",
                   random_state: int = 42, **estimator_params: Any) -> Pipeline:
    """Return an unfitted pipeline; pass the whole pipeline to CV, never its output."""
    numeric_steps = Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())])
    categorical_steps = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    prep = ColumnTransformer([("num", numeric_steps, numeric),
                              ("cat", categorical_steps, categorical)])
    if family == "logistic":
        estimator = LogisticRegression(max_iter=1500, random_state=random_state,
                                       **estimator_params)
    elif family == "forest":
        estimator = RandomForestClassifier(random_state=random_state, n_jobs=2,
                                           **estimator_params)
    else:
        raise ValueError("family must be logistic or forest")
    return Pipeline([("rows", TrainingRows()), ("prep", prep), ("model", estimator)])

def assert_train_only(model: Pipeline, X_train: pd.DataFrame,
                      X_test: pd.DataFrame) -> None:
    """Fail if fitted row identities or preprocessing statistics include other rows.

    This checks the supplied raw training data against this pipeline's fitted state.
    It does not certify arbitrary preprocessing performed outside this API.
    """
    assert set(X_train.index).isdisjoint(X_test.index), "Train/test rows overlap"
    assert model.named_steps["rows"].fit_indices_ == frozenset(X_train.index), "Fit rows leaked"
    prep = model.named_steps["prep"]
    columns = next(cols for name, _, cols in prep.transformers_ if name == "num")
    num = prep.named_transformers_["num"]
    expected = X_train[columns].median().to_numpy()
    assert np.allclose(num.named_steps["impute"].statistics_, expected), "Imputer leaked"
    imputed = num.named_steps["impute"].transform(X_train[columns])
    assert np.allclose(num.named_steps["scale"].mean_, imputed.mean(axis=0)), "Scaler leaked"
    assert np.all(np.asarray(num.named_steps["scale"].n_samples_seen_) == len(X_train)), "Scaler rows leaked"

def calibration_table(y: Any, probability: Any, bins: int = 10) -> pd.DataFrame:
    """Return fixed-width calibration bins, omitting empty bins."""
    frame = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(probability)})
    frame["bin"] = np.minimum((frame.p * bins).astype(int), bins - 1)
    return frame.groupby("bin").agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))

def evaluate(model: Any, X: pd.DataFrame, y: Any) -> dict[str, float]:
    """Compute held-out classification, ranking, probability, and calibration metrics."""
    y = np.asarray(y)
    p = model.predict_proba(X)[:, 1]
    pred = p >= 0.5
    cal = calibration_table(y, p)
    k = max(1, int(np.ceil(0.1 * len(y))))
    ids = np.argsort(-p, kind="stable")[:k]
    return {"n": int(len(y)), "prevalence": float(y.mean()),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p)),
        "ece": float(np.average(abs(cal.predicted-cal.observed), weights=cal.n)),
        "top_decile_precision": float(y[ids].mean()),
        "top_decile_lift": float(y[ids].mean()/y.mean())}

def targeting_value(model: Any, X: pd.DataFrame, y: Any, cost: float,
                    depth: float, save_rate: float) -> dict[str, float]:
    """Value a risk policy under the growth team's assumed save rate.

    Put the retained contribution per saved customer in X.attrs['retained_margin'].
    Cost is charged to everyone targeted. y supplies an observed-outcome scenario;
    randomized-treatment outcomes are NOT untreated potential outcomes. This is
    assumption-based arithmetic, not an estimated causal policy value.
    """
    if not (0 < depth <= 1 and 0 <= save_rate <= 1 and cost >= 0):
        raise ValueError("Invalid depth, save_rate, or cost")
    margin = float(X.attrs["retained_margin"])
    k = max(1, int(np.ceil(depth*len(X))))
    ids = np.argsort(-model.predict_proba(X)[:, 1], kind="stable")[:k]
    expected_saves = float(np.asarray(y)[ids].sum()*save_rate)
    gross = expected_saves*margin
    return {"depth": depth, "targeted": k, "expected_saves": expected_saves,
            "gross_retained_margin": gross, "discount_spend": k*cost,
            "net_retained_margin": gross-k*cost}

def main() -> None:
    """Demonstrate fitting, held-out evaluation, value, and a rejected leak."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"usage": rng.normal(size=1200),
                      "plan": rng.choice(["monthly", "annual"], 1200)})
    y = rng.binomial(1, 1/(1+np.exp(1+X.usage)))
    train, test = train_test_split(np.arange(len(X)), random_state=42, stratify=y)
    model = build_pipeline(["usage"], ["plan"]).fit(X.iloc[train], y[train])
    assert_train_only(model, X.iloc[train], X.iloc[test])
    X_test = X.iloc[test].copy()
    X_test.attrs["retained_margin"] = 120.0
    print(json.dumps(evaluate(model, X_test, y[test]), indent=2))
    print(targeting_value(model, X_test, y[test], cost=5, depth=.1, save_rate=.25))
    # Contaminate only the preprocessing, keeping the row recorder unchanged.
    model.named_steps["prep"].fit(X, y)
    try:
        assert_train_only(model, X.iloc[train], X.iloc[test])
    except AssertionError as error:
        print("Deliberate preprocessing leak rejected:", error)
    else:
        raise AssertionError("The leakage assertion failed to detect contamination")

if __name__ == "__main__":
    main()
