"""
The three traditional-ML classifiers from the paper, and how we score them.

Barchi et al. use Decision Tree, SVM and a small Multilayer Perceptron on the
five CyMorph numbers. Architecture details taken from the paper:

  * Decision Tree -- CART ("the simplest solution", and they pick it for the
    published catalogue on Occam's-razor grounds since all three tie)
  * SVM           -- RBF kernel, features standardised first
  * MLP           -- three hidden layers of 44 / 88 / 22 neurons, ReLU
                     (Section 4, "Our final NN configuration")

On scoring: the paper's headline number is Overall Accuracy, so we report it.
But we also report BALANCED accuracy and per-class precision/recall/F1, because
accuracy alone is misleading the moment classes are unbalanced -- which is the
paper's own Section 6.2 warning. Always read the balanced number too.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config

SEED = config.RANDOM_SEED


def build_models(include_extras: bool = True) -> dict:
    """The classifiers to compare.

    The three from the paper, plus two references that cost nothing and stop us
    fooling ourselves:

      * `Baseline` always predicts the most common class. If a real model can't
        beat this, it has learned nothing. On Barchi's 87%-spiral sample this
        dummy scores 87% -- the single most important sanity check in the paper.
      * `RandomForest` is a modern, better Decision Tree. Not in the paper. It
        tells us how much the paper left on the table with 2011-era tooling.
    """
    models = {
        # A shallow tree stays readable -- you can print the actual if-then rules,
        # which is the whole selling point of this pipeline over the CNN.
        "DecisionTree": DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=20, random_state=SEED),

        # SVM needs features on comparable scales, hence the scaler.
        "SVM": Pipeline([
            ("scale", StandardScaler()),
            ("svc", SVC(kernel="rbf", C=10.0, gamma="scale",
                        probability=True, random_state=SEED)),
        ]),

        # The paper's exact architecture.
        "MLP": Pipeline([
            ("scale", StandardScaler()),
            ("mlp", MLPClassifier(hidden_layer_sizes=(44, 88, 22),
                                  activation="relu", max_iter=2000,
                                  early_stopping=True, n_iter_no_change=25,
                                  random_state=SEED)),
        ]),
    }
    if include_extras:
        models["Baseline(majority)"] = DummyClassifier(strategy="most_frequent")
        models["RandomForest"] = RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    return models


def evaluate(y_true, y_pred, y_proba=None, class_names=None) -> dict:
    """Every number we report for one trained model."""
    n_classes = len(np.unique(y_true))
    class_names = class_names or [str(c) for c in np.unique(y_true)]

    out = {
        "OA": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "n_test": len(y_true),
    }

    # AUC: only meaningful for two classes, where the paper reports it.
    if y_proba is not None:
        try:
            if n_classes == 2:
                out["AUC"] = roc_auc_score(y_true, y_proba[:, 1])
            else:
                out["AUC_ovr"] = roc_auc_score(y_true, y_proba,
                                               multi_class="ovr",
                                               average="macro")
        except Exception:
            pass

    rep = classification_report(y_true, y_pred, output_dict=True,
                                zero_division=0)
    for i, name in enumerate(class_names):
        key = str(i)
        if key in rep:
            out[f"P_{name}"] = rep[key]["precision"]
            out[f"R_{name}"] = rep[key]["recall"]
            out[f"F1_{name}"] = rep[key]["f1-score"]

    out["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    return out


def train_and_evaluate(X_train, y_train, X_test, y_test,
                       models=None, class_names=None) -> tuple[pd.DataFrame, dict]:
    """Fit every model and collect the scores in one table.

    Returns (scores table, {name: fitted model}) so callers can reuse the
    fitted objects for plots or for the ensemble experiment.
    """
    models = models or build_models()
    rows, fitted = [], {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
        res = evaluate(y_test, y_pred, proba, class_names)
        res["model"] = name
        rows.append(res)
        fitted[name] = model

    table = pd.DataFrame(rows)
    cols = ["model", "OA", "balanced_accuracy", "f1_macro"]
    cols += [c for c in table.columns if c.startswith("AUC")]
    cols += [c for c in table.columns if c[:2] in ("P_", "R_") or c.startswith("F1_")]
    cols += ["n_test"]
    table = table[[c for c in cols if c in table.columns]]
    return table, fitted


def roc_data(model, X_test, y_test):
    """False/true positive rates and AUC, for the two-class ROC plot."""
    if not hasattr(model, "predict_proba"):
        return None
    p = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, p)
    return fpr, tpr, roc_auc_score(y_test, p)


def tree_rules(model, feature_names, max_depth=3) -> str:
    """Print the Decision Tree's actual if-then rules.

    This is worth doing at least once and putting in the report: it is the one
    place where you can read, in plain arithmetic, exactly what the model
    learned. A CNN cannot give you this.
    """
    from sklearn.tree import export_text
    tree = model
    if isinstance(model, Pipeline):
        tree = model[-1]
    return export_text(tree, feature_names=list(feature_names),
                       max_depth=max_depth, decimals=3)
