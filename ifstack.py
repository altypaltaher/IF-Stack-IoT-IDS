"""
IF-Stack: An Intuitionistic Fuzzy-Weighted Stacking Ensemble for
Explainable Multi-Class Intrusion Detection in IoT Networks.

Reference implementation accompanying the paper:
  Altyeb Taha, "An Intuitionistic Fuzzy-Weighted Stacking Ensemble for
  Explainable Multi-Class Intrusion Detection in IoT Networks."

The pipeline is strictly leakage-free: every preprocessing step
(imputation, scaling, categorical encoding, fuzzification) is fit on the
training partition only and then applied to the test partition.

Method
------
Each numeric feature x is min-max scaled to [0, 1] on the training data and
treated as a membership degree (mu). From mu we derive five descriptors
based on intuitionistic fuzzy sets (IFS) and interval type-2 fuzzy sets
(IT2FS):

    mu,  nu = 1 - mu**2,  pi = 1 - mu - nu = mu**2 - mu,  mu - delta,  mu + delta

A decision tree is invariant to monotone transforms of a single feature, so
nu and mu +/- delta are redundant for trees; the hesitation pi = mu**2 - mu
is non-monotone and therefore supplies new information.

IF-Stack combines three base learners:
    - XGBoost  on the original features,
    - LightGBM on the original features,
    - IFGB (gradient boosting) on the fuzzy descriptors,
through a logistic-regression meta-learner that also receives the mean
intuitionistic hesitation as an uncertainty weight.

Author: Altyeb Taha
License: MIT
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score)
from scipy import stats

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier
except ImportError:  # pragma: no cover
    LGBMClassifier = None

SEED = 42
DELTA = 0.05


# --------------------------------------------------------------------------- #
# Intuitionistic / interval type-2 fuzzy representation
# --------------------------------------------------------------------------- #
def fuzzy_descriptors(mu: np.ndarray, delta: float = DELTA) -> np.ndarray:
    """Return [nu, pi, mu-delta, mu+delta] for a scaled feature block mu."""
    mu = np.clip(mu, 0.0, 1.0)
    nu = 1.0 - mu ** 2
    pi = 1.0 - mu - nu            # == mu**2 - mu  (non-monotone hesitation)
    return np.hstack([nu, pi, mu - delta, mu + delta])


def mean_hesitation(mu: np.ndarray) -> np.ndarray:
    """Mean intuitionistic hesitation per sample (the fuzzy uncertainty weight)."""
    mu = np.clip(mu, 0.0, 1.0)
    return (mu ** 2 - mu).mean(axis=1, keepdims=True)


# --------------------------------------------------------------------------- #
# Learners
# --------------------------------------------------------------------------- #
def make_xgb(n_classes: int, n_jobs: int = -1):
    if XGBClassifier is None:
        raise ImportError("xgboost is required")
    return XGBClassifier(objective="multi:softprob", num_class=n_classes,
                         eval_metric="mlogloss", tree_method="hist",
                         n_jobs=n_jobs, random_state=SEED, verbosity=0)


def make_lgb(n_jobs: int = -1):
    if LGBMClassifier is None:
        raise ImportError("lightgbm is required")
    return LGBMClassifier(random_state=SEED, n_jobs=n_jobs, verbose=-1)


# --------------------------------------------------------------------------- #
# Leakage-free per-split feature construction
# --------------------------------------------------------------------------- #
def build_split(X_num, X_cat, train_idx, test_idx, n_num):
    """Fit preprocessing on the training rows only; return crisp and fuzzy matrices."""
    med = np.nanmedian(X_num[train_idx], axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Ntr = np.where(np.isnan(X_num[train_idx]), med, X_num[train_idx])
    Nte = np.where(np.isnan(X_num[test_idx]), med, X_num[test_idx])

    if X_cat is not None and X_cat.shape[1] > 0:
        Ctr = np.zeros((len(train_idx), X_cat.shape[1]))
        Cte = np.zeros((len(test_idx), X_cat.shape[1]))
        for j, col in enumerate(X_cat.columns):
            v = X_cat[col].values
            mapping = {k: i for i, k in enumerate(sorted(pd.unique(v[train_idx])))}
            Ctr[:, j] = [mapping[x] for x in v[train_idx]]
            Cte[:, j] = [mapping.get(x, len(mapping)) for x in v[test_idx]]
        base_tr = np.hstack([Ntr, Ctr]); base_te = np.hstack([Nte, Cte])
    else:
        base_tr, base_te = Ntr, Nte

    scaler = MinMaxScaler(clip=True).fit(base_tr)
    btr, bte = scaler.transform(base_tr), scaler.transform(base_te)
    ftr = np.hstack([btr, fuzzy_descriptors(btr[:, :n_num])])
    fte = np.hstack([bte, fuzzy_descriptors(bte[:, :n_num])])
    return btr, bte, ftr, fte


# --------------------------------------------------------------------------- #
# IF-Stack
# --------------------------------------------------------------------------- #
def ifstack_predict(btr, bte, ftr, fte, ytr, n_num, n_classes):
    """Train IF-Stack on one split and return test predictions."""
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof_x = cross_val_predict(make_xgb(n_classes, 1), btr, ytr, cv=skf,
                              method="predict_proba", n_jobs=1)
    oof_l = cross_val_predict(make_lgb(1), btr, ytr, cv=skf,
                              method="predict_proba", n_jobs=1)
    oof_f = cross_val_predict(make_xgb(n_classes, 1), ftr, ytr, cv=skf,
                              method="predict_proba", n_jobs=1)   # IFGB (fuzzy)
    meta_tr = np.hstack([oof_x, oof_l, oof_f, mean_hesitation(btr[:, :n_num])])

    mx = make_xgb(n_classes).fit(btr, ytr)
    ml = make_lgb().fit(btr, ytr)
    mf = make_xgb(n_classes).fit(ftr, ytr)                        # IFGB (fuzzy)
    meta_te = np.hstack([mx.predict_proba(bte), ml.predict_proba(bte),
                         mf.predict_proba(fte), mean_hesitation(bte[:, :n_num])])

    scaler = StandardScaler().fit(meta_tr)
    meta = LogisticRegression(max_iter=2000).fit(scaler.transform(meta_tr), ytr)
    return meta.predict(scaler.transform(meta_te))


def macro_metrics(y_true, y_pred):
    return dict(
        accuracy=accuracy_score(y_true, y_pred) * 100,
        precision=precision_score(y_true, y_pred, average="macro", zero_division=0) * 100,
        recall=recall_score(y_true, y_pred, average="macro", zero_division=0) * 100,
        f1=f1_score(y_true, y_pred, average="macro", zero_division=0) * 100,
    )


# --------------------------------------------------------------------------- #
# Data loading / balancing
# --------------------------------------------------------------------------- #
def load_dataset(csv_path, target, drop=None, cap=1500, min_class=1):
    """Load a tabular IDS CSV, class-balance by per-class capping, split cols."""
    drop = set(drop or []) | {target}
    df = pd.read_csv(csv_path, low_memory=False)
    vc = df[target].value_counts()
    df = df[df[target].isin(vc[vc >= min_class].index)].copy()

    classes = sorted(df[target].unique())
    cmap = {c: i for i, c in enumerate(classes)}
    parts = [df[df[target] == c].sample(min((df[target] == c).sum(), cap),
                                        random_state=SEED) for c in classes]
    sub = pd.concat(parts).reset_index(drop=True)
    y = sub[target].map(cmap).values.astype(int)

    num_cols = [c for c in df.columns if is_numeric_dtype(df[c]) and c not in drop]
    cat_cols = [c for c in df.columns if (not is_numeric_dtype(df[c])) and c not in drop]
    Xn = sub[num_cols].apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan)
    keep = [c for c in num_cols if Xn[c].std(skipna=True) > 0]
    Xnum = Xn[keep].values.astype(float)
    Xcat = (sub[cat_cols].astype(str).replace("-", "MISSING").fillna("MISSING")
            if cat_cols else None)
    return Xnum, Xcat, y, len(keep), classes


# --------------------------------------------------------------------------- #
# Evaluation: IF-Stack + baselines over repeated stratified splits
# --------------------------------------------------------------------------- #
def evaluate(Xnum, Xcat, y, n_num, n_splits=10):
    n_classes = len(np.unique(y))
    scores = {m: [] for m in
              ["XGBoost", "LightGBM", "GBM", "AdaBoost", "IFGB", "IF-Stack"]}
    from sklearn.ensemble import GradientBoostingClassifier, AdaBoostClassifier
    from sklearn.tree import DecisionTreeClassifier

    for i in range(n_splits):
        tr, te = train_test_split(np.arange(len(y)), test_size=0.2,
                                  stratify=y, random_state=1000 + i)
        ytr, yte = y[tr], y[te]
        btr, bte, ftr, fte = build_split(Xnum, Xcat, tr, te, n_num)

        scores["XGBoost"].append(macro_metrics(yte, make_xgb(n_classes).fit(btr, ytr).predict(bte)))
        scores["LightGBM"].append(macro_metrics(yte, make_lgb().fit(btr, ytr).predict(bte)))
        scores["GBM"].append(macro_metrics(yte, GradientBoostingClassifier(random_state=SEED).fit(btr, ytr).predict(bte)))
        ada = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=5, random_state=SEED),
                                 n_estimators=100, random_state=SEED)
        scores["AdaBoost"].append(macro_metrics(yte, ada.fit(btr, ytr).predict(bte)))
        scores["IFGB"].append(macro_metrics(yte, make_xgb(n_classes).fit(ftr, ytr).predict(fte)))
        scores["IF-Stack"].append(macro_metrics(yte, ifstack_predict(btr, bte, ftr, fte, ytr, n_num, n_classes)))
        print(f"  split {i + 1}/{n_splits} done")
    return scores


def summarise(scores):
    print("\nMacro-F1 (mean +/- sd over splits):")
    f1 = {m: np.array([s["f1"] for s in v]) for m, v in scores.items()}
    for m in scores:
        print(f"  {m:10s} {f1[m].mean():6.2f} +/- {f1[m].std():.2f}")
    base = f1["IF-Stack"]
    print("\nIF-Stack vs baselines (delta-F1, paired t-test p):")
    for m in ["XGBoost", "LightGBM", "GBM", "AdaBoost", "IFGB"]:
        d = base - f1[m]
        p = stats.ttest_rel(base, f1[m]).pvalue
        print(f"  vs {m:10s} {d.mean():+5.2f}  p={p:.4f}")


def main():
    ap = argparse.ArgumentParser(description="IF-Stack IoT intrusion detection")
    ap.add_argument("csv", help="path to the dataset CSV")
    ap.add_argument("target", help="name of the label column")
    ap.add_argument("--drop", nargs="*", default=[], help="identifier columns to drop")
    ap.add_argument("--cap", type=int, default=1500, help="per-class sample cap")
    ap.add_argument("--min-class", type=int, default=1, help="drop classes with fewer samples")
    ap.add_argument("--splits", type=int, default=10, help="repeated stratified splits")
    args = ap.parse_args()

    Xnum, Xcat, y, n_num, classes = load_dataset(
        args.csv, args.target, drop=args.drop, cap=args.cap, min_class=args.min_class)
    print(f"Loaded {len(y)} samples, {len(classes)} classes, "
          f"{n_num} numeric + {0 if Xcat is None else Xcat.shape[1]} categorical features.")
    scores = evaluate(Xnum, Xcat, y, n_num, n_splits=args.splits)
    summarise(scores)


if __name__ == "__main__":
    main()
