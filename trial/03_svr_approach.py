"""
trial/03_svr_approach.py — Support Vector Regression
======================================================

Rationale
---------
SVR with RBF kernel is one of the most robust small-data regression methods:

1. **Maximum margin principle** — SVR minimises structural risk (Vapnik-Chervonenkis
   bound), which is tightly controlled even with 39–56 training samples.

2. **Kernel trick** — RBF kernel implicitly maps to infinite-dimensional feature
   space, enabling non-linear biophysical relationships.

3. **Epsilon-insensitive loss** — ignores small errors, preventing overfitting to
   noisy efficiency measurements.

4. **Proven for small biological datasets** — SVMs are standard in proteomics and
   structural biology where n << p.

Hyperparameters:
  - C (regularisation strength): tried [0.1, 1.0, 10, 100]
  - epsilon (tube width): tried [0.01, 0.1, 0.5, 1.0]
  - kernel: RBF (default γ = 'scale')
  - Selected by inner LOFO-CV

Feature selection: same ElasticNet-inside-fold as GP experiment.

Target: log(pe_efficiency + 0.5) — same as GP experiment.

Run from trial/:
    python 03_svr_approach.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.linear_model import ElasticNet
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings("ignore")

from utils import (load_data, compute_cls, lofo_splits, save_results,
                   print_leaderboard)

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
LOG_SHIFT = 0.5
RESULTS   = []

# ─────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────
X, y_active, y_eff, families, rt_names, feature_names = load_data()
y_log = np.log(y_eff + LOG_SHIFT)

print(f"Dataset: {len(rt_names)} RTs | {y_active.sum()} active | {X.shape[1]} features")


# ─────────────────────────────────────────────
# Feature selection (ElasticNet, inner LOFO)
# ─────────────────────────────────────────────

def select_features(X_train, y_train, families_train, min_feats=3):
    """ElasticNet with inner LOFO-CV for alpha/l1_ratio selection."""
    alphas    = [0.1, 0.3, 0.5, 1.0, 2.0]
    l1_ratios = [0.5, 0.7, 0.9]

    imp = SimpleImputer(strategy="median")
    sc  = StandardScaler()
    Xsc = sc.fit_transform(imp.fit_transform(X_train))
    inner_fams = sorted(set(families_train))

    best_score, best_mask = -np.inf, None

    for alpha in alphas:
        for l1 in l1_ratios:
            en = ElasticNet(alpha=alpha, l1_ratio=l1, max_iter=10000)
            en.fit(Xsc, y_train)
            mask = np.abs(en.coef_) > 1e-8
            if mask.sum() < min_feats:
                continue

            inner_preds = np.full(len(y_train), np.nan)
            for ifam in inner_fams:
                ite = families_train == ifam
                itr = ~ite
                if ite.sum() == 0 or itr.sum() < 5:
                    continue
                imp2 = SimpleImputer(strategy="median")
                sc2  = StandardScaler()
                Xtr  = sc2.fit_transform(imp2.fit_transform(X_train[itr][:, mask]))
                Xte  = sc2.transform(imp2.transform(X_train[ite][:, mask]))
                svr  = SVR(kernel="rbf", C=1.0, epsilon=0.1)
                svr.fit(Xtr, y_train[itr])
                inner_preds[ite] = svr.predict(Xte)

            valid = ~np.isnan(inner_preds)
            if valid.sum() < 10:
                continue
            rho, _ = spearmanr(inner_preds[valid], y_train[valid])
            score  = rho if not np.isnan(rho) else -1

            if score > best_score:
                best_score, best_mask = score, mask.copy()

    if best_mask is None or best_mask.sum() < min_feats:
        en = ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=10000)
        imp2 = SimpleImputer(strategy="median")
        sc2  = StandardScaler()
        Xsc2 = sc2.fit_transform(imp2.fit_transform(X_train))
        en.fit(Xsc2, y_train)
        top  = np.argsort(-np.abs(en.coef_))[:9]
        best_mask = np.zeros(X_train.shape[1], dtype=bool)
        best_mask[top] = True

    return best_mask


# ─────────────────────────────────────────────
# Inner LOFO hyperparameter search for SVR
# ─────────────────────────────────────────────

def select_svr_params(X_train, y_train, families_train):
    """Find best C and epsilon for SVR via inner LOFO-CV."""
    Cs       = [0.1, 1.0, 10.0, 50.0, 100.0]
    epsilons = [0.01, 0.05, 0.1, 0.5, 1.0]
    inner_fams = sorted(set(families_train))

    best_score, best_C, best_eps = -np.inf, 1.0, 0.1

    for C in Cs:
        for eps in epsilons:
            inner_preds = np.full(len(y_train), np.nan)
            for ifam in inner_fams:
                ite = families_train == ifam
                itr = ~ite
                if ite.sum() == 0 or itr.sum() < 5:
                    continue
                svr = SVR(kernel="rbf", C=C, epsilon=eps)
                svr.fit(X_train[itr], y_train[itr])
                inner_preds[ite] = svr.predict(X_train[ite])

            valid = ~np.isnan(inner_preds)
            if valid.sum() < 10:
                continue
            rho, _ = spearmanr(inner_preds[valid], y_train[valid])
            score  = rho if not np.isnan(rho) else -1

            if score > best_score:
                best_score, best_C, best_eps = score, C, eps

    return best_C, best_eps


# ─────────────────────────────────────────────
# Main LOFO loop
# ─────────────────────────────────────────────

print("\n" + "="*60)
print("SVR + ElasticNet Feature Selection (log target)")
print("="*60)

final_preds = np.zeros(len(y_active))

for fold_idx, (fam, train_mask, test_mask) in enumerate(lofo_splits(families)):
    X_tr, X_te = X[train_mask], X[test_mask]
    y_tr = y_log[train_mask]
    fams_tr = families[train_mask]
    n_active_te = y_active[test_mask].sum()

    print(f"\nFold {fold_idx+1}/7: Hold out {fam} "
          f"({test_mask.sum()} RTs, {n_active_te} active)")

    # Feature selection
    feat_mask = select_features(X_tr, y_tr, fams_tr)
    sel_names = [feature_names[i] for i, m in enumerate(feat_mask) if m]
    print(f"  Features ({feat_mask.sum()}): {sel_names}")

    # Preprocess
    imp = SimpleImputer(strategy="median")
    sc  = StandardScaler()
    Xtr = sc.fit_transform(imp.fit_transform(X_tr[:, feat_mask]))
    Xte = sc.transform(imp.transform(X_te[:, feat_mask]))

    # SVR hyperparameter selection
    best_C, best_eps = select_svr_params(Xtr, y_tr, fams_tr)
    print(f"  SVR: C={best_C}, epsilon={best_eps}")

    # Fit SVR
    svr = SVR(kernel="rbf", C=best_C, epsilon=best_eps)
    svr.fit(Xtr, y_tr)
    preds = svr.predict(Xte)
    final_preds[test_mask] = preds

    for j, idx in enumerate(np.where(test_mask)[0]):
        status = "ACTIVE" if y_active[idx] else "      "
        print(f"    {rt_names[idx]:25s} {status} "
              f"eff={y_eff[idx]:5.1f}% pred={preds[j]:6.3f}")


cls, pr, ws = save_results(
    "03_svr_elasticnet_log", y_active, y_eff, final_preds, rt_names, families
)
RESULTS.append(("SVR-RBF (log target)", cls, pr, ws))

# ─────────────────────────────────────────────
# Run also with raw efficiency target
# ─────────────────────────────────────────────
print("\n\nRunning SVR with RAW efficiency target...")
final_preds_raw = np.zeros(len(y_active))

for fold_idx, (fam, train_mask, test_mask) in enumerate(lofo_splits(families)):
    X_tr, X_te = X[train_mask], X[test_mask]
    y_tr = y_eff[train_mask]
    fams_tr = families[train_mask]

    feat_mask = select_features(X_tr, y_tr, fams_tr)
    imp = SimpleImputer(strategy="median")
    sc  = StandardScaler()
    Xtr = sc.fit_transform(imp.fit_transform(X_tr[:, feat_mask]))
    Xte = sc.transform(imp.transform(X_te[:, feat_mask]))
    best_C, best_eps = select_svr_params(Xtr, y_tr, fams_tr)
    svr = SVR(kernel="rbf", C=best_C, epsilon=best_eps)
    svr.fit(Xtr, y_tr)
    final_preds_raw[test_mask] = svr.predict(Xte)

cls, pr, ws = save_results(
    "03_svr_elasticnet_raw", y_active, y_eff, final_preds_raw, rt_names, families
)
RESULTS.append(("SVR-RBF (raw target)", cls, pr, ws))

# ─────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────
RESULTS.append(("BASELINE: HandCrafted+RF", 0.318, 0.596, 0.217))
RESULTS.append(("EXISTING: Nested Lasso-GB", 0.416, 0.776, 0.289))
print_leaderboard(RESULTS)
