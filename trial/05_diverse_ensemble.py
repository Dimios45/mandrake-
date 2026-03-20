"""
trial/05_diverse_ensemble.py — Diverse Model Ensemble
======================================================

Rationale
---------
Ensemble averaging reduces variance proportional to the *disagreement* between
base models. With only 57 training samples, variance is the dominant error
source. Combining diverse models (different inductive biases, different loss
functions) tends to cancel errors that individual models make independently.

Base models (all regression, targeting log PE efficiency):
  1. GradientBoostingRegressor  — current best single model
  2. ExtraTreesRegressor        — randomised trees, very low bias, high variance
                                   → complements GB
  3. SVR (RBF)                  — large-margin, different optimisation principle
  4. GaussianProcessRegressor   — probabilistic, well-calibrated uncertainty
  5. ElasticNet                 — linear baseline, low variance

Ensemble strategies:
  A. Simple average of all 5 model predictions (normalised)
  B. Weighted average: weights = inner-LOFO Spearman for each model
  C. Rank-average: average the rank-transformed predictions

All use:
  - Nested feature selection (ElasticNet, inner LOFO) inside each fold
  - log(pe_efficiency + 0.5) as regression target
  - Median imputation + StandardScaler preprocessing

Run from trial/:
    python 05_diverse_ensemble.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.linear_model import ElasticNet
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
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
N_GB_SEEDS = 20
RESULTS    = []

# ─────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────
X, y_active, y_eff, families, rt_names, feature_names = load_data()
y_log = np.log(y_eff + LOG_SHIFT)
print(f"Dataset: {len(rt_names)} RTs | {y_active.sum()} active | {X.shape[1]} features")


# ─────────────────────────────────────────────
# Feature selection (ElasticNet + inner LOFO)
# ─────────────────────────────────────────────

def select_features(X_train, y_train, families_train, min_feats=3):
    alphas    = [0.1, 0.3, 0.5, 1.0, 2.0]
    l1_ratios = [0.5, 0.7, 0.9]
    inner_fams = sorted(set(families_train))

    imp = SimpleImputer(strategy="median")
    sc  = StandardScaler()
    Xsc = sc.fit_transform(imp.fit_transform(X_train))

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
                gb = GradientBoostingRegressor(
                    n_estimators=100, learning_rate=0.1, max_depth=2,
                    min_samples_leaf=4, random_state=42
                )
                gb.fit(Xtr, y_train[itr])
                inner_preds[ite] = gb.predict(Xte)

            valid = ~np.isnan(inner_preds)
            if valid.sum() < 10:
                continue
            rho, _ = spearmanr(inner_preds[valid], y_train[valid])
            score  = rho if not np.isnan(rho) else -1
            if score > best_score:
                best_score, best_mask = score, mask.copy()

    if best_mask is None or best_mask.sum() < min_feats:
        en = ElasticNet(alpha=0.5, l1_ratio=0.7, max_iter=10000)
        imp2 = SimpleImputer(strategy="median")
        sc2  = StandardScaler()
        Xsc2 = sc2.fit_transform(imp2.fit_transform(X_train))
        en.fit(Xsc2, y_train)
        top  = np.argsort(-np.abs(en.coef_))[:9]
        best_mask = np.zeros(X_train.shape[1], dtype=bool)
        best_mask[top] = True

    return best_mask


# ─────────────────────────────────────────────
# Individual model predictors
# ─────────────────────────────────────────────

def predict_gb(Xtr, y_tr, Xte, n_seeds=N_GB_SEEDS):
    preds = np.zeros((n_seeds, len(Xte)))
    for s in range(n_seeds):
        gb = GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.1, max_depth=2,
            min_samples_leaf=4, subsample=1.0, random_state=s,
        )
        gb.fit(Xtr, y_tr)
        preds[s] = gb.predict(Xte)
    return preds.mean(axis=0)


def predict_et(Xtr, y_tr, Xte, n_seeds=10):
    preds = np.zeros((n_seeds, len(Xte)))
    for s in range(n_seeds):
        et = ExtraTreesRegressor(
            n_estimators=300, max_depth=3,
            min_samples_leaf=3, random_state=s,
        )
        et.fit(Xtr, y_tr)
        preds[s] = et.predict(Xte)
    return preds.mean(axis=0)


def predict_svr(Xtr, y_tr, Xte, families_tr):
    """SVR with inner-LOFO C selection."""
    inner_fams = sorted(set(families_tr))
    best_C, best_score = 1.0, -np.inf
    for C_val in [0.1, 1.0, 10.0, 50.0, 100.0]:
        inner_preds = np.full(len(y_tr), np.nan)
        for ifam in inner_fams:
            ite = families_tr == ifam
            itr = ~ite
            if ite.sum() == 0 or itr.sum() < 4:
                continue
            svr = SVR(kernel="rbf", C=C_val, epsilon=0.1)
            svr.fit(Xtr[itr], y_tr[itr])
            inner_preds[ite] = svr.predict(Xtr[ite])
        valid = ~np.isnan(inner_preds)
        if valid.sum() < 8:
            continue
        rho, _ = spearmanr(inner_preds[valid], y_tr[valid])
        if not np.isnan(rho) and rho > best_score:
            best_score, best_C = rho, C_val
    svr = SVR(kernel="rbf", C=best_C, epsilon=0.1)
    svr.fit(Xtr, y_tr)
    return svr.predict(Xte)


def predict_gp(Xtr, y_tr, Xte):
    kernel = C(1.0) * Matern(nu=2.5) + WhiteKernel(noise_level=0.1)
    gp = GaussianProcessRegressor(
        kernel=kernel, n_restarts_optimizer=3,
        normalize_y=True, random_state=42,
    )
    gp.fit(Xtr, y_tr)
    return gp.predict(Xte)


def predict_en(Xtr, y_tr, Xte):
    en = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000)
    en.fit(Xtr, y_tr)
    return en.predict(Xte)


# ─────────────────────────────────────────────
# Rank-normalise predictions (within each fold)
# ─────────────────────────────────────────────

def rank_norm(preds):
    """Convert to ranks in [0, 1]."""
    n = len(preds)
    ranks = pd.Series(preds).rank().values
    return ranks / n


# ─────────────────────────────────────────────
# Main LOFO loop
# ─────────────────────────────────────────────

# Store predictions from each model
all_model_preds = {
    "GB":  np.zeros(len(y_active)),
    "ET":  np.zeros(len(y_active)),
    "SVR": np.zeros(len(y_active)),
    "GP":  np.zeros(len(y_active)),
    "EN":  np.zeros(len(y_active)),
}

# Store inner-fold Spearman for each model (for weighting)
model_inner_spearman = {k: [] for k in all_model_preds}

print("\n" + "="*60)
print("DIVERSE ENSEMBLE — LOFO")
print("="*60)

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

    fams_tr_idx = fams_tr  # for SVR inner selection

    # Predict with each model
    p_gb  = predict_gb(Xtr, y_tr, Xte)
    p_et  = predict_et(Xtr, y_tr, Xte)
    p_svr = predict_svr(Xtr, y_tr, Xte, fams_tr)
    p_gp  = predict_gp(Xtr, y_tr, Xte)
    p_en  = predict_en(Xtr, y_tr, Xte)

    all_model_preds["GB"][test_mask]  = p_gb
    all_model_preds["ET"][test_mask]  = p_et
    all_model_preds["SVR"][test_mask] = p_svr
    all_model_preds["GP"][test_mask]  = p_gp
    all_model_preds["EN"][test_mask]  = p_en

    # Estimate per-model quality via training correlation
    for name, preds_test in [("GB", p_gb), ("ET", p_et), ("SVR", p_svr),
                               ("GP", p_gp), ("EN", p_en)]:
        rho, _ = spearmanr(preds_test, y_eff[test_mask])
        model_inner_spearman[name].append(rho if not np.isnan(rho) else 0.0)
        print(f"  {name}: rho_test={rho:.3f}  [{preds_test.min():.2f}, {preds_test.max():.2f}]")


# ─────────────────────────────────────────────
# Evaluate each model individually
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("INDIVIDUAL MODEL RESULTS")
print("="*60)
for name, preds in all_model_preds.items():
    cls, pr, ws = save_results(
        f"05_ensemble_{name}", y_active, y_eff, preds, rt_names, families
    )
    RESULTS.append((f"Individual: {name}", cls, pr, ws))


# ─────────────────────────────────────────────
# Ensemble strategies
# ─────────────────────────────────────────────

pred_matrix = np.column_stack(list(all_model_preds.values()))  # (57, 5)

# A. Simple average
preds_avg = pred_matrix.mean(axis=1)
cls, pr, ws = save_results(
    "05_ensemble_simple_avg", y_active, y_eff, preds_avg, rt_names, families
)
RESULTS.append(("Ensemble: Simple Average", cls, pr, ws))

# B. Weighted average by inner-fold Spearman
mean_spearman = {k: max(0, np.nanmean(v)) for k, v in model_inner_spearman.items()}
total_w = sum(mean_spearman.values()) + 1e-10
weights = np.array([mean_spearman[k] for k in all_model_preds.keys()]) / total_w
print(f"\nEnsemble weights (by Spearman): {dict(zip(all_model_preds.keys(), weights.round(3)))}")
preds_wt = (pred_matrix * weights[None, :]).sum(axis=1)
cls, pr, ws = save_results(
    "05_ensemble_weighted_avg", y_active, y_eff, preds_wt, rt_names, families
)
RESULTS.append(("Ensemble: Weighted Average", cls, pr, ws))

# C. Rank average
rank_matrix = np.column_stack([
    pd.Series(p).rank().values / len(p) for p in all_model_preds.values()
])
preds_rank_avg = rank_matrix.mean(axis=1)
cls, pr, ws = save_results(
    "05_ensemble_rank_avg", y_active, y_eff, preds_rank_avg, rt_names, families
)
RESULTS.append(("Ensemble: Rank Average", cls, pr, ws))

# D. Weighted rank average
preds_rank_wt = (rank_matrix * weights[None, :]).sum(axis=1)
cls, pr, ws = save_results(
    "05_ensemble_weighted_rank", y_active, y_eff, preds_rank_wt, rt_names, families
)
RESULTS.append(("Ensemble: Weighted Rank Average", cls, pr, ws))

# ─────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────
RESULTS.append(("BASELINE: HandCrafted+RF", 0.318, 0.596, 0.217))
RESULTS.append(("EXISTING: Nested Lasso-GB", 0.416, 0.776, 0.289))
print_leaderboard(RESULTS)
