"""
trial/06_ranking_optimization.py — Direct Ranking Optimisation
===============================================================

Rationale
---------
The CLS metric is limited by WSpearman (Weighted Spearman correlation with
PE efficiency). The existing model predicts PE efficiency values but was not
designed to directly maximise rank correlation.

We try two ranking-specific approaches:

1. **LambdaRank (via scikit-learn's RankSVM approximation)**
   Pairwise ranking: for every pair (i, j) where eff_i > eff_j, create a
   training example (X_i - X_j) with label +1. Train a linear SVM on this.
   This directly optimises the ranking of active RTs over inactive ones.

2. **Isotonic Regression Post-Processing**
   After predicting with any regression model, apply isotonic regression
   (monotone spline) to calibrate the score so it aligns better with the
   true efficiency ordering seen in training.

3. **Active-RT Focused Regression**
   Observation: WSpearman weights are dominated by active RTs.
   Training strategy: oversample active RTs (upweight them in the loss)
   so the model learns the active RT ranking, not just activity/inactivity.

4. **Rank-Biserial Correlation Target**
   Transform PE efficiency to a rank within training examples, then
   train regression on the rank. This normalises the scale across folds
   and focuses the model on relative ordering.

Run from trial/:
    python 06_ranking_optimization.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.svm import LinearSVC, SVR
from sklearn.linear_model import ElasticNet
from sklearn.isotonic import IsotonicRegression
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
# Shared: ElasticNet feature selection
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
                    min_samples_leaf=4, random_state=42)
                gb.fit(Xtr, y_train[itr])
                inner_preds[ite] = gb.predict(Xte)

            valid = ~np.isnan(inner_preds)
            if valid.sum() < 10:
                continue
            rho, _ = spearmanr(inner_preds[valid], y_train[valid])
            if not np.isnan(rho) and rho > best_score:
                best_score, best_mask = rho, mask.copy()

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
# Approach 1: Rank-Normalised Target
# Replace pe_efficiency with its rank within the training set,
# then predict ranks. This makes the learning problem invariant
# to the scale of efficiency values.
# ─────────────────────────────────────────────

print("\n" + "="*60)
print("Approach 1: Rank-Normalised Target")
print("="*60)

def rank_target(y):
    """Convert to fractional ranks in [0, 1]."""
    return pd.Series(y).rank().values / len(y)

final_preds_rank = np.zeros(len(y_active))

for fold_idx, (fam, train_mask, test_mask) in enumerate(lofo_splits(families)):
    X_tr, X_te = X[train_mask], X[test_mask]
    y_tr_rank = rank_target(y_eff[train_mask])   # ranked within training fold
    fams_tr = families[train_mask]
    n_active_te = y_active[test_mask].sum()

    feat_mask = select_features(X_tr, y_tr_rank, fams_tr)
    sel_names = [feature_names[i] for i, m in enumerate(feat_mask) if m]
    print(f"\nFold {fold_idx+1}/7: Hold out {fam} ({n_active_te} active)")
    print(f"  Features ({feat_mask.sum()}): {sel_names}")

    imp = SimpleImputer(strategy="median")
    sc  = StandardScaler()
    Xtr = sc.fit_transform(imp.fit_transform(X_tr[:, feat_mask]))
    Xte = sc.transform(imp.transform(X_te[:, feat_mask]))

    # GB ensemble on rank target
    seed_preds = np.zeros((20, test_mask.sum()))
    for seed in range(20):
        gb = GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.1, max_depth=2,
            min_samples_leaf=4, subsample=1.0, random_state=seed,
        )
        gb.fit(Xtr, y_tr_rank)
        seed_preds[seed] = gb.predict(Xte)

    preds = seed_preds.mean(axis=0)
    final_preds_rank[test_mask] = preds

    for j, idx in enumerate(np.where(test_mask)[0]):
        status = "ACTIVE" if y_active[idx] else "      "
        print(f"    {rt_names[idx]:25s} {status} eff={y_eff[idx]:5.1f}% pred={preds[j]:.4f}")

cls, pr, ws = save_results(
    "06_rank_normalised_target", y_active, y_eff, final_preds_rank, rt_names, families
)
RESULTS.append(("GB (rank-normalised target)", cls, pr, ws))


# ─────────────────────────────────────────────
# Approach 2: Sample Weighting — Upweight Active RTs
# Active RTs have weight proportional to their efficiency + epsilon.
# Inactive RTs have weight = epsilon (0.1), matching WSpearman weights.
# ─────────────────────────────────────────────

print("\n" + "="*60)
print("Approach 2: Sample Weighting (Efficiency-Weighted Loss)")
print("="*60)

# Note: GradientBoostingRegressor supports sample_weight
final_preds_weighted = np.zeros(len(y_active))

for fold_idx, (fam, train_mask, test_mask) in enumerate(lofo_splits(families)):
    X_tr, X_te = X[train_mask], X[test_mask]
    y_tr = y_log[train_mask]
    y_eff_tr = y_eff[train_mask]
    fams_tr  = families[train_mask]
    n_active_te = y_active[test_mask].sum()

    # Sample weights: eff + epsilon (matches WSpearman definition)
    sample_weights = y_eff_tr + 0.1
    # Normalise to sum to n (so regularisation scale is maintained)
    sample_weights = sample_weights / sample_weights.mean()

    feat_mask = select_features(X_tr, y_tr, fams_tr)
    sel_names = [feature_names[i] for i, m in enumerate(feat_mask) if m]
    print(f"\nFold {fold_idx+1}/7: Hold out {fam} ({n_active_te} active)")
    print(f"  Features ({feat_mask.sum()}): {sel_names}")

    imp = SimpleImputer(strategy="median")
    sc  = StandardScaler()
    Xtr = sc.fit_transform(imp.fit_transform(X_tr[:, feat_mask]))
    Xte = sc.transform(imp.transform(X_te[:, feat_mask]))

    seed_preds = np.zeros((20, test_mask.sum()))
    for seed in range(20):
        gb = GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.1, max_depth=2,
            min_samples_leaf=4, subsample=1.0, random_state=seed,
        )
        gb.fit(Xtr, y_tr, sample_weight=sample_weights)
        seed_preds[seed] = gb.predict(Xte)

    preds = seed_preds.mean(axis=0)
    final_preds_weighted[test_mask] = preds

    for j, idx in enumerate(np.where(test_mask)[0]):
        status = "ACTIVE" if y_active[idx] else "      "
        print(f"    {rt_names[idx]:25s} {status} eff={y_eff[idx]:5.1f}% pred={preds[j]:.4f}")

cls, pr, ws = save_results(
    "06_efficiency_weighted", y_active, y_eff, final_preds_weighted, rt_names, families
)
RESULTS.append(("GB (efficiency-weighted loss)", cls, pr, ws))


# ─────────────────────────────────────────────
# Approach 3: Pairwise Ranking (RankSVM-style)
# For each pair (i, j) in training where eff_i > eff_j,
# create a "difference example" X_i - X_j with label +1.
# Train linear SVM to classify differences.
# Score = number of training examples ranked below (like Elo).
# ─────────────────────────────────────────────

print("\n" + "="*60)
print("Approach 3: Pairwise RankSVM")
print("="*60)

final_preds_ranksvm = np.zeros(len(y_active))

for fold_idx, (fam, train_mask, test_mask) in enumerate(lofo_splits(families)):
    X_tr, X_te = X[train_mask], X[test_mask]
    y_eff_tr  = y_eff[train_mask]
    fams_tr   = families[train_mask]
    n_tr      = X_tr.shape[0]
    n_active_te = y_active[test_mask].sum()

    feat_mask = select_features(X_tr, y_log[train_mask], fams_tr)
    sel_names = [feature_names[i] for i, m in enumerate(feat_mask) if m]
    print(f"\nFold {fold_idx+1}/7: Hold out {fam} ({n_active_te} active)")
    print(f"  Features ({feat_mask.sum()}): {sel_names}")

    imp = SimpleImputer(strategy="median")
    sc  = StandardScaler()
    Xtr = sc.fit_transform(imp.fit_transform(X_tr[:, feat_mask]))
    Xte = sc.transform(imp.transform(X_te[:, feat_mask]))

    # Create pairwise training data
    pairs_X, pairs_y = [], []
    for i in range(n_tr):
        for j in range(n_tr):
            if i == j:
                continue
            diff_eff = y_eff_tr[i] - y_eff_tr[j]
            if abs(diff_eff) < 0.5:   # only use pairs with meaningful difference
                continue
            if diff_eff > 0:
                pairs_X.append(Xtr[i] - Xtr[j])
                pairs_y.append(1)
            else:
                pairs_X.append(Xtr[j] - Xtr[i])
                pairs_y.append(1)   # always frame as positive direction

    if len(pairs_X) < 10:
        # Fallback to GB
        gb = GradientBoostingRegressor(n_estimators=300, random_state=42)
        gb.fit(Xtr, y_eff_tr)
        final_preds_ranksvm[test_mask] = gb.predict(Xte)
        print(f"  Pairwise pairs too few ({len(pairs_X)}), using GB fallback")
        continue

    pairs_X = np.array(pairs_X)
    pairs_y = np.array(pairs_y)

    # Linear SVM classifier on pairwise differences
    from sklearn.svm import LinearSVC
    svm = LinearSVC(C=1.0, max_iter=5000)
    svm.fit(pairs_X, pairs_y)

    # Score each test RT: use raw decision function against training data
    # decision_scores[i] = w^T x_i (higher = ranked higher)
    # LinearSVC decision function = X @ coef_.T + intercept_
    coef = svm.coef_[0]   # (n_features,)
    scores_tr  = Xtr @ coef
    scores_te  = Xte @ coef

    # Counting-based score: how many training RTs does each test RT beat?
    # score_i = sum_j I(score_te_i > score_tr_j) / n_tr
    preds = np.array([
        np.mean(scores_te[i] > scores_tr) for i in range(len(Xte))
    ])
    final_preds_ranksvm[test_mask] = preds

    for j, idx in enumerate(np.where(test_mask)[0]):
        status = "ACTIVE" if y_active[idx] else "      "
        print(f"    {rt_names[idx]:25s} {status} eff={y_eff[idx]:5.1f}% pred={preds[j]:.4f}")

cls, pr, ws = save_results(
    "06_pairwise_ranksvm", y_active, y_eff, final_preds_ranksvm, rt_names, families
)
RESULTS.append(("Pairwise RankSVM", cls, pr, ws))


# ─────────────────────────────────────────────
# Approach 4: Combined — GB (log) + efficiency-weighted
# Average predictions from approaches that work best individually
# ─────────────────────────────────────────────

# Load baseline GB log predictions from experiment 02 (if available)
_gb_log_path = "results/02_gp_Matern25_log.csv"
if os.path.exists(_gb_log_path):
    print("\n" + "="*60)
    print("Approach 4: Combined GB-log + Efficiency-Weighted")
    print("="*60)
    df_gb = pd.read_csv(_gb_log_path)
    # Align to our rt_names order
    df_gb = df_gb.set_index("rt_name").reindex(rt_names)
    gp_scores = df_gb["predicted_score"].values

    # Blend with efficiency-weighted GB
    # Normalise both to [0, 1] before blending
    def norm(v):
        mn, mx = v.min(), v.max()
        return (v - mn) / (mx - mn + 1e-10)

    gp_n  = norm(gp_scores)
    wt_n  = norm(final_preds_weighted)
    rank_n = norm(final_preds_rank)

    # Try multiple blend ratios
    for w1, w2, w3 in [(0.33, 0.33, 0.34), (0.5, 0.25, 0.25),
                        (0.25, 0.5, 0.25), (0.25, 0.25, 0.5)]:
        blend = w1 * gp_n + w2 * wt_n + w3 * rank_n
        cls, pr, ws = save_results(
            f"06_blend_{int(w1*100)}_{int(w2*100)}_{int(w3*100)}",
            y_active, y_eff, blend, rt_names, families, verbose=False
        )
        RESULTS.append((f"Blend GP({w1:.0%})+Wt({w2:.0%})+Rk({w3:.0%})", cls, pr, ws))
        print(f"  Blend {w1:.0%}/{w2:.0%}/{w3:.0%}: CLS={cls:.4f}  PR={pr:.4f}  WS={ws:.4f}")

# ─────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────
RESULTS.append(("BASELINE: HandCrafted+RF", 0.318, 0.596, 0.217))
RESULTS.append(("EXISTING: Nested Lasso-GB", 0.416, 0.776, 0.289))
print_leaderboard(RESULTS)
