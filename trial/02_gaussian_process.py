"""
trial/02_gaussian_process.py — Gaussian Process Regression
============================================================

Rationale
---------
Gaussian Processes (GPs) are theoretically optimal regressors for small datasets.
Key advantages for this challenge:

1. **Automatic feature relevance** — ARD (Automatic Relevance Determination) kernels
   learn a separate length scale per feature, effectively doing soft feature selection.

2. **Calibrated uncertainty** — GP predictive variance reflects genuine epistemic
   uncertainty, producing well-calibrated probability-like scores for PR-AUC.

3. **No overfitting on 57 samples** — GPs find the exact posterior under the prior;
   regularisation comes from the kernel hyperparameters, not model capacity.

4. **Ranking quality** — the posterior mean is a smooth interpolation that tends to
   produce well-ordered predictions among similar RTs.

Kernel choices tried:
  - Matern(nu=2.5) + WhiteKernel   (smooth, good default for biophysical data)
  - RBF + WhiteKernel               (very smooth, classic GP)
  - Matern(nu=1.5) + WhiteKernel   (slightly rougher)

Feature selection:
  - ElasticNet inside each fold (L1 for sparsity + L2 for grouping)
  - Alphas searched by inner LOFO-CV

Target:
  - log(pe_efficiency + 0.5): spreads active RT efficiencies, maintains ordering

Run from trial/:
    python 02_gaussian_process.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    Matern, RBF, WhiteKernel, ConstantKernel as C
)
from sklearn.linear_model import ElasticNet, Lasso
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
LOG_SHIFT = 0.5        # log(eff + LOG_SHIFT) as target
N_RESTARTS = 5         # GP optimisation restarts (more = better kernel params)
RESULTS = []           # collects (name, cls, pr, ws)

# ─────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────
X, y_active, y_eff, families, rt_names, feature_names = load_data()
y_log = np.log(y_eff + LOG_SHIFT)   # log-transformed target

print(f"Dataset: {len(rt_names)} RTs | {y_active.sum()} active | {X.shape[1]} features")
print(f"Log target range: [{y_log.min():.2f}, {y_log.max():.2f}]")


# ─────────────────────────────────────────────
# Inner-fold feature selection via ElasticNet
# ─────────────────────────────────────────────

def select_features_elasticnet(X_train, y_train, families_train, min_feats=3):
    """
    Select features using ElasticNet with alpha/l1_ratio chosen by inner LOFO-CV.
    Returns boolean mask of selected features.
    """
    alphas   = [0.1, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0]
    l1_ratios = [0.5, 0.7, 0.9]   # mix of L1 and L2

    imp = SimpleImputer(strategy="median")
    sc  = StandardScaler()
    Xsc = sc.fit_transform(imp.fit_transform(X_train))

    best_score, best_mask = -np.inf, None
    inner_fams = sorted(set(families_train))

    for alpha in alphas:
        for l1_ratio in l1_ratios:
            en = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=10000)
            en.fit(Xsc, y_train)
            mask = np.abs(en.coef_) > 1e-8
            if mask.sum() < min_feats:
                continue

            # Inner LOFO-CV: use Spearman on training folds as proxy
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
                # Tiny GP for inner eval (fast kernel, no restarts)
                kernel = Matern(nu=1.5) + WhiteKernel(noise_level=1.0)
                gp = GaussianProcessRegressor(
                    kernel=kernel, n_restarts_optimizer=0,
                    normalize_y=True, random_state=42,
                )
                gp.fit(Xtr, y_train[itr])
                inner_preds[ite] = gp.predict(Xte)

            valid = ~np.isnan(inner_preds)
            if valid.sum() < 10:
                continue
            rho, _ = spearmanr(inner_preds[valid], y_train[valid])
            score = rho if not np.isnan(rho) else -1

            if score > best_score:
                best_score, best_mask = score, mask.copy()

    if best_mask is None or best_mask.sum() < min_feats:
        # Fallback: top features by absolute ElasticNet coef (alpha=1, l1=0.5)
        en = ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=10000)
        en.fit(Xsc, y_train)
        top_idx = np.argsort(-np.abs(en.coef_))[:9]
        best_mask = np.zeros(X_train.shape[1], dtype=bool)
        best_mask[top_idx] = True

    return best_mask


# ─────────────────────────────────────────────
# GP kernels to try
# ─────────────────────────────────────────────

def make_kernels():
    """Return a dict of kernel_name → kernel object."""
    return {
        "Matern25": C(1.0) * Matern(nu=2.5) + WhiteKernel(noise_level=0.1),
        "Matern15": C(1.0) * Matern(nu=1.5) + WhiteKernel(noise_level=0.1),
        "RBF":      C(1.0) * RBF()           + WhiteKernel(noise_level=0.1),
    }


# ─────────────────────────────────────────────
# Main: GP LOFO experiment
# ─────────────────────────────────────────────

def run_gp_lofo(kernel_name, kernel_obj, y_target, target_name="log_eff"):
    """Run full LOFO CV with given GP kernel and target. Return predictions."""
    print(f"\n{'='*60}")
    print(f"GP-{kernel_name} | target={target_name}")
    print(f"{'='*60}")

    final_preds = np.zeros(len(y_active))

    for fold_idx, (fam, train_mask, test_mask) in enumerate(lofo_splits(families)):
        X_tr, X_te = X[train_mask], X[test_mask]
        y_tr = y_target[train_mask]
        fams_tr = families[train_mask]
        n_active_te = y_active[test_mask].sum()

        # Feature selection (inside fold)
        mask = select_features_elasticnet(X_tr, y_tr, fams_tr)
        n_feat = mask.sum()
        sel_names = [feature_names[i] for i, m in enumerate(mask) if m]

        print(f"\nFold {fold_idx+1}/7: Hold out {fam} "
              f"({test_mask.sum()} RTs, {n_active_te} active)")
        print(f"  Features ({n_feat}): {sel_names}")

        # Preprocess on selected features
        imp = SimpleImputer(strategy="median")
        sc  = StandardScaler()
        Xtr = sc.fit_transform(imp.fit_transform(X_tr[:, mask]))
        Xte = sc.transform(imp.transform(X_te[:, mask]))

        # Fit GP
        gp = GaussianProcessRegressor(
            kernel=kernel_obj,
            n_restarts_optimizer=N_RESTARTS,
            normalize_y=True,
            random_state=42,
        )
        gp.fit(Xtr, y_tr)

        preds = gp.predict(Xte)
        final_preds[test_mask] = preds

        # Print per-RT predictions
        for j, idx in enumerate(np.where(test_mask)[0]):
            status = "ACTIVE" if y_active[idx] else "      "
            print(f"    {rt_names[idx]:25s} {status} "
                  f"eff={y_eff[idx]:5.1f}% pred={preds[j]:6.3f}")

    return final_preds


# ─────────────────────────────────────────────
# Run all kernel variants
# ─────────────────────────────────────────────

for kname, kobj in make_kernels().items():
    preds = run_gp_lofo(kname, kobj, y_log, "log_eff")
    cls, pr, ws = save_results(
        f"02_gp_{kname}_log", y_active, y_eff, preds, rt_names, families
    )
    RESULTS.append((f"GP-{kname} (log target)", cls, pr, ws))

# Also try on raw efficiency target for comparison
print("\n\nRunning GP with RAW efficiency target for comparison...")
kobj = C(1.0) * Matern(nu=2.5) + WhiteKernel(noise_level=0.1)
preds_raw = run_gp_lofo("Matern25", kobj, y_eff, "raw_eff")
cls, pr, ws = save_results(
    "02_gp_Matern25_raw", y_active, y_eff, preds_raw, rt_names, families
)
RESULTS.append(("GP-Matern25 (raw target)", cls, pr, ws))

# ─────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────
RESULTS.append(("BASELINE: HandCrafted+RF", 0.318, 0.596, 0.217))
RESULTS.append(("EXISTING: Nested Lasso-GB", 0.416, 0.776, 0.289))
print_leaderboard(RESULTS)
