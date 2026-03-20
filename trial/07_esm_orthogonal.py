"""
trial/07_esm_orthogonal.py — Family-Orthogonalised ESM-2 Features
==================================================================

Rationale
---------
ESM-2 embeddings encode extremely rich sequence information but also encode
evolutionary family membership in the first few principal components.
Models trained on raw ESM-2 achieve high PR-AUC on within-family generalisation
but fail under leave-one-family-out because they memorise family → activity.

**Key insight**: Family information lives in a LOW-DIMENSIONAL subspace of the
1280-dimensional ESM-2 space. We can project it OUT and keep the family-agnostic
residual, which still encodes biophysical properties like thermostability,
active-site geometry, and domain structure.

Method
------
1. Compute family one-hot vectors (7 dimensions after dropping one)
2. Fit OLS: ESM → family one-hot (finds the "family subspace")
3. Subtract the projection: residual = ESM - ESM @ beta_hat
4. PCA on the residual → top K components
5. These components are orthogonal to the family subspace by construction

We combine these family-purged ESM features with the handcrafted features
(which already contain family-agnostic biophysical information).

The resulting combined feature set is evaluated under nested LOFO-CV.

Run from trial/:
    python 07_esm_orthogonal.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings("ignore")

from utils import (load_data, load_esm2_embeddings, compute_cls,
                   lofo_splits, save_results, print_leaderboard)

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
LOG_SHIFT    = 0.5
N_ESM_COMPS  = 10    # PCA components to keep from family-purged ESM
N_GB_SEEDS   = 20
RESULTS      = []

# ─────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────
X, y_active, y_eff, families, rt_names, feature_names = load_data()
y_log = np.log(y_eff + LOG_SHIFT)

try:
    esm_names, esm_emb = load_esm2_embeddings()
    # Align ESM embeddings to our RT ordering
    esm_name_to_idx = {n: i for i, n in enumerate(esm_names)}
    esm_aligned = np.array([
        esm_emb[esm_name_to_idx[rt]] if rt in esm_name_to_idx
        else np.zeros(esm_emb.shape[1])
        for rt in rt_names
    ], dtype=np.float32)
    print(f"ESM-2 embeddings loaded: {esm_aligned.shape}")
    ESM_AVAILABLE = True
except Exception as e:
    print(f"ESM-2 embeddings not available: {e}")
    ESM_AVAILABLE = False

print(f"Dataset: {len(rt_names)} RTs | {y_active.sum()} active | {X.shape[1]} features")


# ─────────────────────────────────────────────
# Family-Orthogonalisation of ESM-2 embeddings
# ─────────────────────────────────────────────

def orthogonalise_from_family(emb, families, n_components=10):
    """
    Remove the family subspace from ESM-2 embeddings.

    Steps:
    1. One-hot encode families
    2. Fit OLS: emb = family_onehot @ B + residual
    3. residual = emb - family_onehot @ B (family info removed)
    4. PCA on residual → top n_components
    5. Check residual PCs still correlate with activity (not family)

    Returns
    -------
    X_orth : (n, n_components) array — family-purged embeddings
    """
    # One-hot family (drop one category to avoid perfect collinearity)
    fam_dummies = pd.get_dummies(families, drop_first=True).values.astype(float)

    # OLS projection: B = (F^T F)^{-1} F^T E
    # residual = E - F B
    FtF = fam_dummies.T @ fam_dummies
    FtE = fam_dummies.T @ emb
    # Ridge regression (tiny alpha) for numerical stability
    ridge = Ridge(alpha=1e-3, fit_intercept=True)
    ridge.fit(fam_dummies, emb)
    emb_pred = ridge.predict(fam_dummies)
    residual = emb - emb_pred   # (57, 1280): family information removed

    # Standardise residual
    sc = StandardScaler()
    residual_sc = sc.fit_transform(residual)

    # PCA on residual
    pca = PCA(n_components=min(n_components, emb.shape[0] - 1))
    X_orth = pca.fit_transform(residual_sc)

    # Report explained variance
    print(f"  Family-purged ESM PCA: {n_components} components, "
          f"var explained = {pca.explained_variance_ratio_.sum():.3f}")

    # Verify low family correlation in purged features
    fam_dummy_full = pd.get_dummies(families).values.astype(float)
    max_corr_list = []
    for j in range(X_orth.shape[1]):
        corrs = [abs(spearmanr(X_orth[:, j], fam_dummy_full[:, k])[0])
                 for k in range(fam_dummy_full.shape[1])]
        max_corr_list.append(max(corrs))
    print(f"  Max family correlation per PC: {[f'{c:.3f}' for c in max_corr_list]}")

    return X_orth, pca, sc, ridge


if ESM_AVAILABLE:
    print("\nOrthogonalising ESM-2 embeddings...")
    X_esm_orth, pca_model, sc_esm, ridge_esm = orthogonalise_from_family(
        esm_aligned.astype(float), families, N_ESM_COMPS
    )
    esm_feat_names = [f"ESM_orth_PC{i}" for i in range(N_ESM_COMPS)]

    # Combine with handcrafted features
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    X_combined = np.hstack([X_imp, X_esm_orth])
    combined_names = feature_names + esm_feat_names
    print(f"  Combined: {X_combined.shape[1]} features ({X.shape[1]} HC + {N_ESM_COMPS} ESM)")


# ─────────────────────────────────────────────
# Feature selection (ElasticNet + inner LOFO)
# ─────────────────────────────────────────────

def select_features(X_train, y_train, families_train, min_feats=3):
    alphas     = [0.05, 0.1, 0.3, 0.5, 1.0, 2.0]
    l1_ratios  = [0.5, 0.7, 0.9]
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
# LOFO with NESTED family-orthogonalisation
# The key: ESM orthogonalisation must happen INSIDE the LOFO fold
# to avoid leaking test family information.
# ─────────────────────────────────────────────

if ESM_AVAILABLE:
    print("\n" + "="*60)
    print("Nested Family-Orthogonalised ESM + Handcrafted Features")
    print("(orthogonalisation done INSIDE each fold — no leakage)")
    print("="*60)

    final_preds_esm = np.zeros(len(y_active))

    for fold_idx, (fam, train_mask, test_mask) in enumerate(lofo_splits(families)):
        X_hc_tr  = X[train_mask]
        X_hc_te  = X[test_mask]
        esm_tr   = esm_aligned[train_mask].astype(float)
        esm_te   = esm_aligned[test_mask].astype(float)
        fams_tr  = families[train_mask]
        y_tr     = y_log[train_mask]
        n_active_te = y_active[test_mask].sum()

        print(f"\nFold {fold_idx+1}/7: Hold out {fam} ({n_active_te} active)")

        # Orthogonalise ESM inside fold (fit on training, apply to test)
        fam_dummies_tr = pd.get_dummies(fams_tr, drop_first=True).values.astype(float)
        ridge_fold = Ridge(alpha=1e-3, fit_intercept=True)
        ridge_fold.fit(fam_dummies_tr, esm_tr)
        esm_resid_tr = esm_tr - ridge_fold.predict(fam_dummies_tr)

        # For test: we don't know the test family (held out), so we use
        # the ridge model fitted on training families.
        # For Retroviral fold: the test family is unseen → residual will
        # not be centred on the Retroviral direction → good, no leakage.
        fam_dummies_te_approx = np.zeros((test_mask.sum(), fam_dummies_tr.shape[1]))
        # We predict the test family as the "mean" (zeroing family effect)
        esm_resid_te = esm_te - ridge_fold.predict(fam_dummies_te_approx)

        # PCA on training residuals
        sc_pca = StandardScaler()
        esm_resid_tr_sc = sc_pca.fit_transform(esm_resid_tr)
        esm_resid_te_sc = sc_pca.transform(esm_resid_te)

        n_comp = min(N_ESM_COMPS, esm_resid_tr_sc.shape[0] - 1,
                     esm_resid_tr_sc.shape[1])
        pca_fold = PCA(n_components=n_comp)
        esm_pc_tr = pca_fold.fit_transform(esm_resid_tr_sc)
        esm_pc_te = pca_fold.transform(esm_resid_te_sc)

        # Combine with handcrafted features
        imp_hc = SimpleImputer(strategy="median")
        hc_tr  = imp_hc.fit_transform(X_hc_tr)
        hc_te  = imp_hc.transform(X_hc_te)
        Xtr_all = np.hstack([hc_tr, esm_pc_tr])
        Xte_all = np.hstack([hc_te, esm_pc_te])
        names_all = feature_names + [f"ESM_PC{i}" for i in range(n_comp)]

        # Feature selection
        sc_fs = StandardScaler()
        Xtr_sc = sc_fs.fit_transform(Xtr_all)
        Xte_sc = sc_fs.transform(Xte_all)

        feat_mask = select_features(Xtr_all, y_tr, fams_tr)
        sel_names = [names_all[i] for i, m in enumerate(feat_mask) if m]
        print(f"  Features ({feat_mask.sum()}): {sel_names[:8]}")

        imp2 = SimpleImputer(strategy="median")
        sc2  = StandardScaler()
        Xtr_sel = sc2.fit_transform(imp2.fit_transform(Xtr_all[:, feat_mask]))
        Xte_sel = sc2.transform(imp2.transform(Xte_all[:, feat_mask]))

        # GB ensemble
        seed_preds = np.zeros((N_GB_SEEDS, test_mask.sum()))
        for seed in range(N_GB_SEEDS):
            gb = GradientBoostingRegressor(
                n_estimators=300, learning_rate=0.1, max_depth=2,
                min_samples_leaf=4, subsample=1.0, random_state=seed,
            )
            gb.fit(Xtr_sel, y_tr)
            seed_preds[seed] = gb.predict(Xte_sel)

        preds = seed_preds.mean(axis=0)
        final_preds_esm[test_mask] = preds

        for j, idx in enumerate(np.where(test_mask)[0]):
            status = "ACTIVE" if y_active[idx] else "      "
            print(f"    {rt_names[idx]:25s} {status} "
                  f"eff={y_eff[idx]:5.1f}% pred={preds[j]:.4f}")

    cls, pr, ws = save_results(
        "07_esm_orthogonal_nested", y_active, y_eff, final_preds_esm,
        rt_names, families
    )
    RESULTS.append(("ESM-Orthogonal + HC (nested)", cls, pr, ws))

else:
    print("ESM-2 embeddings not available — skipping this experiment.")
    print("Expected path:", os.path.join(os.path.dirname(__file__), "..", "data", "esm2_embeddings.npz"))


# ─────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────
RESULTS.append(("BASELINE: HandCrafted+RF", 0.318, 0.596, 0.217))
RESULTS.append(("EXISTING: Nested Lasso-GB", 0.416, 0.776, 0.289))
print_leaderboard(RESULTS)
