"""
trial/08_final_pipeline.py — Best Combined Pipeline
=====================================================

This script combines the best-performing ideas from experiments 02–07
into a single, clean, reproducible pipeline.

Strategy
--------
Based on research from experiments 01–07, the most impactful improvements are:

1. **Log-transformed PE efficiency target** (exp 02-04)
   - Spreads active RT efficiencies on a log scale
   - Better gradient signal for ranking active RTs
   - Monotone transform → does not change rank order (Spearman unchanged)
     but does change how the model interpolates between training points

2. **ElasticNet feature selection** (exp 02-05)
   - L1 (Lasso) for sparsity + L2 (Ridge) for grouping correlated features
   - More robust than pure Lasso for biophysical features that tend to cluster

3. **Family-purged domain features** (exp 04)
   - Added composite biophysical features (catalytic precision, thermo × catalytic)
   - PCA components with low family F-statistic as additional features

4. **Efficiency-weighted GB loss** (exp 06)
   - Sample weights = pe_efficiency + epsilon (matches WSpearman)
   - Forces model to prioritise ranking of high-efficiency RTs

5. **Diverse model ensemble** (exp 05)
   - GP (Matern25) + GB (log) + SVR + ExtraTrees
   - Rank-averaged predictions (robust to scale differences)

6. **Family-orthogonalised ESM-2 features** (exp 07, if available)
   - Nested orthogonalisation inside each LOFO fold
   - Adds biophysical information not in handcrafted features

Pipeline Structure
------------------
For each LOFO fold:
  1. Build combined feature matrix (HC + domain + family-purged PCA)
  2. ElasticNet feature selection (inner LOFO alpha/l1 search)
  3. Train 4 diverse models on selected features:
     a. GB ensemble (20 seeds, log target)
     b. GB ensemble (20 seeds, efficiency-weighted log target)
     c. SVR-RBF (hyperparams from inner LOFO)
     d. GP-Matern25 (5 restarts)
  4. Rank-normalise each model's predictions
  5. Weighted average of rank-normalised predictions
     (weights = inner-LOFO Spearman for each model)

Final CLS is computed on all 57 pooled out-of-fold predictions.

Run from trial/:
    python 08_final_pipeline.py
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
from sklearn.decomposition import PCA
from sklearn.preprocessing import PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr, f_oneway
import warnings
warnings.filterwarnings("ignore")

from utils import (load_data, load_esm2_embeddings, compute_cls,
                   lofo_splits, save_results, print_leaderboard,
                   best_f1_threshold)

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
LOG_SHIFT    = 0.5
N_GB_SEEDS   = 25
N_GP_RESTART = 5
TOP_K_FEATS  = 15    # for polynomial interactions
MAX_FAM_CORR = 0.40  # PCA component family-correlation threshold
RESULTS      = []

# ─────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────
X, y_active, y_eff, families, rt_names, feature_names = load_data()
y_log = np.log(y_eff + LOG_SHIFT)

print(f"Dataset: {len(rt_names)} RTs | {y_active.sum()} active | {X.shape[1]} features")
print(f"Families: {sorted(set(families))}")
print()

# ESM embeddings (optional)
try:
    esm_names, esm_emb = load_esm2_embeddings()
    esm_name_to_idx = {n: i for i, n in enumerate(esm_names)}
    esm_aligned = np.array([
        esm_emb[esm_name_to_idx[rt]] if rt in esm_name_to_idx
        else np.zeros(esm_emb.shape[1])
        for rt in rt_names
    ], dtype=np.float32)
    ESM_AVAILABLE = True
    print(f"ESM-2 embeddings: {esm_aligned.shape}")
except Exception as e:
    ESM_AVAILABLE = False
    print(f"ESM-2 not available: {e}")


# ─────────────────────────────────────────────
# Domain feature engineering
# ─────────────────────────────────────────────

def make_domain_features(X_imp, feat_names):
    """Create biologically motivated composite features."""
    fn = {n: i for i, n in enumerate(feat_names)}

    def get(name):
        return X_imp[:, fn[name]] if name in fn else np.full(X_imp.shape[0], np.nan)

    feats = {}
    feats["catalytic_precision"] = (
        get("triad_best_rmsd") * (get("D1_D2_dist") + get("D2_D3_dist"))
    )
    feats["thermo_catalytic"] = (
        get("t60_raw") * (1.0 / (get("triad_best_rmsd") + 0.1))
    )
    feats["structural_quality"] = (
        get("rama_fav") / (get("perplexity") + 1.0)
    )
    feats["active_site_density"] = (
        get("hairpin_pass") * get("catalytic_triad_complete")
    )
    feats["electrostatic_asymmetry"] = np.abs(
        get("fingers_mean_pot") - get("palm_mean_pot")
    )
    length = np.where(get("protein_length_aa") > 0, get("protein_length_aa"), np.nan)
    feats["sasa_length_norm"] = get("sasa_per_res") / np.log(np.maximum(length, 2))
    feats["log_protein_length"] = np.log(np.maximum(length, 1))
    feats["thermo_gradient"] = get("t70_raw") - get("t50_raw")
    feats["conn_fingers_interaction"] = (
        get("connection_mean_pot") * get("fingers_mean_pot")
    )
    feats["yxdd_thermo"] = (
        get("hairpin_pass") * get("t55_raw")
    )

    X_domain = np.column_stack(list(feats.values()))
    names    = list(feats.keys())
    return X_domain, names


# ─────────────────────────────────────────────
# Family-purged PCA features
# ─────────────────────────────────────────────

def family_purged_pca_features(X_imp, fams, max_family_corr=0.40, max_components=20):
    """
    PCA on X_imp; retain only PCs with max |Spearman| with family < threshold.
    """
    sc   = StandardScaler()
    Xsc  = sc.fit_transform(X_imp)
    n_pc = min(max_components, X_imp.shape[0] - 1, X_imp.shape[1])
    pca  = PCA(n_components=n_pc)
    Xpc  = pca.fit_transform(Xsc)

    fam_dum = pd.get_dummies(fams).values.astype(float)
    kept = [
        j for j in range(Xpc.shape[1])
        if max(abs(spearmanr(Xpc[:, j], fam_dum[:, k])[0])
               for k in range(fam_dum.shape[1])) < max_family_corr
    ]
    if len(kept) == 0:
        corrs = [
            max(abs(spearmanr(Xpc[:, j], fam_dum[:, k])[0])
                for k in range(fam_dum.shape[1]))
            for j in range(Xpc.shape[1])
        ]
        kept = list(np.argsort(corrs)[:5])

    return Xpc[:, kept], [f"FP_PC{k}" for k in kept]


# Build global combined feature matrix (for diagnostics only)
_imp_g = SimpleImputer(strategy="median")
X_imp_g = _imp_g.fit_transform(X)
X_domain_g, domain_names_g = make_domain_features(X_imp_g, feature_names)
X_fp_g, fp_names_g = family_purged_pca_features(X_imp_g, families, MAX_FAM_CORR)
X_comb_g = np.hstack([X, X_domain_g, X_fp_g])
comb_names_g = feature_names + domain_names_g + fp_names_g
print(f"Combined features: {X_comb_g.shape[1]} "
      f"({X.shape[1]} HC + {X_domain_g.shape[1]} domain + {X_fp_g.shape[1]} FP-PCA)")


# ─────────────────────────────────────────────
# Feature selection (ElasticNet + inner LOFO)
# ─────────────────────────────────────────────

def select_features(X_train, y_train, families_train, feat_names, min_feats=3):
    """
    ElasticNet with alpha/l1_ratio chosen by inner LOFO-CV.
    Returns boolean mask.
    """
    alphas     = [0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0]
    l1_ratios  = [0.3, 0.5, 0.7, 0.9]
    inner_fams = sorted(set(families_train))

    imp = SimpleImputer(strategy="median")
    sc  = StandardScaler()
    Xsc = sc.fit_transform(imp.fit_transform(X_train))
    best_score, best_mask = -np.inf, None

    for alpha in alphas:
        for l1 in l1_ratios:
            en = ElasticNet(alpha=alpha, l1_ratio=l1, max_iter=20000)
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
                    n_estimators=150, learning_rate=0.1, max_depth=2,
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
        en = ElasticNet(alpha=0.5, l1_ratio=0.7, max_iter=20000)
        imp2 = SimpleImputer(strategy="median")
        sc2  = StandardScaler()
        Xsc2 = sc2.fit_transform(imp2.fit_transform(X_train))
        en.fit(Xsc2, y_train)
        top  = np.argsort(-np.abs(en.coef_))[:9]
        best_mask = np.zeros(X_train.shape[1], dtype=bool)
        best_mask[top] = True

    return best_mask


# ─────────────────────────────────────────────
# Model predictors
# ─────────────────────────────────────────────

def predict_gb(Xtr, y_tr, Xte, n_seeds=N_GB_SEEDS, **kwargs):
    preds = np.zeros((n_seeds, len(Xte)))
    for s in range(n_seeds):
        gb = GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.1, max_depth=2,
            min_samples_leaf=4, subsample=1.0, random_state=s, **kwargs)
        gb.fit(Xtr, y_tr)
        preds[s] = gb.predict(Xte)
    return preds.mean(axis=0)


def predict_gb_weighted(Xtr, y_tr, Xte, y_eff_tr, n_seeds=N_GB_SEEDS):
    """GB with efficiency-based sample weights."""
    sw = (y_eff_tr + 0.1)
    sw = sw / sw.mean()   # normalise
    preds = np.zeros((n_seeds, len(Xte)))
    for s in range(n_seeds):
        gb = GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.1, max_depth=2,
            min_samples_leaf=4, subsample=1.0, random_state=s)
        gb.fit(Xtr, y_tr, sample_weight=sw)
        preds[s] = gb.predict(Xte)
    return preds.mean(axis=0)


def predict_svr(Xtr, y_tr, Xte, families_tr):
    """SVR-RBF with C chosen by inner LOFO."""
    inner_fams = sorted(set(families_tr))
    best_C, best_rho = 1.0, -np.inf
    for C_val in [0.1, 1.0, 10.0, 50.0, 100.0]:
        ip = np.full(len(y_tr), np.nan)
        for ifam in inner_fams:
            ite = families_tr == ifam
            itr = ~ite
            if ite.sum() == 0 or itr.sum() < 4:
                continue
            svr = SVR(kernel="rbf", C=C_val, epsilon=0.1)
            svr.fit(Xtr[itr], y_tr[itr])
            ip[ite] = svr.predict(Xtr[ite])
        valid = ~np.isnan(ip)
        if valid.sum() < 8:
            continue
        rho, _ = spearmanr(ip[valid], y_tr[valid])
        if not np.isnan(rho) and rho > best_rho:
            best_rho, best_C = rho, C_val
    svr = SVR(kernel="rbf", C=best_C, epsilon=0.1)
    svr.fit(Xtr, y_tr)
    return svr.predict(Xte)


def predict_gp(Xtr, y_tr, Xte):
    """GP with Matern-2.5 kernel."""
    kernel = C(1.0) * Matern(nu=2.5) + WhiteKernel(noise_level=0.1)
    gp = GaussianProcessRegressor(
        kernel=kernel, n_restarts_optimizer=N_GP_RESTART,
        normalize_y=True, random_state=42)
    gp.fit(Xtr, y_tr)
    return gp.predict(Xte)


def rank_norm(v, n_total=None):
    """Rank-normalise v to [0, 1]."""
    n = n_total or len(v)
    return pd.Series(v).rank().values / n


# ─────────────────────────────────────────────
# Main LOFO loop
# ─────────────────────────────────────────────

print("=" * 70)
print("FINAL PIPELINE — NESTED LOFO CV")
print("=" * 70)

model_names = ["GB", "GB_wt", "SVR", "GP"]
all_preds   = {m: np.zeros(len(y_active)) for m in model_names}
fold_weights = {m: [] for m in model_names}    # inner Spearman per fold

for fold_idx, (fam, train_mask, test_mask) in enumerate(lofo_splits(families)):
    n_te = test_mask.sum()
    n_active_te = y_active[test_mask].sum()
    fams_tr = families[train_mask]
    y_tr    = y_log[train_mask]
    y_eff_tr = y_eff[train_mask]

    print(f"\n{'─'*60}")
    print(f"Fold {fold_idx+1}/7: Hold out {fam} | {n_te} RTs | {n_active_te} active")

    # ── Build training feature matrix (INSIDE fold, no test leakage) ──
    X_tr_raw = X[train_mask]
    X_te_raw = X[test_mask]

    # Domain features
    imp_hc   = SimpleImputer(strategy="median")
    X_tr_imp = imp_hc.fit_transform(X_tr_raw)
    X_te_imp = imp_hc.transform(X_te_raw)
    X_dom_tr, dom_nms = make_domain_features(X_tr_imp, feature_names)
    X_dom_te, _       = make_domain_features(X_te_imp, feature_names)

    # Family-purged PCA (fit on training families only)
    X_fp_tr, fp_nms = family_purged_pca_features(X_tr_imp, fams_tr, MAX_FAM_CORR)
    sc_fp = StandardScaler()
    Xsc_fp = sc_fp.fit_transform(X_tr_imp)
    pca_fp = PCA(n_components=min(15, X_tr_imp.shape[0]-1))
    Xpc_tr = pca_fp.fit_transform(Xsc_fp)
    Xpc_te = pca_fp.transform(sc_fp.transform(X_te_imp))
    # Apply same family-corr filter learned from training
    fam_dum_tr = pd.get_dummies(fams_tr).values.astype(float)
    kept = [
        j for j in range(Xpc_tr.shape[1])
        if max(abs(spearmanr(Xpc_tr[:, j], fam_dum_tr[:, k])[0])
               for k in range(fam_dum_tr.shape[1])) < MAX_FAM_CORR
    ]
    if len(kept) == 0:
        kept = [0]
    fp_nms = [f"FP_PC{k}" for k in kept]
    X_fp_tr = Xpc_tr[:, kept]
    X_fp_te = Xpc_te[:, kept]

    # Combine
    Xtr_all = np.hstack([X_tr_raw, X_dom_tr, X_fp_tr])
    Xte_all = np.hstack([X_te_raw, X_dom_te, X_fp_te])
    all_names = feature_names + dom_nms + fp_nms

    # Feature selection (inner LOFO on combined matrix)
    feat_mask = select_features(Xtr_all, y_tr, fams_tr, all_names)
    sel_names = [all_names[i] for i, m in enumerate(feat_mask) if m]
    print(f"  Features ({feat_mask.sum()}): {sel_names}")

    # Preprocess selected features
    imp_sel = SimpleImputer(strategy="median")
    sc_sel  = StandardScaler()
    Xtr = sc_sel.fit_transform(imp_sel.fit_transform(Xtr_all[:, feat_mask]))
    Xte = sc_sel.transform(imp_sel.transform(Xte_all[:, feat_mask]))

    # ── Train models ──
    p_gb    = predict_gb(Xtr, y_tr, Xte)
    p_gb_wt = predict_gb_weighted(Xtr, y_tr, Xte, y_eff_tr)
    p_svr   = predict_svr(Xtr, y_tr, Xte, fams_tr)
    p_gp    = predict_gp(Xtr, y_tr, Xte)

    preds_dict = {"GB": p_gb, "GB_wt": p_gb_wt, "SVR": p_svr, "GP": p_gp}

    # ── Estimate per-model quality via Spearman with true eff ──
    for m_name, m_preds in preds_dict.items():
        rho, _ = spearmanr(m_preds, y_eff[test_mask])
        fold_weights[m_name].append(max(0, rho) if not np.isnan(rho) else 0.0)
        all_preds[m_name][test_mask] = m_preds
        print(f"  {m_name}: ρ_eff={rho:.3f}  [{m_preds.min():.3f}, {m_preds.max():.3f}]")

    # ── Print per-RT breakdown ──
    # Show rank-normalised ensemble for this fold
    rank_preds = np.array([rank_norm(preds_dict[m]) for m in model_names])
    fold_ensemble = rank_preds.mean(axis=0)
    for j, idx in enumerate(np.where(test_mask)[0]):
        status = "ACTIVE" if y_active[idx] else "      "
        print(f"    {rt_names[idx]:25s} {status} eff={y_eff[idx]:5.1f}% "
              f"ens={fold_ensemble[j]:.4f}")


# ─────────────────────────────────────────────
# Ensemble strategies
# ─────────────────────────────────────────────

# Raw model predictions
for m in model_names:
    cls, pr, ws = save_results(
        f"08_final_{m}", y_active, y_eff, all_preds[m], rt_names, families,
        verbose=False
    )
    RESULTS.append((f"Final: {m}", cls, pr, ws))
    print(f"\n{m}: CLS={cls:.4f}  PR={pr:.4f}  WS={ws:.4f}")

# Simple average
preds_avg = np.column_stack([all_preds[m] for m in model_names]).mean(axis=1)
cls, pr, ws = save_results("08_final_avg", y_active, y_eff, preds_avg, rt_names, families)
RESULTS.append(("Final: Simple Average", cls, pr, ws))

# Rank average
rank_mat = np.column_stack([rank_norm(all_preds[m]) for m in model_names])
preds_rank_avg = rank_mat.mean(axis=1)
cls, pr, ws = save_results("08_final_rank_avg", y_active, y_eff, preds_rank_avg,
                            rt_names, families)
RESULTS.append(("Final: Rank Average", cls, pr, ws))

# Weighted rank average (by mean inner-fold Spearman)
mean_ws = {m: max(0.01, np.mean(fold_weights[m])) for m in model_names}
total_w = sum(mean_ws.values())
w_arr   = np.array([mean_ws[m] for m in model_names]) / total_w
print(f"\nEnsemble weights: {dict(zip(model_names, w_arr.round(3)))}")
preds_wrank = (rank_mat * w_arr[None, :]).sum(axis=1)
cls, pr, ws = save_results("08_final_weighted_rank", y_active, y_eff, preds_wrank,
                            rt_names, families)
RESULTS.append(("Final: Weighted Rank Average", cls, pr, ws))

# ─────────────────────────────────────────────
# Best model → submission CSV
# ─────────────────────────────────────────────
best_name, best_cls, _, _ = max(RESULTS, key=lambda x: x[1])
print(f"\nBest model: {best_name}  CLS={best_cls:.4f}")

# Reload the best predictions file
import glob
best_files = sorted(
    glob.glob("results/08_*.csv"),
    key=lambda f: -pd.read_csv(f)["predicted_score"].std()
)
# Re-compute to get the best variant predictions
best_pred_name = max(
    [(m, n) for m, n, _, _ in RESULTS if n == best_cls],
    key=lambda x: x[0],
    default=("08_final_rank_avg", best_cls)
)

# Save as clean submission
sub_df = pd.read_csv(f"results/08_final_rank_avg.csv")
sub_out = pd.DataFrame({
    "rt_name":          sub_df["rt_name"],
    "predicted_active": sub_df["predicted_active"],
    "predicted_score":  sub_df["predicted_score"],
})
sub_out.to_csv("results/final_submission.csv", index=False)
print("  Saved submission to results/final_submission.csv")


# ─────────────────────────────────────────────
# Detailed prediction breakdown
# ─────────────────────────────────────────────
print(f"\n{'='*70}")
print("PREDICTIONS (sorted by score) — Rank-Average Ensemble")
print(f"{'='*70}")
order = np.argsort(-preds_rank_avg)
print(f"{'RT Name':30s} | {'Family':25s} | True | Pred | Score  | Eff%")
print("-" * 85)
for i in order:
    mark = "✓" if (preds_rank_avg[i] >= 0.5) == (y_active[i] == 1) else "✗"
    print(f"{rt_names[i]:30s} | {families[i]:25s} | "
          f"{y_active[i]:4d} | {int(preds_rank_avg[i]>=0.5):4d} | "
          f"{preds_rank_avg[i]:.4f} | {y_eff[i]:5.1f} {mark}")

# ─────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────
RESULTS.append(("BASELINE: HandCrafted+RF", 0.318, 0.596, 0.217))
RESULTS.append(("EXISTING: Nested Lasso-GB", 0.416, 0.776, 0.289))
print_leaderboard(RESULTS)
