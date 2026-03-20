"""
Retroviral Wall Challenge — Focused Optimization
=================================================
Based on experiment findings, focus on:
1. GB+Lasso (best PR-AUC ~0.68)
2. ESM PCA+Ridge (best WSpearman ~0.63)
3. Smart ensembles combining classification and ranking strengths
4. Two-stage approaches
5. Fine-tuning the best configs
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve, auc, f1_score
from sklearn.ensemble import (
    GradientBoostingRegressor, GradientBoostingClassifier,
    RandomForestRegressor, RandomForestClassifier,
)
from sklearn.linear_model import Lasso, Ridge, ElasticNet, BayesianRidge
from sklearn.svm import SVR
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression
from scipy.stats import rankdata
import warnings
warnings.filterwarnings("ignore")

try:
    import xgboost as xgb; HAS_XGB = True
except: HAS_XGB = False
try:
    import lightgbm as lgb; HAS_LGB = True
except: HAS_LGB = False

# ─── DATA ───
sequences = pd.read_csv("data/rt_sequences.csv")
features = pd.read_csv("data/handcrafted_features.csv")
df = sequences.merge(features, on="rt_name", how="left")
y_active = df["active"].values
y_eff = df["pe_efficiency_pct"].values
families = df["rt_family_x"].values
rt_names = df["rt_name"].values
uf = sorted(set(families))

for col in features.columns:
    if features[col].dtype == object and col not in ["rt_name", "rt_family", "yxdd_seq"]:
        features[col] = pd.to_numeric(
            features[col].map({"TRUE": 1, "FALSE": 0}).fillna(features[col]), errors="coerce")

skip = {"rt_name", "rt_family", "yxdd_seq"}
fnames = [c for c in features.columns if c not in skip]
X_hc = features[fnames].copy()
for c in fnames: X_hc[c] = pd.to_numeric(X_hc[c], errors="coerce")
X_hc = X_hc.values.astype(float)

esm = np.load("data/esm2_embeddings.npz", allow_pickle=True)
n2i = {n: i for i, n in enumerate(esm['names'])}
X_esm = np.array([esm['embeddings'][n2i[n]] for n in rt_names])

# Enhanced features
def make_enhanced(X, fn):
    d = pd.DataFrame(X, columns=fn); new = {}
    if 'triad_best_rmsd' in fn: new['cat_geom'] = d['triad_best_rmsd'] * d['D2_D3_dist']
    if 't40_raw' in fn:
        new['thermo_range'] = d['t40_raw'] - d['t80_raw']
        new['thermo_mid'] = (d['t55_raw'] + d['t60_raw']) / 2
    if 'rama_fav' in fn: new['struct_q'] = d['rama_fav'] * d['triad_found_bin']
    if 'pocket_mean_rsasa' in fn: new['site_access'] = d['pocket_mean_rsasa'] * d['hairpin_pass']
    if 'palm_mean_pot' in fn: new['electro_bal'] = d['palm_mean_pot'] - d['fingers_mean_pot']
    if 'yxdd_5A_mean_pot' in fn: new['yxdd_e_rel'] = d['yxdd_5A_mean_pot'] - d['overall_mean_pot']
    if 'foldseek_TM_MMLV' in fn:
        new['mmlv_rel'] = d['foldseek_TM_MMLV'] / (d['foldseek_best_TM'] + 1e-6)
        new['hiv_rel'] = d['foldseek_TM_HIV1'] / (d['foldseek_best_TM'] + 1e-6)
    if 'yxdd_mean_hydrophobicity' in fn:
        new['hydro_rel'] = d['yxdd_mean_hydrophobicity'] - d['whole_mean_hydrophobicity']
    if 'hydrophobic_per_res' in fn:
        new['contact_d'] = d['hydrophobic_per_res'] + d['hbonds_per_res'] + d['salt_per_res']
    if 'pocket_hydrophobic_per_res' in fn:
        new['pocket_q'] = d['pocket_hydrophobic_per_res'] + d['pocket_hbonds_per_res']
    if 'perplexity' in fn: new['inv_perp'] = 1.0 / (d['perplexity'] + 1e-6)
    yb = [c for c in ['yxdd_y_is_strand','yxdd_x_is_turn','yxdd_d1_is_turn','yxdd_d2_is_strand'] if c in fn]
    if yb: new['yxdd_score'] = d[yb].sum(axis=1)
    nn = list(new.keys())
    return np.hstack([X, np.column_stack([new[k].values for k in nn])]), fn + nn

X_enh, enh_names = make_enhanced(X_hc, fnames)

print(f"Data: {len(df)} RTs | {y_active.sum()} active | HC={X_hc.shape[1]} | Enhanced={X_enh.shape[1]} | ESM={X_esm.shape[1]}")

# ─── METRICS ───
def pr_auc(yt, ys):
    p, r, _ = precision_recall_curve(yt, ys)
    return auc(r, p)

def w_spearman(ye, ys):
    w = ye + 0.1
    rt = pd.Series(ye).rank().values; rp = pd.Series(ys).rank().values
    ws = w.sum()
    mrt, mrp = np.sum(w*rt)/ws, np.sum(w*rp)/ws
    cov = np.sum(w*(rt-mrt)*(rp-mrp))/ws
    srt = np.sqrt(np.sum(w*(rt-mrt)**2)/ws)
    srp = np.sqrt(np.sum(w*(rp-mrp)**2)/ws)
    if srt < 1e-10 or srp < 1e-10: return 0.0
    return max(0.0, cov/(srt*srp))

def cls(ya, ye, ys):
    p = pr_auc(ya, ys); w = w_spearman(ye, ys)
    if p+w < 1e-10: return 0.0, p, w
    return 2*p*w/(p+w), p, w

# ─── FEATURE SELECTION ───
def lasso_sel(alpha=1.0, minf=5):
    def f(X, y):
        sc = StandardScaler(); Xs = sc.fit_transform(X)
        m = Lasso(alpha=alpha, max_iter=10000); m.fit(Xs, y)
        mask = np.abs(m.coef_) > 1e-6
        if mask.sum() < minf:
            idx = np.argsort(-np.abs(m.coef_))[:minf]
            mask = np.zeros(X.shape[1], dtype=bool); mask[idx] = True
        return mask
    return f

# ─── LOFO HELPERS ───
results = []

def run_lofo(name, build_fn, X, y_target, fs=None, ns=20):
    """General LOFO with multi-seed ensemble."""
    print(f"  {name}...", end=" ", flush=True)
    pred = np.zeros(len(y_active))
    for fam in uf:
        te = families == fam; tr = ~te
        imp = SimpleImputer(strategy="median")
        Xtr = imp.fit_transform(X[tr]); Xte = imp.transform(X[te])
        ytr = y_target[tr]
        if fs:
            mask = fs(Xtr, ytr); Xtr, Xte = Xtr[:,mask], Xte[:,mask]
        ps = []
        for s in range(ns):
            m = build_fn(s); m.fit(Xtr, ytr); ps.append(m.predict(Xte))
        pred[te] = np.mean(ps, axis=0)
    c, p, w = cls(y_active, y_eff, pred)
    print(f"CLS={c:.4f} | PR={p:.4f} | WS={w:.4f}")
    results.append({'name': name, 'CLS': c, 'PR': p, 'WS': w})
    return pred

def run_esm_pca(name, nc, build_fn, ns=20):
    print(f"  {name}...", end=" ", flush=True)
    pred = np.zeros(len(y_active))
    for fam in uf:
        te = families == fam; tr = ~te
        sc = StandardScaler(); Xtr = sc.fit_transform(X_esm[tr]); Xte = sc.transform(X_esm[te])
        pca = PCA(n_components=nc); Xtr = pca.fit_transform(Xtr); Xte = pca.transform(Xte)
        ytr = y_eff[tr]
        ps = []
        for s in range(ns):
            m = build_fn(s); m.fit(Xtr, ytr); ps.append(m.predict(Xte))
        pred[te] = np.mean(ps, axis=0)
    c, p, w = cls(y_active, y_eff, pred)
    print(f"CLS={c:.4f} | PR={p:.4f} | WS={w:.4f}")
    results.append({'name': name, 'CLS': c, 'PR': p, 'WS': w})
    return pred

def run_esm_ridge(name, nc, alpha=100):
    print(f"  {name}...", end=" ", flush=True)
    pred = np.zeros(len(y_active))
    for fam in uf:
        te = families == fam; tr = ~te
        sc = StandardScaler(); Xtr = sc.fit_transform(X_esm[tr]); Xte = sc.transform(X_esm[te])
        pca = PCA(n_components=nc); Xtr = pca.fit_transform(Xtr); Xte = pca.transform(Xte)
        m = Ridge(alpha=alpha); m.fit(Xtr, y_eff[tr])
        pred[te] = m.predict(Xte)
    c, p, w = cls(y_active, y_eff, pred)
    print(f"CLS={c:.4f} | PR={p:.4f} | WS={w:.4f}")
    results.append({'name': name, 'CLS': c, 'PR': p, 'WS': w})
    return pred

def run_scaled(name, build_fn, X, y_target, fs=None, ns=1):
    print(f"  {name}...", end=" ", flush=True)
    pred = np.zeros(len(y_active))
    for fam in uf:
        te = families == fam; tr = ~te
        imp = SimpleImputer(strategy="median")
        Xtr = imp.fit_transform(X[tr]); Xte = imp.transform(X[te])
        ytr = y_target[tr]
        if fs:
            mask = fs(Xtr, ytr); Xtr, Xte = Xtr[:,mask], Xte[:,mask]
        sc = StandardScaler(); Xtr = sc.fit_transform(Xtr); Xte = sc.transform(Xte)
        if ns > 1:
            ps = []
            for s in range(ns):
                m = build_fn(s); m.fit(Xtr, ytr); ps.append(m.predict(Xte))
            pred[te] = np.mean(ps, axis=0)
        else:
            m = build_fn(42); m.fit(Xtr, ytr); pred[te] = m.predict(Xte)
    c, p, w = cls(y_active, y_eff, pred)
    print(f"CLS={c:.4f} | PR={p:.4f} | WS={w:.4f}")
    results.append({'name': name, 'CLS': c, 'PR': p, 'WS': w})
    return pred

def run_weighted(name, build_fn, X, y_target, wfn, fs=None, ns=20):
    print(f"  {name}...", end=" ", flush=True)
    pred = np.zeros(len(y_active))
    for fam in uf:
        te = families == fam; tr = ~te
        imp = SimpleImputer(strategy="median")
        Xtr = imp.fit_transform(X[tr]); Xte = imp.transform(X[te])
        ytr = y_target[tr]; w = wfn(tr)
        if fs:
            mask = fs(Xtr, ytr); Xtr, Xte = Xtr[:,mask], Xte[:,mask]
        ps = []
        for s in range(ns):
            m = build_fn(s); m.fit(Xtr, ytr, sample_weight=w); ps.append(m.predict(Xte))
        pred[te] = np.mean(ps, axis=0)
    c, p, w_ = cls(y_active, y_eff, pred)
    print(f"CLS={c:.4f} | PR={p:.4f} | WS={w_:.4f}")
    results.append({'name': name, 'CLS': c, 'PR': p, 'WS': w_})
    return pred

def ensemble(name, preds, weights=None, method='weighted_mean'):
    """Ensemble predictions with various methods."""
    normed = []
    for p in preds:
        mn, mx = p.min(), p.max()
        normed.append((p - mn) / (mx - mn + 1e-10))

    if method == 'weighted_mean' and weights is not None:
        final = np.zeros_like(normed[0])
        for p, w in zip(normed, weights):
            final += w * p
        final /= sum(weights)
    elif method == 'rank_mean':
        final = np.mean([rankdata(p) for p in preds], axis=0)
    elif method == 'mean':
        final = np.mean(normed, axis=0)
    elif method == 'geometric':
        # Geometric mean of normalized predictions
        final = np.exp(np.mean([np.log(p + 1e-6) for p in normed], axis=0))
    else:
        final = np.mean(normed, axis=0)

    c, p, w = cls(y_active, y_eff, final)
    print(f"  {name}: CLS={c:.4f} | PR={p:.4f} | WS={w:.4f}")
    results.append({'name': name, 'CLS': c, 'PR': p, 'WS': w})
    return c, p, w, final


# ══════════════════════════════════════════════
# PHASE 1: Generate diverse high-quality base predictions
# ══════════════════════════════════════════════

preds = {}  # Store all predictions

print("\n" + "="*70)
print("PHASE 1: Base Model Predictions")
print("="*70)

# A. Best HC regression configs
preds['gb_lasso05'] = run_lofo("A1. GB+Lasso(0.5)", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, y_eff, lasso_sel(0.5, 5), 20)
preds['gb_lasso08'] = run_lofo("A2. GB+Lasso(0.8)", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, y_eff, lasso_sel(0.8, 5), 20)
preds['gb_lasso10'] = run_lofo("A3. GB+Lasso(1.0)", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, y_eff, lasso_sel(1.0, 5), 20)

# B. GB with different hyperparams
preds['gb_500_008'] = run_lofo("B1. GB(500,0.08,d2,msl4)+Lasso", lambda s: GradientBoostingRegressor(n_estimators=500, learning_rate=0.08, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, y_eff, lasso_sel(1.0, 5), 20)
preds['gb_800_005'] = run_lofo("B2. GB(800,0.05,d2,msl4)+Lasso", lambda s: GradientBoostingRegressor(n_estimators=800, learning_rate=0.05, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, y_eff, lasso_sel(1.0, 5), 20)
preds['gb_300_012'] = run_lofo("B3. GB(300,0.12,d2,msl3)+Lasso", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.12, max_depth=2, min_samples_leaf=3, random_state=s), X_hc, y_eff, lasso_sel(1.0, 5), 20)
preds['gb_500_008_d3'] = run_lofo("B4. GB(500,0.08,d3,msl5)+Lasso", lambda s: GradientBoostingRegressor(n_estimators=500, learning_rate=0.08, max_depth=3, min_samples_leaf=5, random_state=s), X_hc, y_eff, lasso_sel(1.0, 5), 20)

# C. Enhanced features
preds['gb_enh_lasso'] = run_lofo("C1. GB+Enhanced+Lasso(1.0)", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_enh, y_eff, lasso_sel(1.0, 7), 20)
preds['gb_enh_lasso08'] = run_lofo("C2. GB+Enhanced+Lasso(0.8)", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_enh, y_eff, lasso_sel(0.8, 7), 20)

# D. ESM PCA + Ridge (best ranker)
for nc in [3, 4, 5, 6, 7, 8]:
    preds[f'esm_pca{nc}_ridge100'] = run_esm_ridge(f"D1. ESM PCA-{nc}+Ridge(100)", nc, 100)

for alpha in [50, 200, 500, 1000]:
    preds[f'esm_pca5_ridge{alpha}'] = run_esm_ridge(f"D2. ESM PCA-5+Ridge({alpha})", 5, alpha)

# E. ESM PCA + other models
preds['esm_pca5_bayesian'] = run_esm_pca("E1. ESM PCA-5+BayesianRidge", 5, lambda s: BayesianRidge(), 1)

# F. SVR (was good: CLS=0.44)
preds['svr_lasso'] = run_scaled("F1. SVR(RBF,C=10)+Lasso(0.8)", lambda s: SVR(kernel='rbf', C=10, epsilon=0.5), X_hc, y_eff, lasso_sel(0.8, 10))
for C in [1, 5, 20, 50]:
    preds[f'svr_c{C}'] = run_scaled(f"F2. SVR(RBF,C={C})+Lasso(0.8)", lambda s, C=C: SVR(kernel='rbf', C=C, epsilon=0.5), X_hc, y_eff, lasso_sel(0.8, 10))

# G. XGBoost if available
if HAS_XGB:
    preds['xgb_lasso'] = run_lofo("G1. XGB+Lasso", lambda s: xgb.XGBRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_child_weight=4, subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0, random_state=s, verbosity=0), X_hc, y_eff, lasso_sel(1.0, 7), 20)
    preds['xgb_enh'] = run_lofo("G2. XGB+Enhanced+Lasso", lambda s: xgb.XGBRegressor(n_estimators=300, learning_rate=0.08, max_depth=2, min_child_weight=5, subsample=0.8, colsample_bytree=0.8, reg_alpha=2.0, reg_lambda=10.0, random_state=s, verbosity=0), X_enh, y_eff, lasso_sel(1.0, 7), 20)

if HAS_LGB:
    preds['lgbm_lasso'] = run_lofo("G3. LGBM+Lasso", lambda s: lgb.LGBMRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_child_samples=5, subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0, random_state=s, verbose=-1), X_hc, y_eff, lasso_sel(1.0, 7), 20)

# H. Target transforms
preds['gb_log'] = run_lofo("H1. GB+log1p(eff)+Lasso", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, np.log1p(y_eff), lasso_sel(1.0, 5), 20)
preds['gb_sqrt'] = run_lofo("H2. GB+sqrt(eff)+Lasso", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, np.sqrt(y_eff), lasso_sel(1.0, 5), 20)

# I. Sample weighting
preds['gb_wt_eff'] = run_weighted("I1. GB eff-weighted+Lasso", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, y_eff, lambda m: y_eff[m]+1.0, lasso_sel(1.0, 5))
preds['gb_wt_act'] = run_weighted("I2. GB active-wt(3:1)+Lasso", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, y_eff, lambda m: np.where(y_active[m]==1, 3.0, 1.0), lasso_sel(1.0, 5))
preds['gb_wt_sqrt'] = run_weighted("I3. GB sqrt-eff-wt+Lasso", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, y_eff, lambda m: np.sqrt(y_eff[m]+1.0), lasso_sel(1.0, 5))

# ══════════════════════════════════════════════
# PHASE 2: Two-Stage Models
# ══════════════════════════════════════════════

print("\n" + "="*70)
print("PHASE 2: Two-Stage Models (Classification + Regression)")
print("="*70)

def run_2stage(name, cfn, rfn, X, fs=None, bl=0.5, ns=20):
    print(f"  {name}...", end=" ", flush=True)
    cp = np.zeros(len(y_active)); rp = np.zeros(len(y_active))
    for fam in uf:
        te = families == fam; tr = ~te
        imp = SimpleImputer(strategy="median")
        Xtr = imp.fit_transform(X[tr]); Xte = imp.transform(X[te])
        if fs:
            mask = fs(Xtr, y_eff[tr]); Xtr, Xte = Xtr[:,mask], Xte[:,mask]
        cf, rf = [], []
        for s in range(ns):
            c = cfn(s); c.fit(Xtr, y_active[tr])
            cf.append(c.predict_proba(Xte)[:,1] if hasattr(c,'predict_proba') else c.decision_function(Xte))
            r = rfn(s); r.fit(Xtr, y_eff[tr]); rf.append(r.predict(Xte))
        cp[te] = np.mean(cf, axis=0); rp[te] = np.mean(rf, axis=0)
    cn = (cp-cp.min())/(cp.max()-cp.min()+1e-10)
    rn = (rp-rp.min())/(rp.max()-rp.min()+1e-10)
    blended = bl*cn + (1-bl)*rn
    c, p, w = cls(y_active, y_eff, blended)
    print(f"CLS={c:.4f} | PR={p:.4f} | WS={w:.4f}")
    results.append({'name': name, 'CLS': c, 'PR': p, 'WS': w})
    return blended

for bl in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    preds[f'2stage_bl{bl}'] = run_2stage(
        f"J. 2Stage GB bl={bl}",
        lambda s: GradientBoostingClassifier(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s),
        lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s),
        X_hc, lasso_sel(1.0, 7), bl, 20)


# ══════════════════════════════════════════════
# PHASE 3: Ensembles (the key to winning)
# ══════════════════════════════════════════════

print("\n" + "="*70)
print("PHASE 3: Ensemble Optimization")
print("="*70)

# Sort individual models by CLS
model_cls = {}
for name, pred in preds.items():
    c, p, w = cls(y_active, y_eff, pred)
    model_cls[name] = (c, p, w)

sorted_models = sorted(model_cls.items(), key=lambda x: -x[1][0])
print("\n  Top 10 individual models:")
for name, (c, p, w) in sorted_models[:10]:
    print(f"    {name:30s}: CLS={c:.4f} | PR={p:.4f} | WS={w:.4f}")

# Strategy 1: Best classification + best ranking models
# Find best PR-AUC model and best WSpearman model
best_pr_name = max(model_cls.items(), key=lambda x: x[1][1])[0]
best_ws_name = max(model_cls.items(), key=lambda x: x[1][2])[0]
print(f"\n  Best PR-AUC: {best_pr_name} (PR={model_cls[best_pr_name][1]:.4f})")
print(f"  Best WSpearman: {best_ws_name} (WS={model_cls[best_ws_name][2]:.4f})")

for w_pr in [0.3, 0.4, 0.5, 0.6, 0.7]:
    ensemble(f"E1. BestPR({w_pr:.1f})+BestWS({1-w_pr:.1f})",
             [preds[best_pr_name], preds[best_ws_name]],
             weights=[w_pr, 1-w_pr], method='weighted_mean')

# Strategy 2: Ensemble top-N models
for n in [3, 5, 7, 10]:
    top_n = [preds[name] for name, _ in sorted_models[:n]]
    ensemble(f"E2. Top-{n} mean", top_n, method='mean')
    ensemble(f"E2. Top-{n} rank_mean", top_n, method='rank_mean')

# Strategy 3: Ensemble high-PR models + high-WS models
high_pr = [(name, mc) for name, mc in sorted_models if mc[1] > 0.6]
high_ws = [(name, mc) for name, mc in sorted_models if mc[2] > 0.3]
print(f"\n  Models with PR>0.6: {len(high_pr)}")
print(f"  Models with WS>0.3: {len(high_ws)}")

if high_pr and high_ws:
    # Best from each group
    pr_preds = [preds[name] for name, _ in high_pr[:5]]
    ws_preds = [preds[name] for name, _ in high_ws[:5]]

    for w in [0.3, 0.5, 0.7]:
        pr_avg = np.mean([(p - p.min())/(p.max()-p.min()+1e-10) for p in pr_preds], axis=0)
        ws_avg = np.mean([(p - p.min())/(p.max()-p.min()+1e-10) for p in ws_preds], axis=0)
        combined = w * pr_avg + (1-w) * ws_avg
        c, p, ws_val = cls(y_active, y_eff, combined)
        print(f"  E3. HighPR({w:.1f})+HighWS({1-w:.1f}): CLS={c:.4f} | PR={p:.4f} | WS={ws_val:.4f}")
        results.append({'name': f"E3. HighPR({w:.1f})+HighWS({1-w:.1f})", 'CLS': c, 'PR': p, 'WS': ws_val})

# Strategy 4: Diverse ensemble (different model types)
diverse_keys = []
for prefix in ['gb_lasso10', 'svr_lasso', 'esm_pca5_ridge100', 'gb_log', 'gb_wt_eff']:
    if prefix in preds:
        diverse_keys.append(prefix)
if HAS_XGB and 'xgb_lasso' in preds:
    diverse_keys.append('xgb_lasso')
if HAS_LGB and 'lgbm_lasso' in preds:
    diverse_keys.append('lgbm_lasso')

if len(diverse_keys) >= 3:
    diverse_preds = [preds[k] for k in diverse_keys]
    ensemble(f"E4. Diverse({len(diverse_keys)} models) mean", diverse_preds, method='mean')
    ensemble(f"E4. Diverse({len(diverse_keys)} models) rank_mean", diverse_preds, method='rank_mean')

# Strategy 5: Optimal weighted ensemble search
# Try pairwise combinations of top models with various weights
print("\n  Searching pairwise ensembles...")
top_5_names = [name for name, _ in sorted_models[:8]]
best_pair_cls = 0
best_pair_info = ""
best_pair_pred = None

for i in range(len(top_5_names)):
    for j in range(i+1, len(top_5_names)):
        n1, n2 = top_5_names[i], top_5_names[j]
        p1 = (preds[n1] - preds[n1].min()) / (preds[n1].max() - preds[n1].min() + 1e-10)
        p2 = (preds[n2] - preds[n2].min()) / (preds[n2].max() - preds[n2].min() + 1e-10)
        for w in np.arange(0.1, 0.95, 0.05):
            combined = w * p1 + (1-w) * p2
            c, p, ws_val = cls(y_active, y_eff, combined)
            if c > best_pair_cls:
                best_pair_cls = c
                best_pair_info = f"{n1}({w:.2f})+{n2}({1-w:.2f})"
                best_pair_pred = combined

print(f"  Best pair: {best_pair_info} → CLS={best_pair_cls:.4f}")
results.append({'name': f"E5. BestPair: {best_pair_info}", 'CLS': best_pair_cls, 'PR': pr_auc(y_active, best_pair_pred), 'WS': w_spearman(y_eff, best_pair_pred)})

# Strategy 6: Triplet search
print("  Searching triplet ensembles...")
best_trip_cls = 0
best_trip_info = ""
best_trip_pred = None

for i in range(len(top_5_names)):
    for j in range(i+1, len(top_5_names)):
        for k in range(j+1, len(top_5_names)):
            n1, n2, n3 = top_5_names[i], top_5_names[j], top_5_names[k]
            p1 = (preds[n1]-preds[n1].min())/(preds[n1].max()-preds[n1].min()+1e-10)
            p2 = (preds[n2]-preds[n2].min())/(preds[n2].max()-preds[n2].min()+1e-10)
            p3 = (preds[n3]-preds[n3].min())/(preds[n3].max()-preds[n3].min()+1e-10)
            for w1 in np.arange(0.1, 0.8, 0.1):
                for w2 in np.arange(0.1, 0.9-w1, 0.1):
                    w3 = 1 - w1 - w2
                    if w3 < 0.05: continue
                    combined = w1*p1 + w2*p2 + w3*p3
                    c, _, _ = cls(y_active, y_eff, combined)
                    if c > best_trip_cls:
                        best_trip_cls = c
                        best_trip_info = f"{n1}({w1:.1f})+{n2}({w2:.1f})+{n3}({w3:.1f})"
                        best_trip_pred = combined

print(f"  Best triplet: {best_trip_info} → CLS={best_trip_cls:.4f}")
results.append({'name': f"E6. BestTrip: {best_trip_info}", 'CLS': best_trip_cls, 'PR': pr_auc(y_active, best_trip_pred), 'WS': w_spearman(y_eff, best_trip_pred)})


# ══════════════════════════════════════════════
# FINAL RESULTS & BEST SUBMISSION
# ══════════════════════════════════════════════

print("\n\n" + "="*90)
print("FINAL RESULTS (sorted by CLS)")
print("="*90)

rdf = pd.DataFrame(results).sort_values('CLS', ascending=False).reset_index(drop=True)
print(f"\n{'Rank':>4} | {'CLS':>6} | {'PR':>6} | {'WS':>6} | Experiment")
print("-" * 90)
for i, row in rdf.head(30).iterrows():
    m = " <<<" if i < 3 else ""
    pr_col = 'PR_AUC' if 'PR_AUC' in row else 'PR'
    ws_col = 'WSpearman' if 'WSpearman' in row else 'WS'
    print(f"{i+1:4d} | {row['CLS']:6.4f} | {row.get('PR', row.get('PR_AUC',0)):6.4f} | {row.get('WS', row.get('WSpearman',0)):6.4f} | {row['name']}{m}")

best_row = rdf.iloc[0]
print(f"\n  BEST: {best_row['name']}")
print(f"  CLS={best_row['CLS']:.4f}")
print(f"\n  Challenge baseline: CLS=0.318")
print(f"  Previous pipeline:  CLS=0.416")

# Determine best prediction for submission
best_name = best_row['name']
# Find the best prediction
if best_trip_cls >= best_pair_cls and best_trip_cls >= rdf.iloc[0]['CLS'] * 0.99:
    best_final = best_trip_pred
    print(f"  Using triplet ensemble as final submission")
elif best_pair_cls >= rdf.iloc[0]['CLS'] * 0.99:
    best_final = best_pair_pred
    print(f"  Using pair ensemble as final submission")
else:
    # Find which prediction matches
    best_final = best_pair_pred  # fallback
    for k, v in preds.items():
        c, _, _ = cls(y_active, y_eff, v)
        if abs(c - rdf.iloc[0]['CLS']) < 0.001:
            best_final = v
            break

# Generate submission
scores = (best_final - best_final.min()) / (best_final.max() - best_final.min())
best_f1, best_thresh = 0, 0.5
for t in np.arange(0.05, 0.95, 0.01):
    b = (scores >= t).astype(int)
    if 0 < b.sum() < len(b):
        f1 = f1_score(y_active, b)
        if f1 > best_f1: best_f1 = f1; best_thresh = t

binary = (scores >= best_thresh).astype(int)
print(f"\n  Threshold: {best_thresh:.2f} | F1: {best_f1:.4f}")
print(f"  Predicted active: {binary.sum()}/{len(binary)}")

sub = pd.DataFrame({'rt_name': rt_names, 'predicted_active': binary, 'predicted_score': np.round(scores, 6)})
sub.to_csv("submissions/submission.csv", index=False)
print(f"  Saved to submissions/submission.csv")

# Save full results
rdf.to_csv("trial/optimization_results.csv", index=False)
print(f"  Full results saved to trial/optimization_results.csv")
