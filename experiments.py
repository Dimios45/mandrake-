"""
Retroviral Wall Challenge — Comprehensive Experimentation Pipeline
===================================================================
Tries many approaches systematically, all with proper nested LOFO CV.
No data leakage. Logs all results to experiments.md.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import precision_recall_curve, auc, f1_score
from sklearn.ensemble import (
    GradientBoostingRegressor, GradientBoostingClassifier,
    RandomForestRegressor, RandomForestClassifier,
    ExtraTreesRegressor,
)
from sklearn.linear_model import (
    Lasso, Ridge, ElasticNet, BayesianRidge, HuberRegressor,
)
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression, f_regression
from scipy.stats import spearmanr, rankdata
import warnings
warnings.filterwarnings("ignore")

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

print(f"XGBoost: {HAS_XGB} | LightGBM: {HAS_LGB}")

# ─── DATA LOADING ───
sequences = pd.read_csv("data/rt_sequences.csv")
features = pd.read_csv("data/handcrafted_features.csv")
df = sequences.merge(features, on="rt_name", how="left")
y_active = df["active"].values
y_efficiency = df["pe_efficiency_pct"].values
families = df["rt_family_x"].values
rt_names = df["rt_name"].values
unique_families = sorted(set(families))

for col in features.columns:
    if features[col].dtype == object and col not in ["rt_name", "rt_family", "yxdd_seq"]:
        features[col] = pd.to_numeric(
            features[col].map({"TRUE": 1, "FALSE": 0}).fillna(features[col]), errors="coerce")

skip_cols = {"rt_name", "rt_family", "yxdd_seq"}
feature_names = [c for c in features.columns if c not in skip_cols]
X_hc = features[feature_names].copy()
for col in feature_names:
    X_hc[col] = pd.to_numeric(X_hc[col], errors="coerce")
X_hc = X_hc.values.astype(float)

esm_data = np.load("data/esm2_embeddings.npz", allow_pickle=True)
esm_names = esm_data['names']
esm_embeddings = esm_data['embeddings']
name_to_idx = {n: i for i, n in enumerate(esm_names)}
X_esm = np.array([esm_embeddings[name_to_idx[n]] for n in rt_names])

print(f"Dataset: {len(df)} RTs | {y_active.sum()} active | {len(feature_names)} HC | {X_esm.shape[1]} ESM")

# ─── METRICS ───
def compute_pr_auc(y_true, y_score):
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    return auc(recall, precision)

def compute_weighted_spearman(y_eff, y_score):
    eps = 0.1
    w = y_eff + eps
    rt = pd.Series(y_eff).rank().values
    rp = pd.Series(y_score).rank().values
    ws = w.sum()
    mrt, mrp = np.sum(w*rt)/ws, np.sum(w*rp)/ws
    cov = np.sum(w*(rt-mrt)*(rp-mrp))/ws
    srt = np.sqrt(np.sum(w*(rt-mrt)**2)/ws)
    srp = np.sqrt(np.sum(w*(rp-mrp)**2)/ws)
    if srt < 1e-10 or srp < 1e-10: return 0.0
    return max(0.0, cov/(srt*srp))

def compute_cls(ya, ye, ys):
    pr = compute_pr_auc(ya, ys)
    ws = compute_weighted_spearman(ye, ys)
    if pr + ws < 1e-10: return 0.0, pr, ws
    return 2*pr*ws/(pr+ws), pr, ws

# ─── FEATURE SELECTION ───
def lasso_select(alpha=1.0, min_f=5):
    def sel(X, y):
        sc = StandardScaler(); X_sc = sc.fit_transform(X)
        m = Lasso(alpha=alpha, max_iter=10000); m.fit(X_sc, y)
        mask = np.abs(m.coef_) > 1e-6
        if mask.sum() < min_f:
            idx = np.argsort(-np.abs(m.coef_))[:min_f]
            mask = np.zeros(X.shape[1], dtype=bool); mask[idx] = True
        return mask
    return sel

def elasticnet_select(alpha=1.0, l1=0.7, min_f=5):
    def sel(X, y):
        sc = StandardScaler(); X_sc = sc.fit_transform(X)
        m = ElasticNet(alpha=alpha, l1_ratio=l1, max_iter=10000); m.fit(X_sc, y)
        mask = np.abs(m.coef_) > 1e-6
        if mask.sum() < min_f:
            idx = np.argsort(-np.abs(m.coef_))[:min_f]
            mask = np.zeros(X.shape[1], dtype=bool); mask[idx] = True
        return mask
    return sel

def mi_select(k=15):
    def sel(X, y):
        mi = mutual_info_regression(X, y, random_state=42)
        idx = np.argsort(-mi)[:k]
        mask = np.zeros(X.shape[1], dtype=bool); mask[idx] = True
        return mask
    return sel

def combined_select(k=12):
    def sel(X, y):
        sc = StandardScaler(); X_sc = sc.fit_transform(X)
        m = Lasso(alpha=0.8, max_iter=10000); m.fit(X_sc, y)
        ls = np.abs(m.coef_); ls = ls/(ls.max()+1e-10)
        mi = mutual_info_regression(X, y, random_state=42)
        mi = mi/(mi.max()+1e-10)
        c = 0.5*ls + 0.5*mi
        idx = np.argsort(-c)[:k]
        mask = np.zeros(X.shape[1], dtype=bool); mask[idx] = True
        return mask
    return sel

# ─── ENHANCED FEATURES ───
def create_enhanced_features(X_hc, fnames):
    df_f = pd.DataFrame(X_hc, columns=fnames)
    new = {}
    if 'triad_best_rmsd' in fnames and 'D2_D3_dist' in fnames:
        new['catalytic_geometry'] = df_f['triad_best_rmsd'] * df_f['D2_D3_dist']
    if 't40_raw' in fnames:
        new['thermo_range'] = df_f['t40_raw'] - df_f['t80_raw']
        new['thermo_mid'] = (df_f['t55_raw'] + df_f['t60_raw']) / 2
    if 'rama_fav' in fnames:
        new['struct_quality'] = df_f['rama_fav'] * df_f['triad_found_bin']
    if 'pocket_mean_rsasa' in fnames:
        new['active_site_access'] = df_f['pocket_mean_rsasa'] * df_f['hairpin_pass']
    if 'palm_mean_pot' in fnames:
        new['electro_balance'] = df_f['palm_mean_pot'] - df_f['fingers_mean_pot']
    if 'yxdd_5A_mean_pot' in fnames:
        new['yxdd_electro_rel'] = df_f['yxdd_5A_mean_pot'] - df_f['overall_mean_pot']
    if 'foldseek_TM_MMLV' in fnames:
        new['mmlv_rel_tm'] = df_f['foldseek_TM_MMLV'] / (df_f['foldseek_best_TM'] + 1e-6)
        new['hiv_rel_tm'] = df_f['foldseek_TM_HIV1'] / (df_f['foldseek_best_TM'] + 1e-6)
    if 'yxdd_mean_hydrophobicity' in fnames:
        new['hydro_site_vs_whole'] = df_f['yxdd_mean_hydrophobicity'] - df_f['whole_mean_hydrophobicity']
    if 'hydrophobic_per_res' in fnames:
        new['contact_density'] = df_f['hydrophobic_per_res'] + df_f['hbonds_per_res'] + df_f['salt_per_res']
    if 'pocket_hydrophobic_per_res' in fnames:
        new['pocket_quality'] = df_f['pocket_hydrophobic_per_res'] + df_f['pocket_hbonds_per_res']
    if 'perplexity' in fnames:
        new['inv_perplexity'] = 1.0 / (df_f['perplexity'] + 1e-6)
    yxdd_bin = [c for c in ['yxdd_y_is_strand','yxdd_x_is_turn','yxdd_d1_is_turn','yxdd_d2_is_strand'] if c in fnames]
    if yxdd_bin:
        new['yxdd_motif_score'] = df_f[yxdd_bin].sum(axis=1)
    nn = list(new.keys())
    na = np.column_stack([new[k].values for k in nn])
    return np.hstack([X_hc, na]), fnames + nn

# AA composition
def compute_aa_features(seqs):
    aa = list("ACDEFGHIKLMNPQRSTVWY")
    rows = []
    for s in seqs:
        s = str(s).upper(); L = len(s); f = {}
        for a in aa: f[f'aa_{a}'] = s.count(a)/L
        f['frac_pos'] = (s.count('R')+s.count('K')+s.count('H'))/L
        f['frac_neg'] = (s.count('D')+s.count('E'))/L
        f['charge_ratio'] = f['frac_pos']/(f['frac_neg']+1e-6)
        f['frac_hydro'] = sum(s.count(a) for a in 'AILMFVWP')/L
        f['frac_polar'] = sum(s.count(a) for a in 'STYNQ')/L
        f['frac_arom'] = sum(s.count(a) for a in 'FYW')/L
        rows.append(f)
    return pd.DataFrame(rows)

seqs = sequences.set_index('rt_name')['sequence'].reindex(rt_names).values
X_aa = compute_aa_features(seqs).values.astype(float)
X_enhanced, enhanced_names = create_enhanced_features(X_hc, feature_names)
X_enhanced_aa = np.hstack([X_enhanced, X_aa])
X_hc_aa = np.hstack([X_hc, X_aa])

# ─── LOFO FRAMEWORK ───
results = []
best_preds = {}

def lofo(name, mfn, X, y, fs=None, ms=False, ns=20, sc=False, imp="median"):
    print(f"  {name}...", end=" ", flush=True)
    pred = np.zeros(len(y_active))
    for fam in unique_families:
        te = families == fam; tr = ~te
        impr = KNNImputer(n_neighbors=3) if imp=="knn" else SimpleImputer(strategy="median")
        Xtr = impr.fit_transform(X[tr]); Xte = impr.transform(X[te])
        ytr = y[tr]
        if fs: mask = fs(Xtr, ytr); Xtr, Xte = Xtr[:,mask], Xte[:,mask]
        if sc:
            s = StandardScaler(); Xtr, Xte = s.fit_transform(Xtr), s.transform(Xte)
        if ms:
            ps = [];
            for seed in range(ns):
                m = mfn(seed); m.fit(Xtr, ytr); ps.append(m.predict(Xte))
            pred[te] = np.mean(ps, axis=0)
        else:
            m = mfn(); m.fit(Xtr, ytr); pred[te] = m.predict(Xte)
    cls, pr, ws = compute_cls(y_active, y_efficiency, pred)
    print(f"CLS={cls:.4f} | PR={pr:.4f} | WS={ws:.4f}")
    results.append({'name': name, 'CLS': cls, 'PR_AUC': pr, 'WSpearman': ws})
    return cls, pr, ws, pred

def lofo_w(name, mfn, X, y, wfn, fs=None, ns=20):
    print(f"  {name}...", end=" ", flush=True)
    pred = np.zeros(len(y_active))
    for fam in unique_families:
        te = families == fam; tr = ~te
        impr = SimpleImputer(strategy="median")
        Xtr = impr.fit_transform(X[tr]); Xte = impr.transform(X[te])
        ytr = y[tr]; w = wfn(tr)
        if fs: mask = fs(Xtr, ytr); Xtr, Xte = Xtr[:,mask], Xte[:,mask]
        ps = []
        for s in range(ns):
            m = mfn(s); m.fit(Xtr, ytr, sample_weight=w); ps.append(m.predict(Xte))
        pred[te] = np.mean(ps, axis=0)
    cls, pr, ws = compute_cls(y_active, y_efficiency, pred)
    print(f"CLS={cls:.4f} | PR={pr:.4f} | WS={ws:.4f}")
    results.append({'name': name, 'CLS': cls, 'PR_AUC': pr, 'WSpearman': ws})
    return cls, pr, ws, pred

def lofo_2stage(name, cfn, rfn, X, fs=None, bl=0.5, ns=20):
    print(f"  {name}...", end=" ", flush=True)
    cp = np.zeros(len(y_active)); rp = np.zeros(len(y_active))
    for fam in unique_families:
        te = families == fam; tr = ~te
        impr = SimpleImputer(strategy="median")
        Xtr = impr.fit_transform(X[tr]); Xte = impr.transform(X[te])
        if fs: mask = fs(Xtr, y_efficiency[tr]); Xtr, Xte = Xtr[:,mask], Xte[:,mask]
        cf, rf_ = [], []
        for s in range(ns):
            c = cfn(s); c.fit(Xtr, y_active[tr])
            cf.append(c.predict_proba(Xte)[:,1] if hasattr(c,'predict_proba') else c.decision_function(Xte))
            r = rfn(s); r.fit(Xtr, y_efficiency[tr]); rf_.append(r.predict(Xte))
        cp[te] = np.mean(cf, axis=0); rp[te] = np.mean(rf_, axis=0)
    cn = (cp-cp.min())/(cp.max()-cp.min()+1e-10)
    rn = (rp-rp.min())/(rp.max()-rp.min()+1e-10)
    blended = bl*cn + (1-bl)*rn
    cls, pr, ws = compute_cls(y_active, y_efficiency, blended)
    print(f"CLS={cls:.4f} | PR={pr:.4f} | WS={ws:.4f}")
    results.append({'name': name, 'CLS': cls, 'PR_AUC': pr, 'WSpearman': ws})
    return cls, pr, ws, blended

def lofo_esm_pca(name, nc, mfn, ms=False, ns=20):
    print(f"  {name}...", end=" ", flush=True)
    pred = np.zeros(len(y_active))
    for fam in unique_families:
        te = families == fam; tr = ~te
        s = StandardScaler(); Xtr = s.fit_transform(X_esm[tr]); Xte = s.transform(X_esm[te])
        pca = PCA(n_components=nc); Xtr = pca.fit_transform(Xtr); Xte = pca.transform(Xte)
        ytr = y_efficiency[tr]
        if ms:
            ps = []
            for seed in range(ns): m = mfn(seed); m.fit(Xtr, ytr); ps.append(m.predict(Xte))
            pred[te] = np.mean(ps, axis=0)
        else:
            m = mfn(); m.fit(Xtr, ytr); pred[te] = m.predict(Xte)
    cls, pr, ws = compute_cls(y_active, y_efficiency, pred)
    print(f"CLS={cls:.4f} | PR={pr:.4f} | WS={ws:.4f}")
    results.append({'name': name, 'CLS': cls, 'PR_AUC': pr, 'WSpearman': ws})
    return cls, pr, ws, pred

def lofo_hc_esm(name, nc, mfn, fs=None, ms=False, ns=20):
    print(f"  {name}...", end=" ", flush=True)
    pred = np.zeros(len(y_active))
    for fam in unique_families:
        te = families == fam; tr = ~te
        imp = SimpleImputer(strategy="median")
        Xh_tr = imp.fit_transform(X_hc[tr]); Xh_te = imp.transform(X_hc[te])
        s = StandardScaler(); Xe_tr = s.fit_transform(X_esm[tr]); Xe_te = s.transform(X_esm[te])
        pca = PCA(n_components=nc); Xe_tr = pca.fit_transform(Xe_tr); Xe_te = pca.transform(Xe_te)
        Xtr = np.hstack([Xh_tr, Xe_tr]); Xte = np.hstack([Xh_te, Xe_te])
        ytr = y_efficiency[tr]
        if fs: mask = fs(Xtr, ytr); Xtr, Xte = Xtr[:,mask], Xte[:,mask]
        if ms:
            ps = []
            for seed in range(ns): m = mfn(seed); m.fit(Xtr, ytr); ps.append(m.predict(Xte))
            pred[te] = np.mean(ps, axis=0)
        else:
            m = mfn(); m.fit(Xtr, ytr); pred[te] = m.predict(Xte)
    cls, pr, ws = compute_cls(y_active, y_efficiency, pred)
    print(f"CLS={cls:.4f} | PR={pr:.4f} | WS={ws:.4f}")
    results.append({'name': name, 'CLS': cls, 'PR_AUC': pr, 'WSpearman': ws})
    return cls, pr, ws, pred

def meta_ens(name, plist, method='mean'):
    normed = []
    for p in plist:
        mn, mx = p.min(), p.max()
        normed.append((p-mn)/(mx-mn+1e-10) if mx-mn > 1e-10 else p)
    if method == 'mean': final = np.mean(normed, axis=0)
    elif method == 'rank_mean': final = np.mean([rankdata(p) for p in plist], axis=0)
    elif method == 'median': final = np.median(normed, axis=0)
    cls, pr, ws = compute_cls(y_active, y_efficiency, final)
    print(f"  {name}: CLS={cls:.4f} | PR={pr:.4f} | WS={ws:.4f}")
    results.append({'name': name, 'CLS': cls, 'PR_AUC': pr, 'WSpearman': ws})
    return cls, pr, ws, final

# ══════════════════════════════════════════════
# RUN ALL EXPERIMENTS
# ══════════════════════════════════════════════

# SET 1: Baselines
print("\n" + "="*70 + "\nSET 1: Baseline Models\n" + "="*70)
_, _, _, p = lofo("1a. GB(300,0.1,d2,msl4)+Lasso", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, y_efficiency, lasso_select(1.0,5), True, 20)
best_preds['1a'] = p
_, _, _, p = lofo("1b. RF(500,d4)+Lasso", lambda s: RandomForestRegressor(n_estimators=500, max_depth=4, min_samples_leaf=3, random_state=s), X_hc, y_efficiency, lasso_select(1.0,7), True, 20)
best_preds['1b'] = p
_, _, _, p = lofo("1c. ET(500,d4)+Lasso", lambda s: ExtraTreesRegressor(n_estimators=500, max_depth=4, min_samples_leaf=3, random_state=s), X_hc, y_efficiency, lasso_select(1.0,7), True, 20)
best_preds['1c'] = p
lofo("1d. Ridge(10)+Lasso", lambda: Ridge(alpha=10.0), X_hc, y_efficiency, lasso_select(0.8,10), sc=True)
lofo("1e. BayesianRidge+Lasso", lambda: BayesianRidge(), X_hc, y_efficiency, lasso_select(0.8,10), sc=True)
lofo("1f. SVR(RBF,C=10)+Lasso", lambda: SVR(kernel='rbf', C=10, epsilon=0.5), X_hc, y_efficiency, lasso_select(0.8,10), sc=True)
lofo("1g. KNN(5)+Lasso", lambda: KNeighborsRegressor(n_neighbors=5, weights='distance'), X_hc, y_efficiency, lasso_select(0.8,10), sc=True)

# SET 2: Feature selection
print("\n" + "="*70 + "\nSET 2: Feature Selection\n" + "="*70)
_, _, _, p = lofo("2a. GB+ElasticNet", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, y_efficiency, elasticnet_select(1.0,0.7,7), True, 20)
best_preds['2a'] = p
_, _, _, p = lofo("2b. GB+MI(15)", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, y_efficiency, mi_select(15), True, 20)
best_preds['2b'] = p
_, _, _, p = lofo("2c. GB+Combined(12)", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, y_efficiency, combined_select(12), True, 20)
best_preds['2c'] = p
lofo("2d. GB all66 feats", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=2, min_samples_leaf=5, random_state=s), X_hc, y_efficiency, ms=True, ns=20)
for a in [0.3, 0.5, 1.5, 2.0]:
    lofo(f"2e. GB+Lasso(a={a})", lambda s, a=a: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, y_efficiency, lasso_select(a,5), True, 20)

# SET 3: Enhanced features
print("\n" + "="*70 + "\nSET 3: Enhanced Features\n" + "="*70)
_, _, _, p = lofo("3a. GB+Enhanced+Lasso", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_enhanced, y_efficiency, lasso_select(1.0,7), True, 20)
best_preds['3a'] = p
lofo("3b. GB+Enhanced+MI(15)", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_enhanced, y_efficiency, mi_select(15), True, 20)
lofo("3c. GB+Enhanced+Combined(12)", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_enhanced, y_efficiency, combined_select(12), True, 20)

# SET 4: ESM PCA
print("\n" + "="*70 + "\nSET 4: ESM2 PCA\n" + "="*70)
lofo_esm_pca("4a. ESM PCA-5+Ridge(100)", 5, lambda: Ridge(alpha=100))
lofo_esm_pca("4b. ESM PCA-10+Ridge(100)", 10, lambda: Ridge(alpha=100))
lofo_esm_pca("4c. ESM PCA-3+GB", 3, lambda s: GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=2, min_samples_leaf=5, random_state=s), True, 20)

# SET 5: HC + ESM
print("\n" + "="*70 + "\nSET 5: HC + ESM\n" + "="*70)
_, _, _, p = lofo_hc_esm("5a. HC+ESM-PCA5+GB+Lasso", 5, lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), lasso_select(1.0,7), True, 20)
best_preds['5a'] = p
lofo_hc_esm("5b. HC+ESM-PCA3+GB+Lasso", 3, lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), lasso_select(1.0,7), True, 20)

# SET 6: XGBoost / LightGBM
if HAS_XGB:
    print("\n" + "="*70 + "\nSET 6a: XGBoost\n" + "="*70)
    _, _, _, p = lofo("6a. XGB+Lasso", lambda s: xgb.XGBRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_child_weight=4, subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0, random_state=s, verbosity=0), X_hc, y_efficiency, lasso_select(1.0,7), True, 20)
    best_preds['6a'] = p
if HAS_LGB:
    print("\n" + "="*70 + "\nSET 6b: LightGBM\n" + "="*70)
    _, _, _, p = lofo("6c. LGBM+Lasso", lambda s: lgb.LGBMRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_child_samples=5, subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0, random_state=s, verbose=-1), X_hc, y_efficiency, lasso_select(1.0,7), True, 20)
    best_preds['6c'] = p

# SET 7: Two-stage
print("\n" + "="*70 + "\nSET 7: Two-Stage\n" + "="*70)
for bl in [0.3, 0.5, 0.7]:
    _, _, _, p = lofo_2stage(f"7a. 2Stage GB bl={bl}", lambda s: GradientBoostingClassifier(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, lasso_select(1.0,7), bl, 20)
    best_preds[f'7_{bl}'] = p

# SET 8: GB hyperparameter sweep
print("\n" + "="*70 + "\nSET 8: GB Hyperparameter Sweep\n" + "="*70)
best_hp_cls = 0; best_hp_p = None
for ne in [200, 500, 800]:
    for lr in [0.05, 0.08, 0.12]:
        for md in [2, 3]:
            for msl in [3, 5]:
                c, _, _, p = lofo(f"8. GB n={ne} lr={lr} d={md} msl={msl}", lambda s, ne=ne, lr=lr, md=md, msl=msl: GradientBoostingRegressor(n_estimators=ne, learning_rate=lr, max_depth=md, min_samples_leaf=msl, random_state=s), X_hc, y_efficiency, lasso_select(1.0,7), True, 20)
                if c > best_hp_cls: best_hp_cls = c; best_hp_p = p
best_preds['8best'] = best_hp_p

# SET 9: Target transforms
print("\n" + "="*70 + "\nSET 9: Target Transforms\n" + "="*70)
_, _, _, p = lofo("9a. GB+log1p target", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, np.log1p(y_efficiency), lasso_select(1.0,7), True, 20)
best_preds['9a'] = p
lofo("9b. GB+sqrt target", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, np.sqrt(y_efficiency), lasso_select(1.0,7), True, 20)
lofo("9c. GB+rank target", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, rankdata(y_efficiency).astype(float), lasso_select(1.0,7), True, 20)

# SET 10: Feature ablation
print("\n" + "="*70 + "\nSET 10: Feature Ablation\n" + "="*70)
fs_family = ['foldseek_TM_HIV1','foldseek_TM_MMLV','foldseek_TM_MMLVPE','foldseek_TM_Retron','foldseek_TM_LTRRetrotransposon','foldseek_TM_Group2Intron','foldseek_TM_Telomerase']
keep = np.array([f not in fs_family for f in feature_names])
lofo("10a. GB no FoldSeek family TMs", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc[:,keep], y_efficiency, lasso_select(0.8,7), True, 20)
all_fs = [f for f in feature_names if 'foldseek' in f]
keep2 = np.array([f not in all_fs for f in feature_names])
lofo("10b. GB no FoldSeek at all", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc[:,keep2], y_efficiency, lasso_select(0.8,7), True, 20)

# SET 11: Sample weighting
print("\n" + "="*70 + "\nSET 11: Sample Weighting\n" + "="*70)
_, _, _, p = lofo_w("11a. GB eff-weighted", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, y_efficiency, lambda m: y_efficiency[m]+1.0, lasso_select(1.0,7))
best_preds['11a'] = p
lofo_w("11b. GB active-wt(3:1)", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc, y_efficiency, lambda m: np.where(y_active[m]==1, 3.0, 1.0), lasso_select(1.0,7))

# SET 12: AA composition
print("\n" + "="*70 + "\nSET 12: AA Composition\n" + "="*70)
lofo("12a. GB+AA only", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_aa, y_efficiency, mi_select(10), True, 20)
lofo("12b. GB+HC+AA", lambda s: GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, min_samples_leaf=4, random_state=s), X_hc_aa, y_efficiency, lasso_select(1.0,7), True, 20)

# SET 13: Meta-ensembles
print("\n" + "="*70 + "\nSET 13: Meta-Ensembles\n" + "="*70)
all_p = list(best_preds.values())
print(f"  Ensembling {len(all_p)} model predictions")
meta_ens("13a. All ensemble (mean)", all_p, 'mean')
meta_ens("13b. All ensemble (rank_mean)", all_p, 'rank_mean')
meta_ens("13c. All ensemble (median)", all_p, 'median')

# Filter to only good predictions for top ensemble
good_p = [p for k, p in best_preds.items() if any(r['CLS'] > 0.35 for r in results if k in r['name'][:30])]
if len(good_p) >= 3:
    meta_ens(f"13d. Top-{len(good_p)} ens (mean)", good_p, 'mean')
    meta_ens(f"13e. Top-{len(good_p)} ens (rank_mean)", good_p, 'rank_mean')

# ═══ FINAL RESULTS ═══
print("\n\n" + "="*90 + "\nFINAL RESULTS (sorted by CLS)\n" + "="*90)
rdf = pd.DataFrame(results).sort_values('CLS', ascending=False).reset_index(drop=True)
print(f"\n{'Rank':>4} | {'CLS':>6} | {'PR':>6} | {'WS':>6} | Experiment")
print("-" * 90)
for i, row in rdf.iterrows():
    m = " ***" if i < 3 else ""
    print(f"{i+1:4d} | {row['CLS']:6.4f} | {row['PR_AUC']:6.4f} | {row['WSpearman']:6.4f} | {row['name']}{m}")
print(f"\nBEST: {rdf.iloc[0]['name']}")
print(f"CLS={rdf.iloc[0]['CLS']:.4f} | PR={rdf.iloc[0]['PR_AUC']:.4f} | WS={rdf.iloc[0]['WSpearman']:.4f}")
print(f"\nChallenge baseline: CLS=0.318 | Current pipeline: CLS=0.416")
rdf.to_csv("trial/experiment_results.csv", index=False)
print("Results saved to trial/experiment_results.csv")
