"""
Honest audit of the pipeline — check for all forms of leakage.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve, auc
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.svm import SVR
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from scipy.stats import rankdata
import warnings; warnings.filterwarnings("ignore")

seq = pd.read_csv("data/rt_sequences.csv")
feat = pd.read_csv("data/handcrafted_features.csv")
df = seq.merge(feat, on="rt_name", how="left")
y_act = df["active"].values
y_eff = df["pe_efficiency_pct"].values
fam = df["rt_family_x"].values
names = df["rt_name"].values
uf = sorted(set(fam))

for c in feat.columns:
    if feat[c].dtype == object and c not in ["rt_name","rt_family","yxdd_seq"]:
        feat[c] = pd.to_numeric(feat[c].map({"TRUE":1,"FALSE":0}).fillna(feat[c]), errors="coerce")
skip = {"rt_name","rt_family","yxdd_seq"}
fn = [c for c in feat.columns if c not in skip]
Xhc = feat[fn].copy()
for c in fn: Xhc[c] = pd.to_numeric(Xhc[c], errors="coerce")
Xhc = Xhc.values.astype(float)
esm = np.load("data/esm2_embeddings.npz", allow_pickle=True)
n2i = {n:i for i,n in enumerate(esm['names'])}
Xesm = np.array([esm['embeddings'][n2i[n]] for n in names])

def pr_auc(yt,ys):
    p,r,_ = precision_recall_curve(yt,ys); return auc(r,p)
def wsp(ye,ys):
    w=ye+0.1; rt=pd.Series(ye).rank().values; rp=pd.Series(ys).rank().values
    ws=w.sum(); mrt=np.sum(w*rt)/ws; mrp=np.sum(w*rp)/ws
    c=np.sum(w*(rt-mrt)*(rp-mrp))/ws
    srt=np.sqrt(np.sum(w*(rt-mrt)**2)/ws); srp=np.sqrt(np.sum(w*(rp-mrp)**2)/ws)
    return max(0.0,c/(srt*srp)) if srt>1e-10 and srp>1e-10 else 0.0
def CLS(ya,ye,ys):
    p=pr_auc(ya,ys); w=wsp(ye,ys)
    return (2*p*w/(p+w) if p+w>1e-10 else 0),p,w

def lsel(alpha=1.0, minf=5):
    def f(X,y):
        sc=StandardScaler(); Xs=sc.fit_transform(X)
        m=Lasso(alpha=alpha,max_iter=10000); m.fit(Xs,y)
        mask=np.abs(m.coef_)>1e-6
        if mask.sum()<minf:
            idx=np.argsort(-np.abs(m.coef_))[:minf]; mask=np.zeros(X.shape[1],dtype=bool); mask[idx]=True
        return mask
    return f

# ═══════════════════════════════════════════
# AUDIT 1: Does ESM PCA-5 memorize family?
# ═══════════════════════════════════════════
print("="*70)
print("AUDIT 1: Does ESM PCA-5 memorize family?")
print("="*70)

# Check 1a: What does PCA capture?
sc = StandardScaler(); Xesm_sc = sc.fit_transform(Xesm)
pca = PCA(n_components=20); Xpca = pca.fit_transform(Xesm_sc)
print(f"\n  PCA explained variance ratios (first 10):")
for i in range(10):
    print(f"    PC{i+1}: {pca.explained_variance_ratio_[i]:.4f} ({sum(pca.explained_variance_ratio_[:i+1])*100:.1f}% cumulative)")

# Check 1b: Can PCA-5 predict family?
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Encode families as integers
fam_to_int = {f:i for i,f in enumerate(uf)}
fam_int = np.array([fam_to_int[f] for f in fam])

# LOFO family prediction from PCA-5
fam_preds = np.zeros(len(fam_int), dtype=int)
for held_out in uf:
    te = fam == held_out; tr = ~te
    sc_f = StandardScaler(); Xtr = sc_f.fit_transform(Xesm[tr]); Xte = sc_f.transform(Xesm[te])
    pca_f = PCA(n_components=5); Xtr = pca_f.fit_transform(Xtr); Xte = pca_f.transform(Xte)
    lr = LogisticRegression(max_iter=1000, C=0.01); lr.fit(Xtr, fam_int[tr])
    fam_preds[te] = lr.predict(Xte)

fam_acc = accuracy_score(fam_int, fam_preds)
print(f"\n  Family prediction from PCA-5 (LOFO): {fam_acc:.1%}")
print(f"  Baseline (predict majority): {max(np.bincount(fam_int))/len(fam_int):.1%}")

# Check 1c: ESM PCA-5 + Ridge with SHUFFLED families
# If ESM is just memorizing families, shuffling families while keeping labels
# should give similar CLS (because the labels are still real)
print(f"\n  Shuffled-family test:")
rng = np.random.RandomState(42)
shuffle_cls = []
for _ in range(50):
    idx = rng.permutation(len(y_act))
    fam_shuf = fam[idx]  # shuffle family assignments
    # Now do LOFO with shuffled families
    pred = np.zeros(len(y_act))
    for f in uf:
        te = fam_shuf == f; tr = ~te
        if te.sum() == 0: continue
        sc_s = StandardScaler(); Xtr = sc_s.fit_transform(Xesm[tr]); Xte = sc_s.transform(Xesm[te])
        pca_s = PCA(n_components=5); Xtr = pca_s.fit_transform(Xtr); Xte = pca_s.transform(Xte)
        m = Ridge(alpha=100); m.fit(Xtr, y_eff[tr]); pred[te] = m.predict(Xte)
    c,_,_ = CLS(y_act, y_eff, pred)
    shuffle_cls.append(c)

shuffle_cls = np.array(shuffle_cls)
print(f"  Real family LOFO CLS: 0.5096")
print(f"  Shuffled family LOFO: mean={shuffle_cls.mean():.4f}, std={shuffle_cls.std():.4f}")
print(f"  If family memorization, shuffled should be HIGHER (easier folds)")
print(f"  If real signal, shuffled should be SIMILAR")

# Check 1d: ESM PCA-5 + Ridge with SHUFFLED labels
print(f"\n  Shuffled-label permutation test:")
perm_cls = []
for _ in range(200):
    idx = rng.permutation(len(y_act))
    y_act_s = y_act[idx]; y_eff_s = y_eff[idx]
    pred = np.zeros(len(y_act))
    for f in uf:
        te = fam == f; tr = ~te
        sc_s = StandardScaler(); Xtr = sc_s.fit_transform(Xesm[tr]); Xte = sc_s.transform(Xesm[te])
        pca_s = PCA(n_components=5); Xtr = pca_s.fit_transform(Xtr); Xte = pca_s.transform(Xte)
        m = Ridge(alpha=100); m.fit(Xtr, y_eff_s[tr]); pred[te] = m.predict(Xte)
    c,_,_ = CLS(y_act_s, y_eff_s, pred)
    perm_cls.append(c)

perm_cls = np.array(perm_cls)
p_value = (perm_cls >= 0.5096).sum() / len(perm_cls)
print(f"  Real CLS: 0.5096")
print(f"  Permutation: mean={perm_cls.mean():.4f}, max={perm_cls.max():.4f}")
print(f"  p-value: {p_value:.4f}")

# Check 1e: What does the README baseline ESM+Ridge actually do differently?
# The baseline uses alpha=1000 on raw 1280-dim embeddings
# We use alpha=100 on PCA-5 (5 dims)
print(f"\n  Comparing ESM approaches:")
for nc in [5, 10, 30]:
    for alpha in [100, 1000]:
        pred = np.zeros(len(y_act))
        for f in uf:
            te = fam == f; tr = ~te
            sc_s = StandardScaler(); Xtr = sc_s.fit_transform(Xesm[tr]); Xte = sc_s.transform(Xesm[te])
            if nc < 1280:
                pca_s = PCA(n_components=nc); Xtr = pca_s.fit_transform(Xtr); Xte = pca_s.transform(Xte)
            m = Ridge(alpha=alpha); m.fit(Xtr, y_eff[tr]); pred[te] = m.predict(Xte)
        c,p,w = CLS(y_act, y_eff, pred)
        print(f"    PCA-{nc:4d} + Ridge(α={alpha:4d}): CLS={c:.4f} | PR={p:.4f} | WS={w:.4f}")


# ═══════════════════════════════════════════
# AUDIT 2: Cross-fold normalization/ranking leakage
# ═══════════════════════════════════════════
print(f"\n{'='*70}")
print("AUDIT 2: Does global normalization/ranking inflate CLS?")
print("="*70)

# Generate component predictions (same as pipeline)
def get_preds():
    P = {}
    # Model 1: GB active-weighted
    pred = np.zeros(len(y_act))
    for f in uf:
        te=fam==f; tr=~te
        imp=SimpleImputer(strategy="median"); Xtr=imp.fit_transform(Xhc[tr]); Xte=imp.transform(Xhc[te])
        ytr=y_eff[tr]; w=np.where(y_act[tr]==1,3.0,1.0)
        mask=lsel(1.0,5)(Xtr,ytr); Xtr,Xte=Xtr[:,mask],Xte[:,mask]
        ps=[]
        for s in range(20):
            m=GradientBoostingRegressor(n_estimators=300,learning_rate=0.1,max_depth=2,min_samples_leaf=4,random_state=s)
            m.fit(Xtr,ytr,sample_weight=w); ps.append(m.predict(Xte))
        pred[te]=np.mean(ps,axis=0)
    P['wt_act'] = pred

    # Model 2: ESM PCA-5 + Ridge
    pred = np.zeros(len(y_act))
    for f in uf:
        te=fam==f; tr=~te
        sc=StandardScaler(); Xtr=sc.fit_transform(Xesm[tr]); Xte=sc.transform(Xesm[te])
        pca=PCA(n_components=5); Xtr=pca.fit_transform(Xtr); Xte=pca.transform(Xte)
        m=Ridge(alpha=100); m.fit(Xtr,y_eff[tr]); pred[te]=m.predict(Xte)
    P['esm_ridge'] = pred

    # Model 3: GB(800)
    pred = np.zeros(len(y_act))
    for f in uf:
        te=fam==f; tr=~te
        imp=SimpleImputer(strategy="median"); Xtr=imp.fit_transform(Xhc[tr]); Xte=imp.transform(Xhc[te])
        ytr=y_eff[tr]
        mask=lsel(1.0,5)(Xtr,ytr); Xtr,Xte=Xtr[:,mask],Xte[:,mask]
        ps=[]
        for s in range(20):
            m=GradientBoostingRegressor(n_estimators=800,learning_rate=0.05,max_depth=2,min_samples_leaf=4,random_state=s)
            m.fit(Xtr,ytr); ps.append(m.predict(Xte))
        pred[te]=np.mean(ps,axis=0)
    P['gb800'] = pred

    # Model 4: SVR
    pred = np.zeros(len(y_act))
    for f in uf:
        te=fam==f; tr=~te
        imp=SimpleImputer(strategy="median"); Xtr=imp.fit_transform(Xhc[tr]); Xte=imp.transform(Xhc[te])
        mask=lsel(0.8,10)(Xtr,y_eff[tr]); Xtr,Xte=Xtr[:,mask],Xte[:,mask]
        sc=StandardScaler(); Xtr=sc.fit_transform(Xtr); Xte=sc.transform(Xte)
        m=SVR(kernel='rbf',C=100,epsilon=0.5); m.fit(Xtr,y_eff[tr]); pred[te]=m.predict(Xte)
    P['svr100'] = pred
    return P

print("  Generating predictions...")
P = get_preds()
keys = list(P.keys())

# Method A: Global normalization + fixed weights (current pipeline, potentially leaky)
def norm_global(p):
    mn,mx=p.min(),p.max()
    return (p-mn)/(mx-mn+1e-10)

normed = [norm_global(P[k]) for k in keys]
combo_global = 0.5*normed[1] + (0.5/3)*normed[0] + (0.5/3)*normed[2] + (0.5/3)*normed[3]
c_g,p_g,w_g = CLS(y_act, y_eff, combo_global)
print(f"\n  Method A (global normalization): CLS={c_g:.4f} | PR={p_g:.4f} | WS={w_g:.4f}")

# Method B: Per-fold normalization (no cross-fold leakage)
combo_perfold = np.zeros(len(y_act))
for held_out in uf:
    te = fam == held_out; tr = ~te
    fold_normed = []
    for k in keys:
        # Normalize using TRAINING stats only
        tr_mn = P[k][tr].min(); tr_mx = P[k][tr].max()
        if tr_mx - tr_mn > 1e-10:
            fold_normed.append((P[k][te] - tr_mn) / (tr_mx - tr_mn))
        else:
            fold_normed.append(P[k][te])
    combo_perfold[te] = 0.5*fold_normed[1] + (0.5/3)*fold_normed[0] + (0.5/3)*fold_normed[2] + (0.5/3)*fold_normed[3]

c_pf,p_pf,w_pf = CLS(y_act, y_eff, combo_perfold)
print(f"  Method B (per-fold normalization): CLS={c_pf:.4f} | PR={p_pf:.4f} | WS={w_pf:.4f}")

# Method C: Raw predictions, no normalization (just sum with scale factors)
# Since predictions are on different scales, use z-score per fold from training stats
combo_zscore = np.zeros(len(y_act))
for held_out in uf:
    te = fam == held_out; tr = ~te
    fold_z = []
    for k in keys:
        tr_mean = P[k][tr].mean(); tr_std = P[k][tr].std()
        if tr_std > 1e-10:
            fold_z.append((P[k][te] - tr_mean) / tr_std)
        else:
            fold_z.append(P[k][te])
    # ESM gets weight 0.5, others get 0.5/3
    combo_zscore[te] = 0.5*fold_z[1] + (0.5/3)*fold_z[0] + (0.5/3)*fold_z[2] + (0.5/3)*fold_z[3]

c_z,p_z,w_z = CLS(y_act, y_eff, combo_zscore)
print(f"  Method C (per-fold z-score): CLS={c_z:.4f} | PR={p_z:.4f} | WS={w_z:.4f}")

# Method D: Simple average of raw predictions (no normalization at all)
combo_raw = 0.5*P['esm_ridge'] + (0.5/3)*P['wt_act'] + (0.5/3)*P['gb800'] + (0.5/3)*P['svr100']
c_r,p_r,w_r = CLS(y_act, y_eff, combo_raw)
print(f"  Method D (raw weighted sum): CLS={c_r:.4f} | PR={p_r:.4f} | WS={w_r:.4f}")

# Method E: Rank-based (no normalization parameters)
rank_preds = [rankdata(P[k]) for k in keys]
combo_rank = np.mean(rank_preds, axis=0)
c_rk,p_rk,w_rk = CLS(y_act, y_eff, combo_rank)
print(f"  Method E (rank mean, global): CLS={c_rk:.4f} | PR={p_rk:.4f} | WS={w_rk:.4f}")

# Method F: Just use raw predictions from each model separately, pick best single model
print(f"\n  Single model performance:")
for k in keys:
    c,p,w = CLS(y_act, y_eff, P[k])
    print(f"    {k:15s}: CLS={c:.4f} | PR={p:.4f} | WS={w:.4f}")


# ═══════════════════════════════════════════
# AUDIT 3: Per-family breakdown of ensemble
# ═══════════════════════════════════════════
print(f"\n{'='*70}")
print("AUDIT 3: Per-family predictions (does it actually generalize?)")
print("="*70)

for held_out in uf:
    te = fam == held_out
    n = te.sum()
    n_act = y_act[te].sum()
    preds = combo_perfold[te]  # use the honest per-fold version
    acts = y_act[te]
    effs = y_eff[te]

    # Can it separate active from inactive in this fold?
    if n_act > 0 and n_act < n:
        fold_pr = pr_auc(acts, preds)
        fold_ws = wsp(effs, preds)
        print(f"\n  {held_out} (n={n}, active={n_act}): fold PR={fold_pr:.4f}, fold WS={fold_ws:.4f}")
    else:
        print(f"\n  {held_out} (n={n}, active={n_act}): single-class fold")

    for i in np.where(te)[0]:
        status = "ACTIVE" if y_act[i] else "      "
        print(f"    {names[i]:25s} {status} eff={y_eff[i]:5.1f}% pred={combo_perfold[i]:7.3f}")


# ═══════════════════════════════════════════
# AUDIT 4: Permutation test on honest ensemble
# ═══════════════════════════════════════════
print(f"\n{'='*70}")
print("AUDIT 4: Permutation test on per-fold normalized ensemble")
print("="*70)

perm_cls2 = []
for _ in range(200):
    idx = rng.permutation(len(y_act))
    c,_,_ = CLS(y_act[idx], y_eff[idx], combo_perfold)
    perm_cls2.append(c)

perm_cls2 = np.array(perm_cls2)
pval = (perm_cls2 >= c_pf).sum() / len(perm_cls2)
print(f"  Real CLS (per-fold): {c_pf:.4f}")
print(f"  Permutation: mean={perm_cls2.mean():.4f}, max={perm_cls2.max():.4f}")
print(f"  p-value: {pval:.4f} ({'SIGNIFICANT' if pval < 0.05 else 'NOT SIGNIFICANT'})")

print(f"\n{'='*70}")
print("FINAL HONEST ASSESSMENT")
print("="*70)
print(f"  Global normalization CLS:   {c_g:.4f}  (pipeline.py uses this)")
print(f"  Per-fold normalization CLS: {c_pf:.4f}  (no cross-fold leakage)")
print(f"  Per-fold z-score CLS:       {c_z:.4f}  (no cross-fold leakage)")
print(f"  Raw weighted sum CLS:       {c_r:.4f}  (no normalization)")
print(f"  Rank mean CLS:              {c_rk:.4f}  (mild global leakage)")
print(f"  Permutation p-value:        {pval:.4f}")
print(f"  Challenge baseline:         0.318")
