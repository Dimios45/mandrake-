"""
Validate that ensemble weights aren't overfitting to LOFO predictions.
We need to check that finding weights via grid search over pooled predictions
is not inflating CLS.

Approach: nested ensemble selection — for each LOFO fold, find ensemble weights
using only the other 6 folds' predictions, then apply to held-out fold.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve, auc, f1_score
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.svm import SVR
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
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

# ─── APPROACH: Fixed-weight ensemble (no weight optimization on test data) ───
# Use the component models that showed the best CLS individually,
# and use equal or theoretically motivated weights.

print("="*70)
print("VALIDATION: Nested Ensemble Weight Selection")
print("="*70)

# Generate per-fold predictions for each component model
# Each model produces 57 out-of-fold predictions via LOFO
# We then find weights using nested selection

def generate_lofo_preds():
    """Generate LOFO predictions for each component model."""
    preds = {}

    # Model 1: GB active-weighted (best individual CLS=0.5324)
    print("  Generating: GB active-weighted...")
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
    preds['wt_act'] = pred
    c,p,w = CLS(y_act,y_eff,pred)
    print(f"    CLS={c:.4f}")

    # Model 2: ESM PCA5+Ridge (best ranker WS=0.63)
    print("  Generating: ESM PCA5+Ridge...")
    pred = np.zeros(len(y_act))
    for f in uf:
        te=fam==f; tr=~te
        sc=StandardScaler(); Xtr=sc.fit_transform(Xesm[tr]); Xte=sc.transform(Xesm[te])
        pca=PCA(n_components=5); Xtr=pca.fit_transform(Xtr); Xte=pca.transform(Xte)
        m=Ridge(alpha=100); m.fit(Xtr,y_eff[tr]); pred[te]=m.predict(Xte)
    preds['esm_ridge'] = pred
    c,p,w = CLS(y_act,y_eff,pred)
    print(f"    CLS={c:.4f}")

    # Model 3: GB(800,0.05) standard
    print("  Generating: GB(800,0.05)...")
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
    preds['gb800'] = pred
    c,p,w = CLS(y_act,y_eff,pred)
    print(f"    CLS={c:.4f}")

    # Model 4: SVR(C=100)
    print("  Generating: SVR(C=100)...")
    pred = np.zeros(len(y_act))
    for f in uf:
        te=fam==f; tr=~te
        imp=SimpleImputer(strategy="median"); Xtr=imp.fit_transform(Xhc[tr]); Xte=imp.transform(Xhc[te])
        mask=lsel(0.8,10)(Xtr,y_eff[tr]); Xtr,Xte=Xtr[:,mask],Xte[:,mask]
        sc=StandardScaler(); Xtr=sc.fit_transform(Xtr); Xte=sc.transform(Xte)
        m=SVR(kernel='rbf',C=100,epsilon=0.5); m.fit(Xtr,y_eff[tr]); pred[te]=m.predict(Xte)
    preds['svr100'] = pred
    c,p,w = CLS(y_act,y_eff,pred)
    print(f"    CLS={c:.4f}")

    return preds

preds = generate_lofo_preds()

# ─── VALIDATION METHOD 1: Nested weight selection ───
print("\n" + "="*70)
print("METHOD 1: Nested Ensemble Weight Selection")
print("="*70)
print("For each held-out family, find weights on remaining families, apply to held-out")

def norm(p):
    mn,mx=p.min(),p.max()
    return (p-mn)/(mx-mn+1e-10) if mx-mn>1e-10 else p

model_keys = list(preds.keys())
nested_final = np.zeros(len(y_act))

for held_out in uf:
    test_mask = fam == held_out
    train_mask = ~test_mask

    # Normalize predictions based on training predictions only
    normed_train = {}
    normed_test = {}
    for k in model_keys:
        tr_pred = preds[k][train_mask]
        te_pred = preds[k][test_mask]
        mn, mx = tr_pred.min(), tr_pred.max()
        if mx - mn > 1e-10:
            normed_train[k] = (tr_pred - mn) / (mx - mn)
            normed_test[k] = (te_pred - mn) / (mx - mn)
        else:
            normed_train[k] = tr_pred
            normed_test[k] = te_pred

    # Find best weights on training folds
    best_c = -1
    best_w = None

    for w1 in np.arange(0.0, 1.05, 0.1):
        for w2 in np.arange(0.0, 1.05-w1, 0.1):
            for w3 in np.arange(0.0, 1.05-w1-w2, 0.1):
                w4 = round(1.0-w1-w2-w3, 2)
                if w4 < -0.01: continue
                w4 = max(0, w4)

                ws = [w1, w2, w3, w4]
                combined = np.zeros(train_mask.sum())
                for i, k in enumerate(model_keys):
                    combined += ws[i] * normed_train[k]

                # Check if both classes present in training
                ya_tr = y_act[train_mask]
                ye_tr = y_eff[train_mask]
                if ya_tr.sum() == 0 or ya_tr.sum() == len(ya_tr):
                    continue

                c, _, _ = CLS(ya_tr, ye_tr, combined)
                if c > best_c:
                    best_c = c
                    best_w = ws

    # Apply to test fold
    combined_test = np.zeros(test_mask.sum())
    for i, k in enumerate(model_keys):
        combined_test += best_w[i] * normed_test[k]

    nested_final[test_mask] = combined_test
    print(f"  {held_out:25s}: weights={[f'{w:.1f}' for w in best_w]} (train CLS={best_c:.4f})")

c_nested, p_nested, w_nested = CLS(y_act, y_eff, nested_final)
print(f"\n  NESTED ENSEMBLE CLS: {c_nested:.4f} | PR={p_nested:.4f} | WS={w_nested:.4f}")

# ─── VALIDATION METHOD 2: Fixed equal weights ───
print("\n" + "="*70)
print("METHOD 2: Fixed Equal Weights (no optimization)")
print("="*70)

normed_all = [norm(preds[k]) for k in model_keys]
equal_avg = np.mean(normed_all, axis=0)
c_eq, p_eq, w_eq = CLS(y_act, y_eff, equal_avg)
print(f"  Equal-weight ensemble: CLS={c_eq:.4f} | PR={p_eq:.4f} | WS={w_eq:.4f}")

# ─── VALIDATION METHOD 3: Fixed theoretically-motivated weights ───
print("\n" + "="*70)
print("METHOD 3: Fixed Theory-Based Weights")
print("="*70)

# Weight ESM heavily for ranking, HC models for classification
# CLS = harmonic mean, so we want both PR and WS to be high
# ESM excels at WS, HC models at PR
for esm_w in [0.3, 0.4, 0.5, 0.6]:
    hc_w = (1.0 - esm_w) / 3.0  # split rest among 3 HC models
    ws_arr = [hc_w, esm_w, hc_w, hc_w]  # wt_act, esm, gb800, svr100
    combined = np.zeros(len(y_act))
    for i, k in enumerate(model_keys):
        combined += ws_arr[i] * norm(preds[k])
    c, p, w = CLS(y_act, y_eff, combined)
    print(f"  ESM_w={esm_w:.1f}: CLS={c:.4f} | PR={p:.4f} | WS={w:.4f}")

# ─── VALIDATION METHOD 4: Rank-based ensemble (no weights needed) ───
print("\n" + "="*70)
print("METHOD 4: Rank-Based Ensemble (parameter-free)")
print("="*70)

from scipy.stats import rankdata
rank_preds = [rankdata(preds[k]) for k in model_keys]
rank_avg = np.mean(rank_preds, axis=0)
c_rank, p_rank, w_rank = CLS(y_act, y_eff, rank_avg)
print(f"  Rank-mean ensemble: CLS={c_rank:.4f} | PR={p_rank:.4f} | WS={w_rank:.4f}")

# ─── VALIDATION METHOD 5: Permutation test on ensemble ───
print("\n" + "="*70)
print("METHOD 5: Permutation Test (shuffle labels)")
print("="*70)

# Use the nested ensemble predictions (most honest)
rng = np.random.RandomState(42)
perm_cls_vals = []
for _ in range(200):
    idx = rng.permutation(len(y_act))
    c, _, _ = CLS(y_act[idx], y_eff[idx], nested_final)
    perm_cls_vals.append(c)

perm_cls_vals = np.array(perm_cls_vals)
p_value = (perm_cls_vals >= c_nested).sum() / len(perm_cls_vals)
print(f"  Real CLS (nested): {c_nested:.4f}")
print(f"  Permutation: mean={perm_cls_vals.mean():.4f}, max={perm_cls_vals.max():.4f}")
print(f"  p-value: {p_value:.4f} ({'SIGNIFICANT' if p_value < 0.05 else 'NOT SIGNIFICANT'})")

# ─── SUMMARY ───
print("\n" + "="*70)
print("VALIDATION SUMMARY")
print("="*70)
print(f"  Optimized weights (full data):  CLS=0.6530  ← potentially optimistic")
print(f"  Nested weight selection:        CLS={c_nested:.4f}  ← honest estimate")
print(f"  Fixed equal weights:            CLS={c_eq:.4f}")
print(f"  Rank-mean (parameter-free):     CLS={c_rank:.4f}")
print(f"  Permutation p-value:            {p_value:.4f}")
print(f"  Challenge baseline:             CLS=0.318")
print(f"  Previous pipeline:              CLS=0.416")

# The nested and rank-mean results are the most honest.
# Use the nested approach for the final pipeline.
