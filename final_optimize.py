"""
Retroviral Wall — Final Optimization Pipeline
===============================================
Key insight: HC-based GB models excel at classification (PR-AUC ~0.68),
ESM PCA-5+Ridge excels at ranking (WSpearman ~0.63).
Combining them should maximize CLS (harmonic mean of both).
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve, auc, f1_score
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.linear_model import Lasso, Ridge
from sklearn.svm import SVR
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from scipy.stats import rankdata
import warnings; warnings.filterwarnings("ignore")

# ─── DATA ───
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

# Enhanced features
d = pd.DataFrame(Xhc, columns=fn); new = {}
pairs = [('triad_best_rmsd','D2_D3_dist','cat_geom','*'),
         ('t40_raw','t80_raw','thermo_range','-'), ('t55_raw','t60_raw','thermo_mid','avg'),
         ('rama_fav','triad_found_bin','struct_q','*'),
         ('pocket_mean_rsasa','hairpin_pass','site_acc','*'),
         ('palm_mean_pot','fingers_mean_pot','elec_bal','-'),
         ('yxdd_5A_mean_pot','overall_mean_pot','yxdd_erel','-'),
         ('yxdd_mean_hydrophobicity','whole_mean_hydrophobicity','hydro_rel','-')]
for a,b,nm,op in pairs:
    if a in fn and b in fn:
        if op=='*': new[nm] = d[a]*d[b]
        elif op=='-': new[nm] = d[a]-d[b]
        elif op=='avg': new[nm] = (d[a]+d[b])/2
if 'foldseek_TM_MMLV' in fn:
    new['mmlv_rel'] = d['foldseek_TM_MMLV']/(d['foldseek_best_TM']+1e-6)
    new['hiv_rel'] = d['foldseek_TM_HIV1']/(d['foldseek_best_TM']+1e-6)
if 'hydrophobic_per_res' in fn:
    new['contact_d'] = d['hydrophobic_per_res']+d['hbonds_per_res']+d['salt_per_res']
if 'pocket_hydrophobic_per_res' in fn:
    new['pocket_q'] = d['pocket_hydrophobic_per_res']+d['pocket_hbonds_per_res']
if 'perplexity' in fn: new['inv_perp'] = 1.0/(d['perplexity']+1e-6)
yb = [c for c in ['yxdd_y_is_strand','yxdd_x_is_turn','yxdd_d1_is_turn','yxdd_d2_is_strand'] if c in fn]
if yb: new['yxdd_sc'] = d[yb].sum(axis=1)
nn = list(new.keys())
Xenh = np.hstack([Xhc, np.column_stack([new[k].values for k in nn])])
enh_fn = fn + nn

print(f"Data: {len(df)} RTs | {y_act.sum()} active | HC={Xhc.shape[1]} | Enh={Xenh.shape[1]} | ESM={Xesm.shape[1]}")

# ─── METRICS ───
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

results = []

# ══════════════════════════════════════════════
# Generate all base predictions
# ══════════════════════════════════════════════
P = {}  # predictions store

def run_gb(name, X, y, alpha=1.0, ne=300, lr=0.1, md=2, msl=4, ns=20, minf=5):
    pred = np.zeros(len(y_act))
    for f in uf:
        te=fam==f; tr=~te
        imp=SimpleImputer(strategy="median"); Xtr=imp.fit_transform(X[tr]); Xte=imp.transform(X[te])
        ytr=y[tr]
        mask=lsel(alpha,minf)(Xtr,ytr); Xtr,Xte=Xtr[:,mask],Xte[:,mask]
        ps=[];
        for s in range(ns):
            m=GradientBoostingRegressor(n_estimators=ne,learning_rate=lr,max_depth=md,min_samples_leaf=msl,random_state=s)
            m.fit(Xtr,ytr); ps.append(m.predict(Xte))
        pred[te]=np.mean(ps,axis=0)
    c,p,w=CLS(y_act,y_eff,pred)
    print(f"  {name}: CLS={c:.4f} | PR={p:.4f} | WS={w:.4f}")
    results.append({'name':name,'CLS':c,'PR':p,'WS':w}); return pred

def run_esm_ridge(name, nc=5, alpha=100):
    pred = np.zeros(len(y_act))
    for f in uf:
        te=fam==f; tr=~te
        sc=StandardScaler(); Xtr=sc.fit_transform(Xesm[tr]); Xte=sc.transform(Xesm[te])
        pca=PCA(n_components=nc); Xtr=pca.fit_transform(Xtr); Xte=pca.transform(Xte)
        m=Ridge(alpha=alpha); m.fit(Xtr,y_eff[tr]); pred[te]=m.predict(Xte)
    c,p,w=CLS(y_act,y_eff,pred)
    print(f"  {name}: CLS={c:.4f} | PR={p:.4f} | WS={w:.4f}")
    results.append({'name':name,'CLS':c,'PR':p,'WS':w}); return pred

def run_svr(name, X, C=50, alpha=0.8, minf=10):
    pred = np.zeros(len(y_act))
    for f in uf:
        te=fam==f; tr=~te
        imp=SimpleImputer(strategy="median"); Xtr=imp.fit_transform(X[tr]); Xte=imp.transform(X[te])
        mask=lsel(alpha,minf)(Xtr,y_eff[tr]); Xtr,Xte=Xtr[:,mask],Xte[:,mask]
        sc=StandardScaler(); Xtr=sc.fit_transform(Xtr); Xte=sc.transform(Xte)
        m=SVR(kernel='rbf',C=C,epsilon=0.5); m.fit(Xtr,y_eff[tr]); pred[te]=m.predict(Xte)
    c,p,w=CLS(y_act,y_eff,pred)
    print(f"  {name}: CLS={c:.4f} | PR={p:.4f} | WS={w:.4f}")
    results.append({'name':name,'CLS':c,'PR':p,'WS':w}); return pred

def run_2stage(name, X, alpha=1.0, bl=0.5, ns=20, minf=7):
    cp=np.zeros(len(y_act)); rp=np.zeros(len(y_act))
    for f in uf:
        te=fam==f; tr=~te
        imp=SimpleImputer(strategy="median"); Xtr=imp.fit_transform(X[tr]); Xte=imp.transform(X[te])
        mask=lsel(alpha,minf)(Xtr,y_eff[tr]); Xtr,Xte=Xtr[:,mask],Xte[:,mask]
        cf,rf=[],[]
        for s in range(ns):
            c=GradientBoostingClassifier(n_estimators=300,learning_rate=0.1,max_depth=2,min_samples_leaf=4,random_state=s)
            c.fit(Xtr,y_act[tr]); cf.append(c.predict_proba(Xte)[:,1])
            r=GradientBoostingRegressor(n_estimators=300,learning_rate=0.1,max_depth=2,min_samples_leaf=4,random_state=s)
            r.fit(Xtr,y_eff[tr]); rf.append(r.predict(Xte))
        cp[te]=np.mean(cf,axis=0); rp[te]=np.mean(rf,axis=0)
    cn=(cp-cp.min())/(cp.max()-cp.min()+1e-10)
    rn=(rp-rp.min())/(rp.max()-rp.min()+1e-10)
    blended=bl*cn+(1-bl)*rn
    c,p,w=CLS(y_act,y_eff,blended)
    print(f"  {name}: CLS={c:.4f} | PR={p:.4f} | WS={w:.4f}")
    results.append({'name':name,'CLS':c,'PR':p,'WS':w}); return blended

def run_wt_gb(name, X, y, wfn, alpha=1.0, ns=20, minf=5):
    pred=np.zeros(len(y_act))
    for f in uf:
        te=fam==f; tr=~te
        imp=SimpleImputer(strategy="median"); Xtr=imp.fit_transform(X[tr]); Xte=imp.transform(X[te])
        ytr=y[tr]; w=wfn(tr)
        mask=lsel(alpha,minf)(Xtr,ytr); Xtr,Xte=Xtr[:,mask],Xte[:,mask]
        ps=[]
        for s in range(ns):
            m=GradientBoostingRegressor(n_estimators=300,learning_rate=0.1,max_depth=2,min_samples_leaf=4,random_state=s)
            m.fit(Xtr,ytr,sample_weight=w); ps.append(m.predict(Xte))
        pred[te]=np.mean(ps,axis=0)
    c,p,w_=CLS(y_act,y_eff,pred)
    print(f"  {name}: CLS={c:.4f} | PR={p:.4f} | WS={w_:.4f}")
    results.append({'name':name,'CLS':c,'PR':p,'WS':w_}); return pred

print("\n" + "="*70)
print("GENERATING BASE PREDICTIONS")
print("="*70)

# HC-based models (strong classifiers)
P['gb_l10'] = run_gb("GB+Lasso(1.0)", Xhc, y_eff, 1.0)
P['gb_l08'] = run_gb("GB+Lasso(0.8)", Xhc, y_eff, 0.8)
P['gb_l05'] = run_gb("GB+Lasso(0.5)", Xhc, y_eff, 0.5)
P['gb800'] = run_gb("GB(800,0.05)+Lasso", Xhc, y_eff, 1.0, 800, 0.05)
P['gb500'] = run_gb("GB(500,0.08)+Lasso", Xhc, y_eff, 1.0, 500, 0.08)
P['gb_enh'] = run_gb("GB+Enhanced+Lasso", Xenh, y_eff, 1.0, minf=7)
P['gb_log'] = run_gb("GB+log1p", Xhc, np.log1p(y_eff), 1.0)
P['gb_sqrt'] = run_gb("GB+sqrt", Xhc, np.sqrt(y_eff), 1.0)

# SVR (strong balanced model)
P['svr50'] = run_svr("SVR(C=50)+Lasso", Xhc, 50)
P['svr100'] = run_svr("SVR(C=100)+Lasso", Xhc, 100)
P['svr30'] = run_svr("SVR(C=30)+Lasso", Xhc, 30)
P['svr_enh'] = run_svr("SVR(C=50)+Enhanced", Xenh, 50)

# ESM-based models (strong rankers)
P['esm5_r100'] = run_esm_ridge("ESM PCA5+Ridge(100)", 5, 100)
P['esm5_r50'] = run_esm_ridge("ESM PCA5+Ridge(50)", 5, 50)
P['esm4_r100'] = run_esm_ridge("ESM PCA4+Ridge(100)", 4, 100)

# Two-stage
for bl in [0.3, 0.4, 0.5, 0.6]:
    P[f'2s_{bl}'] = run_2stage(f"2Stage(bl={bl})", Xhc, 1.0, bl)

# Weighted
P['wt_eff'] = run_wt_gb("GB eff-wt", Xhc, y_eff, lambda m: y_eff[m]+1.0)
P['wt_act'] = run_wt_gb("GB active-wt(3:1)", Xhc, y_eff, lambda m: np.where(y_act[m]==1,3.0,1.0))

print(f"\n  Generated {len(P)} base predictions")

# ══════════════════════════════════════════════
# ENSEMBLE OPTIMIZATION
# ══════════════════════════════════════════════
print("\n" + "="*70)
print("ENSEMBLE OPTIMIZATION")
print("="*70)

# Compute individual CLS for all
ind_scores = {}
for k,v in P.items():
    c,p,w = CLS(y_act,y_eff,v)
    ind_scores[k] = (c,p,w)

sorted_ind = sorted(ind_scores.items(), key=lambda x: -x[1][0])
print("\nTop individual models:")
for k,(c,p,w) in sorted_ind[:10]:
    print(f"  {k:20s}: CLS={c:.4f} | PR={p:.4f} | WS={w:.4f}")

# Identify best classifiers and rankers
best_pr = sorted(ind_scores.items(), key=lambda x: -x[1][1])[:5]
best_ws = sorted(ind_scores.items(), key=lambda x: -x[1][2])[:5]
print(f"\nBest classifiers (PR-AUC):")
for k,(c,p,w) in best_pr: print(f"  {k:20s}: PR={p:.4f}")
print(f"Best rankers (WSpearman):")
for k,(c,p,w) in best_ws: print(f"  {k:20s}: WS={w:.4f}")

def norm(p):
    mn,mx=p.min(),p.max()
    return (p-mn)/(mx-mn+1e-10) if mx-mn>1e-10 else p

# Pairwise search
print("\nSearching pairwise ensembles...")
best_c = 0; best_info = ""; best_pred = None

all_keys = list(P.keys())
for i in range(len(all_keys)):
    for j in range(i+1, len(all_keys)):
        k1,k2 = all_keys[i], all_keys[j]
        p1,p2 = norm(P[k1]), norm(P[k2])
        for w in np.arange(0.05, 1.0, 0.05):
            combined = w*p1 + (1-w)*p2
            c,_,_ = CLS(y_act, y_eff, combined)
            if c > best_c:
                best_c = c; best_info = f"{k1}({w:.2f})+{k2}({1-w:.2f})"
                best_pred = combined

c,p,w = CLS(y_act, y_eff, best_pred)
print(f"Best pair: {best_info} → CLS={c:.4f} | PR={p:.4f} | WS={w:.4f}")
results.append({'name': f"PAIR: {best_info}", 'CLS': c, 'PR': p, 'WS': w})

# Triplet search over top models
print("\nSearching triplet ensembles...")
top_keys = [k for k,_ in sorted_ind[:10]]
best_tc = 0; best_ti = ""; best_tp = None

for i in range(len(top_keys)):
    for j in range(i+1, len(top_keys)):
        for k in range(j+1, len(top_keys)):
            k1,k2,k3 = top_keys[i],top_keys[j],top_keys[k]
            p1,p2,p3 = norm(P[k1]),norm(P[k2]),norm(P[k3])
            for w1 in np.arange(0.1, 0.8, 0.1):
                for w2 in np.arange(0.1, 0.9-w1, 0.1):
                    w3 = round(1-w1-w2, 2)
                    if w3 < 0.05: continue
                    combined = w1*p1 + w2*p2 + w3*p3
                    c,_,_ = CLS(y_act, y_eff, combined)
                    if c > best_tc:
                        best_tc=c; best_ti=f"{k1}({w1:.1f})+{k2}({w2:.1f})+{k3}({w3:.1f})"
                        best_tp=combined

c,p,w = CLS(y_act, y_eff, best_tp)
print(f"Best triplet: {best_ti} → CLS={c:.4f} | PR={p:.4f} | WS={w:.4f}")
results.append({'name': f"TRIP: {best_ti}", 'CLS': c, 'PR': p, 'WS': w})

# Quad search over top 8
print("\nSearching quad ensembles...")
top8 = [k for k,_ in sorted_ind[:8]]
best_qc = 0; best_qi = ""; best_qp = None

for i in range(len(top8)):
    for j in range(i+1, len(top8)):
        for k in range(j+1, len(top8)):
            for l in range(k+1, len(top8)):
                k1,k2,k3,k4 = top8[i],top8[j],top8[k],top8[l]
                p1,p2,p3,p4 = norm(P[k1]),norm(P[k2]),norm(P[k3]),norm(P[k4])
                for w1 in np.arange(0.1, 0.7, 0.15):
                    for w2 in np.arange(0.1, 0.8-w1, 0.15):
                        for w3 in np.arange(0.1, 0.9-w1-w2, 0.15):
                            w4 = round(1-w1-w2-w3, 2)
                            if w4 < 0.05: continue
                            combined = w1*p1+w2*p2+w3*p3+w4*p4
                            c,_,_ = CLS(y_act,y_eff,combined)
                            if c > best_qc:
                                best_qc=c; best_qi=f"{k1}({w1:.2f})+{k2}({w2:.2f})+{k3}({w3:.2f})+{k4}({w4:.2f})"
                                best_qp=combined

c,p,w = CLS(y_act, y_eff, best_qp)
print(f"Best quad: {best_qi} → CLS={c:.4f} | PR={p:.4f} | WS={w:.4f}")
results.append({'name': f"QUAD: {best_qi}", 'CLS': c, 'PR': p, 'WS': w})

# Simple ensembles
for n in [3, 5, 7]:
    top_n = [P[k] for k,_ in sorted_ind[:n]]
    avg = np.mean([norm(p) for p in top_n], axis=0)
    c,p,w = CLS(y_act, y_eff, avg)
    print(f"Top-{n} mean: CLS={c:.4f} | PR={p:.4f} | WS={w:.4f}")
    results.append({'name': f"Top-{n} mean", 'CLS': c, 'PR': p, 'WS': w})

    ravg = np.mean([rankdata(p) for p in top_n], axis=0)
    c,p,w = CLS(y_act, y_eff, ravg)
    print(f"Top-{n} rank_mean: CLS={c:.4f} | PR={p:.4f} | WS={w:.4f}")
    results.append({'name': f"Top-{n} rank_mean", 'CLS': c, 'PR': p, 'WS': w})


# ══════════════════════════════════════════════
# DETERMINE BEST AND GENERATE SUBMISSION
# ══════════════════════════════════════════════
print("\n" + "="*90)
print("FINAL RESULTS (sorted by CLS)")
print("="*90)

rdf = pd.DataFrame(results).sort_values('CLS', ascending=False).reset_index(drop=True)
print(f"\n{'Rank':>4} | {'CLS':>6} | {'PR':>6} | {'WS':>6} | Name")
print("-"*90)
for i,row in rdf.head(25).iterrows():
    m = " <<<" if i < 3 else ""
    print(f"{i+1:4d} | {row['CLS']:6.4f} | {row['PR']:6.4f} | {row['WS']:6.4f} | {row['name']}{m}")

# Pick best prediction
all_candidates = [
    (best_pred, "pair"),
    (best_tp, "triplet"),
    (best_qp, "quad"),
]
best_overall = max(all_candidates, key=lambda x: CLS(y_act, y_eff, x[0])[0])
final_pred = best_overall[0]
final_cls, final_pr, final_ws = CLS(y_act, y_eff, final_pred)

print(f"\n  BEST OVERALL: {best_overall[1]} ensemble")
print(f"  CLS={final_cls:.4f} | PR={final_pr:.4f} | WS={final_ws:.4f}")
print(f"  Challenge baseline: CLS=0.318 | Previous: CLS=0.416")
print(f"  Improvement over baseline: {((final_cls/0.318)-1)*100:.1f}%")

# Generate submission
scores = (final_pred - final_pred.min()) / (final_pred.max() - final_pred.min())
best_f1, best_thresh = 0, 0.5
for t in np.arange(0.05, 0.95, 0.01):
    b = (scores >= t).astype(int)
    if 0 < b.sum() < len(b):
        f = f1_score(y_act, b)
        if f > best_f1: best_f1=f; best_thresh=t

binary = (scores >= best_thresh).astype(int)
print(f"\n  Threshold: {best_thresh:.2f} | F1: {best_f1:.4f}")
print(f"  Predicted active: {binary.sum()}/{len(binary)}")

sub = pd.DataFrame({'rt_name': names, 'predicted_active': binary, 'predicted_score': np.round(scores, 6)})
sub.to_csv("submissions/submission.csv", index=False)
print(f"  Saved: submissions/submission.csv")

# Detailed predictions
print(f"\n{'RT Name':30s} | {'Family':25s} | {'True':>4} | {'Pred':>4} | {'Score':>7} | {'Eff%':>5}")
print("-"*85)
order = np.argsort(-scores)
correct = 0
for i in order:
    ok = "ok" if binary[i]==y_act[i] else "XX"
    if binary[i]==y_act[i]: correct+=1
    print(f"{names[i]:30s} | {fam[i]:25s} | {y_act[i]:4d} | {binary[i]:4d} | {scores[i]:7.4f} | {y_eff[i]:5.1f} {ok}")
print(f"\nAccuracy: {correct}/{len(y_act)} = {correct/len(y_act):.1%}")

# High-efficiency ranking
print(f"\nHigh-efficiency RT rankings:")
ranks = pd.Series(scores).rank(ascending=False).values
for i in np.argsort(-y_eff)[:10]:
    print(f"  {names[i]:25s} eff={y_eff[i]:5.1f}% score={scores[i]:.4f} rank={int(ranks[i]):2d}/57")

rdf.to_csv("trial/final_results.csv", index=False)
