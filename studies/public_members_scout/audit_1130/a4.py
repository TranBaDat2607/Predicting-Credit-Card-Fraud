import os, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold, KFold
R="/home/nammovuivui/playground-series-s6e11"; os.chdir(R)
y=pd.read_csv("data/train.csv",usecols=["is_fraud"]).is_fraud.values; f=pd.read_csv("data/folds.csv").fold.values
lr=lambda v: logit((rankdata(v)-0.5)/len(v))
def F(z,g):
    K=g.max()+1; m=np.array([z[g==k].mean() for k in range(K)]); n=len(z)/K
    return m.var(ddof=1)/(z.var()/n)
# sanity: is our fold = SKF(5,True,42)?
g=np.zeros(len(y),int)
for k,(_,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(np.zeros(len(y)),y)): g[va]=k
print("ours == SKF(5,True,42):",(g==f).all())
cands={}
for s in [42,0,1,7,2024,2025,2026,123,3407]:
    g=np.zeros(len(y),int)
    for k,(_,va) in enumerate(StratifiedKFold(10,shuffle=True,random_state=s).split(np.zeros(len(y)),y)): g[va]=k
    cands[f"SKF10 s{s}"]=g
    # nested within ours: does each of these 10 folds sit inside one of ours?
    nest=np.mean([np.bincount(f[g==k],minlength=5).max()/ (g==k).sum() for k in range(10)])
    cands[f"SKF10 s{s}"]=(g,nest)
# nested split: SKF(2) within each outer fold
for s in [42,0]:
    g=np.zeros(len(y),int)
    for k in range(5):
        idx=np.flatnonzero(f==k)
        for j,(_,va) in enumerate(StratifiedKFold(2,shuffle=True,random_state=s).split(np.zeros(len(idx)),y[idx])): g[idx[va]]=2*k+j
    cands[f"ours x SKF2 s{s}"]=(g,1.0)
for nm in ["10f_nested_bm_lgb_full51","10f_rich_glm_full51","10f_lgb_pl_v3","10f_xgb_pl_v3","lgb_full51_nested_basemargin_v1","lgb_r5_base_margin_over_logreg"]:
    z=lr(np.load(f"data/ext/sametsssx/oof_{nm}.npy"))
    print(nm, "F ours5 %.1f"%F(z,f), " ".join(f"{c}: F {F(z,g):.1f} (nested {n:.2f})" for c,(g,n) in cands.items()))
    # within-fold variance of fold-half means: random halves give chance level
