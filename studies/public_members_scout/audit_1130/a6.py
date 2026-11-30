import os, sys, json, time, numpy as np
R="/home/nammovuivui/playground-series-s6e11"; os.chdir(R)
for p in ("studies/stack_strategies","studies/lm_generator","studies/lm_coverage"): sys.path.insert(0,os.path.join(R,p))
from stack_strategies import CS
from probe_member import logit_rank, paired
from lm_coverage import cbag_ws
recs={}
for l in open(".kaggle-gm/ledger.jsonl"):
    r=json.loads(l); recs[r["id"]]=r
adds=recs["0152_stack-0135-lm5"]["params"]["added"]
z=np.load("work/dm/stack0023_cache.npz")
Xo,y,folds=z["Xo"].astype(float),z["y"].astype(float),z["folds"]
for mid in adds: Xo=np.column_stack([Xo,logit_rank(np.load(f"artifacts/{mid}/oof.npy").astype(float))])
ex={m:logit_rank(np.load(f"artifacts/{m}/oof.npy").astype(float)) for m in ["0026_lgbm-glmboost-valuete-bpe","0117_gbdt-ies-f5"]}
X=np.column_stack([Xo]+list(ex.values())); X=(X-X.mean(0))/X.std(0)
fidx=[(np.flatnonzero(folds!=k),np.flatnonzero(folds==k)) for k in range(5)]
b152=np.load("artifacts/0152_stack-0135-lm5/oof.npy"); yi=y.astype(int)
def run(cols):
    o=np.zeros(len(y))
    for tr,va in fidx: o[va]=cbag_ws(X[np.ix_(tr,cols)],y[tr],X[np.ix_(va,cols)],None)[0]
    return o
def gain(o,b):
    d=[];v=0
    for k in range(5):
        m=folds==k; dk,se=paired(yi[m],o[m],b[m]); d.append(dk); v+=se**2
    d=np.array(d); return round(d.mean()*1e5,2), round(np.sqrt(v)/5*1e5,2), int((d>0).sum()), (d*1e5).round(2).tolist()
base=list(range(118))
o=run(base); print("base refit max diff vs 0152",np.abs(o-b152).max(),flush=True)
for j,m in enumerate(ex):
    t0=time.time(); oj=run(base+[118+j]); print(m,"stack gain on 0152",gain(oj,b152),f"{time.time()-t0:.0f}s",flush=True)
