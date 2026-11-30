import os, sys, json, time, numpy as np, pandas as pd
R="/home/nammovuivui/playground-series-s6e11"; os.chdir(R)
for p in ("studies/stack_strategies","studies/lm_generator","studies/lm_coverage"): sys.path.insert(0,os.path.join(R,p))
from stack_strategies import CS, newton
from probe_member import logit_rank, paired
from lm_coverage import cbag_ws
from sklearn.metrics import roc_auc_score
cmd=[json.loads(l) for l in open(".kaggle-gm/ledger.jsonl") if l.startswith('{"id": "0216')]
recs={}
for l in open(".kaggle-gm/ledger.jsonl"):
    r=json.loads(l); recs[r["id"]]=r
adds=recs["0216_stack-0152-sm50"]["params"]["added"]; print(len(adds))
z=np.load("work/dm/stack0023_cache.npz")
Xo,Xt,y,folds=z["Xo"].astype(float),z["Xt"].astype(float),z["y"].astype(int),z["folds"]
for mid in adds:
    Xo=np.column_stack([Xo,logit_rank(np.load(f"artifacts/{mid}/oof.npy").astype(float))])
    Xt=np.column_stack([Xt,logit_rank(np.load(f"artifacts/{mid}/test.npy").astype(float))])
mu,sd=Xo.mean(0),Xo.std(0); Zo,Zt=(Xo-mu)/sd,(Xt-mu)/sd
names=[str(n) for n in z["names"]]+adds
nb=118
fidx=[(np.flatnonzero(folds!=k),np.flatnonzero(folds==k)) for k in range(5)]
yf=y.astype(float)
def run(cols, init=None):
    oof=np.zeros(len(y)); sols=[]
    for k,(tr,va) in enumerate(fidx):
        ini=None if init is None else {C:(init[k][C][0],init[k][C][1]) for C in CS}
        s,so,_=cbag_ws(Zo[np.ix_(tr,cols)],yf[tr],Zo[np.ix_(va,cols)],ini); oof[va]=s; sols.append(so)
    return oof,sols
t0=time.time()
allc=list(range(len(names)))
oof216,sol216=run(allc)
ref=np.load("artifacts/0216_stack-0152-sm50/oof.npy")
print("0216 refit vs artifact: max|oof diff|",np.abs(oof216-ref).max(),"cv",roc_auc_score(y,oof216),f"{time.time()-t0:.0f}s",flush=True)
b152=np.load("artifacts/0152_stack-0135-lm5/oof.npy")
def gain(o,base):
    d=[];v=0
    for k in range(5):
        m=folds==k; dk,se=paired(y[m],o[m],base[m]); d.append(dk); v+=se**2
    d=np.array(d); return d.mean()*1e5, np.sqrt(v)/5*1e5, (d>0).sum(), (d*1e5).round(2).tolist()
print("0216 vs 0152:",gain(oof216,b152),flush=True)
# fold-mean weights per C for the 50 and for pool
W={C:np.mean([s[C][0] for s in sol216],0) for C in CS}
wdf=pd.DataFrame({f"C{C}":W[C] for C in sorted(CS)},index=names)
pd.set_option("display.width",200); pd.set_option("display.max_rows",200)
print("weights of the 50 new members (fold-mean, by C):"); print(wdf.iloc[nb:].round(4).to_string())
for C in sorted(CS):
    w=W[C]; print(f"C={C}: sum|w| pool {np.abs(w[:nb]).sum():.3f} new50 {np.abs(w[nb:]).sum():.3f}; sum w new50 {w[nb:].sum():+.3f}; pool sum w {w[:nb].sum():+.3f}")
np.save("/tmp/claude-1000/-home-nammovuivui-playground-series-s6e11/aea4e4c6-35c6-48bc-a367-e828a6181d81/scratchpad/oof216.npy",oof216)
# ablations
short=[n.split("pub-sm-")[1] if "pub-sm-" in n else n for n in names]
groups={
 "tuned/selected-on-all (optuna x2, prune x2, drop_weak5)":["lgb-s7-optuna-v1","xgb-s7-optuna-v1","lgb-s6-prune-perm-le0","lgb-s6-prune-bot5","lgb-r2-drop-weak5"],
 "base-margin + 10f (4)":["10f-nested-bm-lgb-full51","10f-rich-glm-full51","lgb-full51-nested-basemargin-v1","lgb-r5-base-margin-over-logreg"],
 "orig data (4)":["lgb-r2-add-orig-w03","lgb-r2-add-orig-w10","lgb-r3-exact7-bayesian-orig-prior","lgb-r3-exact7-plus-orig-exact"],
 "TE (3)":["lgb-r2-nested-te-bigrams","lgb-r2-nested-te-exact-nums","nn-resnet-token-te-v1"],
 "tabm (fold-offset outlier)":["tabm-token27-v1"],
}
groups["ALL flagged"]=sum(groups.values(),[])
for g,ms in groups.items():
    t0=time.time()
    drop=[short.index(m) for m in ms]; assert all(d>=nb for d in drop)
    cols=[c for c in allc if c not in drop]
    init=[{C:(s[C][0][cols],s[C][1]) for C in CS} for s in sol216]
    o,_=run(cols,init)
    print(f"drop {g}: left {len(cols)-nb} new; vs 0152 {gain(o,b152)}; vs 0216 {gain(o,oof216)}  {time.time()-t0:.0f}s",flush=True)
