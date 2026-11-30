import os, sys, json, numpy as np
R="/home/nammovuivui/playground-series-s6e11"; os.chdir(R)
sys.path.insert(0,"studies/lm_generator"); sys.path.insert(0,"studies/stack_strategies")
from probe_member import logit_rank
from stack_strategies import CS, newton
from sklearn.metrics import roc_auc_score
recs={}
for l in open(".kaggle-gm/ledger.jsonl"):
    r=json.loads(l); recs[r["id"]]=r
adds=recs["0216_stack-0152-sm50"]["params"]["added"]
z=np.load("work/dm/stack0023_cache.npz")
Xo,Xt,y=z["Xo"].astype(float),z["Xt"].astype(float),z["y"].astype(float)
for mid in adds:
    Xo=np.column_stack([Xo,logit_rank(np.load(f"artifacts/{mid}/oof.npy").astype(float))])
    Xt=np.column_stack([Xt,logit_rank(np.load(f"artifacts/{mid}/test.npy").astype(float))])
mu,sd=Xo.mean(0),Xo.std(0); Zo,Zt=(Xo-mu)/sd,(Xt-mu)/sd
print("max |test col mean| %.4f, test col sd range %.4f..%.4f"%(np.abs(Zt.mean(0)).max(),Zt.std(0).min(),Zt.std(0).max()))
# full-data fits (as the test path), split the score into pool(118) and new(50) parts
w0=b0=None; tst=0
for C in sorted(CS):
    w0,b0,_,_=newton(Zo,y,np.eye(Zo.shape[1])/C,None,w0,b0)
    po,pt=Zo[:,:118]@w0[:118],Zt[:,:118]@w0[:118]; no,nt=Zo[:,118:]@w0[118:],Zt[:,118:]@w0[118:]
    s=Zt@w0+b0; tst=tst+(s-s.mean())/s.std()
    print(f"C={C}: new-50 part sd oof {no.std():.3f} test {nt.std():.3f} | pool part sd oof {po.std():.3f} test {pt.std():.3f} | corr(new,pool) oof {np.corrcoef(no,po)[0,1]:+.3f} test {np.corrcoef(nt,pt)[0,1]:+.3f} | AUC(new part alone, oof) {roc_auc_score(y,no):.4f}")
tst/=len(CS); ref=np.load("artifacts/0216_stack-0152-sm50/test.npy"); print("test recon max diff",np.abs(tst-ref).max())
