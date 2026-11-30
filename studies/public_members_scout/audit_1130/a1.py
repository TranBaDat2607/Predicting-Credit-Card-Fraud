import os, json, numpy as np, pandas as pd
from scipy.special import logit, expit
from scipy.stats import rankdata, ks_2samp, spearmanr
from sklearn.metrics import roc_auc_score
R="/home/nammovuivui/playground-series-s6e11"; os.chdir(R)
y=pd.read_csv("data/train.csv",usecols=["is_fraud"]).is_fraud.values
f=pd.read_csv("data/folds.csv").fold.values
z=np.load("work/dm/stack0023_cache.npz"); assert (z["y"]==y).all() and (z["folds"]==f).all()
print("n",len(y),"pos rate",y.mean(),"fold sizes",np.bincount(f),"pos/fold",np.bincount(f,weights=y))
sf=np.load("data/ext/sametsssx/folds.npy"); print("sametsssx folds == ours:", (sf==f).all())
ids=[l for l in json.loads("[]")]
recs=[json.loads(l) for l in open(".kaggle-gm/ledger.jsonl")]
mem=[r["id"] for r in recs if r["id"][:4].isdigit() and 166<=int(r["id"][:4])<=215]
print(len(mem))
lr=lambda v: logit((rankdata(v)-0.5)/len(v))
b_o=np.load("artifacts/0152_stack-0135-lm5/oof.npy"); b_t=np.load("artifacts/0152_stack-0135-lm5/test.npy")
lbo,lbt=lr(b_o),lr(b_t)
man=pd.read_csv("data/ext/sametsssx/manifest.csv").set_index("name").oof_auc
rows=[]
for m in mem:
    o=np.load(f"artifacts/{m}/oof.npy").astype(float); t=np.load(f"artifacts/{m}/test.npy").astype(float)
    nm=None
    for c in man.index:
        if m.split("pub-sm-")[1]==c.replace("_","-"): nm=c
    eo=np.load(f"data/ext/sametsssx/oof_{nm}.npy"); et=np.load(f"data/ext/sametsssx/test_{nm}.npy")
    same=np.array_equal(eo.astype(float),o) and np.array_equal(et.astype(float),t)
    fa=[roc_auc_score(y[f==k],o[f==k]) for k in range(5)]
    zz=lr(o); mm=np.array([zz[f==k].mean() for k in range(5)]); F=mm.var(ddof=1)/(zz.var()/(len(zz)/5))
    # raw-score distributions
    ks=ks_2samp(o,t).statistic
    qo=np.quantile(o,[.5,.9,.99,.999]); qt=np.quantile(t,[.5,.9,.99,.999])
    ro=np.corrcoef(lr(o),lbo)[0,1]; rt=np.corrcoef(lr(t),lbt)[0,1]
    so=spearmanr(o,b_o)[0]; st=spearmanr(t,b_t)[0]
    rows.append(dict(m=nm,same=same,auc=roc_auc_score(y,o),man=man[nm],fmin=min(fa),fmax=max(fa),fstd=np.std(fa),F=F,ks=ks,
        mean_o=o.mean(),mean_t=t.mean(),q99o=qo[2],q99t=qt[2],sp_o=so,sp_t=st,dsp=st-so,
        resid_ratio=(1-rt)/(1-ro), auc_f=[round(a,5) for a in fa]))
df=pd.DataFrame(rows)
pd.set_option("display.width",250); pd.set_option("display.max_rows",100); pd.set_option("display.max_columns",30)
print(df.drop(columns=["auc_f"]).round(5).to_string())
print("base 0152 fold AUC",[round(roc_auc_score(y[f==k],b_o[f==k]),5) for k in range(5)])
# per-fold AUC relative to 0152: member - 0152 per fold, compare dispersion
D=np.array([[a-roc_auc_score(y[f==k],b_o[f==k]) for k,a in enumerate(r)] for r in df.auc_f])
dd=pd.DataFrame((D-D.mean(1,keepdims=True))*1e5,index=df.m).round(1); print("per-fold (member-0152) deviation from its mean, u"); print(dd.to_string())
df.to_pickle("/tmp/claude-1000/-home-nammovuivui-playground-series-s6e11/aea4e4c6-35c6-48bc-a367-e828a6181d81/scratchpad/a1.pkl")
