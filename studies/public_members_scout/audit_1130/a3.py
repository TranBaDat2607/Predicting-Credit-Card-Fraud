import os, numpy as np, pandas as pd
from scipy.special import logit, expit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
R="/home/nammovuivui/playground-series-s6e11"; os.chdir(R)
lr=lambda v: logit((rankdata(v)-0.5)/len(v))
ss=pd.read_csv("data/sample_submission.csv"); te=pd.read_csv("data/test.csv",usecols=["id"])
print("test.csv ids == sample ids:", (te.id.values==ss.id.values).all(), "unique", ss.id.is_unique, len(ss))
y=pd.read_csv("data/train.csv",usecols=["is_fraud"]).is_fraud.values; f=pd.read_csv("data/folds.csv").fold.values
A=lambda i:(np.load(f"artifacts/{i}/oof.npy"),np.load(f"artifacts/{i}/test.npy"))
o152,t152=A("0152_stack-0135-lm5"); o153,t153=A("0153_hedge-0152-widelm"); o216,t216=A("0216_stack-0152-sm50"); o217,t217=A("0217_hedge-0216-widelm")
wo=np.load("data/ext/s6e11-fraud-series-artifacts/wide_lm_stack_nested.npy"); wt=np.load("data/ext/s6e11-fraud-series-artifacts/wide_lm_stack_test.npy")
for name,t in [("0152",t152),("0153",t153),("0216",t216),("0217",t217)]:
    s=pd.read_csv(f"subs/{[x for x in os.listdir('subs') if x.startswith(name)][0]}")
    print(name,"cols",list(s.columns),"ids ok",(s.id.values==ss.id.values).all(),"n",len(s),"nan",s.is_fraud.isna().sum(),
          "range",s.is_fraud.min(),s.is_fraud.max(),"max|sub-expit(test)|",np.abs(s.is_fraud.values-expit(t)).max(),
          "spearman(sub,test)",spearmanr(s.is_fraud.values,t)[0])
# 0217 = mean of logit-rank of 0216 and wide_lm
print("0217 oof recon max diff",np.abs(o217-(lr(o216)+lr(wo))/2).max(),"test recon",np.abs(t217-(lr(t216)+lr(wt))/2).max())
print("0153 oof recon max diff",np.abs(o153-(lr(o152)+lr(wo))/2).max(),"test recon",np.abs(t153-(lr(t152)+lr(wt))/2).max())
print("CV 0216",roc_auc_score(y,o216),"0217",roc_auc_score(y,o217),"0152",roc_auc_score(y,o152),"0153",roc_auc_score(y,o153))
# test vs oof sanity
for nm,o,t in [("0152",o152,t152),("0216",o216,t216)]:
    print(nm,"oof mean/sd",o.mean().round(4),o.std().round(4),"test mean/sd",t.mean().round(4),t.std().round(4),
          "oof q",np.quantile(o,[.01,.5,.9,.99,.999]).round(3),"test q",np.quantile(t,[.01,.5,.9,.99,.999]).round(3))
print("spearman 0216 vs 0152: oof",spearmanr(o216,o152)[0],"test",spearmanr(t216,t152)[0])
print("within-fold spearman 0216 vs 0152 oof mean",np.mean([spearmanr(o216[f==k],o152[f==k])[0] for k in range(5)]))
print("spearman 0217 vs 0153: oof",spearmanr(o217,o153)[0],"test",spearmanr(t217,t153)[0])
print("spearman 0216 vs wide_lm: oof",spearmanr(o216,wo)[0],"test",spearmanr(t216,wt)[0]," 0152 vs wide: oof",spearmanr(o152,wo)[0],"test",spearmanr(t152,wt)[0])
# top-k overlap on test
for k in [3000,5000]:
    a=set(np.argsort(-t216)[:k]); b=set(np.argsort(-t152)[:k]); print("top",k,"overlap 0216/0152 test",len(a&b)/k)
    a=set(np.argsort(-o216)[:k*7//3]); b=set(np.argsort(-o152)[:k*7//3]); print("   oof (scaled k) overlap",len(a&b)/(k*7//3))
# tabm / nn within-fold spearman with 0152
for nm in ["tabm_token27_v1","nn_resnet_token_te_v1","lgb_s7_optuna_v1"]:
    mo=np.load(f"data/ext/sametsssx/oof_{nm}.npy"); mt=np.load(f"data/ext/sametsssx/test_{nm}.npy")
    wf=np.mean([spearmanr(mo[f==k],o152[f==k])[0] for k in range(5)])
    fm=[mo[f==k].mean() for k in range(5)]; flm=[logit(np.clip(mo[f==k],1e-7,1-1e-7)).mean() for k in range(5)]
    print(nm,"pooled sp",spearmanr(mo,o152)[0].round(5),"within-fold sp",round(wf,5),"test sp",spearmanr(mt,t152)[0].round(5),"fold mean prob",np.round(fm,5),"fold mean logit",np.round(flm,3),"test mean logit",logit(np.clip(mt,1e-7,1-1e-7)).mean().round(3))
