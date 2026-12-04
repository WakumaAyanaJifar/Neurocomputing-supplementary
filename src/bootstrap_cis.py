import numpy as np, json, os, csv
from scipy.stats import ks_2samp
base=r"F:\sabotagee\paper_revision\supplementary\results"
rng=np.random.default_rng(20261203)

pairs = {
 "Original":("T:orig","T:cf"),
 "Original, 4-bit":("T:orig:q4","T:cf:q4"),
 "Exact":("T:exact","T:cf"),
 "Exact, 4-bit":("T:exact:q4","T:cf:q4"),
 "Gradient ascent":("T:ga","T:cf"),
 "Gradient ascent, 4-bit":("T:ga:q4","T:cf:q4"),
 "SCRUB":("T:scrub","T:cf"),
 "SCRUB, 4-bit":("T:scrub:q4","T:cf:q4"),
 "Stale A":("A:S:stale","A:S:cf"),
 "Stale A, 4-bit":("A:S:stale:q4","A:S:cf:q4"),
 "Re-distilled exact A":("A:S:exact","A:S:cf"),
 "Re-distilled GA A":("A:S:ga","A:S:cf"),
 "Re-distilled SCRUB A":("A:S:scrub","A:S:cf"),
 "Stale B":("B:S:stale","B:S:cf"),
 "Stale B, 4-bit":("B:S:stale:q4","B:S:cf:q4"),
 "Re-distilled exact B":("B:S:exact","B:S:cf"),
 "Re-distilled GA B":("B:S:ga","B:S:cf"),
 "Re-distilled SCRUB B":("B:S:scrub","B:S:cf"),
}
def ks(a,b):
    a=np.sort(a); b=np.sort(b)
    grid=np.unique(np.concatenate([a,b]))
    ca=np.searchsorted(a,grid,side='right')/len(a)
    cb=np.searchsorted(b,grid,side='right')/len(b)
    return float(np.max(np.abs(ca-cb)))
def boot(a,b,B=3000):
    n,m=len(a),len(b); out=np.empty(B)
    for i in range(B):
        out[i]=ks(rng.choice(a,n,replace=True), rng.choice(b,m,replace=True))
    return np.percentile(out,[2.5,97.5])
def holm(ps):
    order=np.argsort(ps); m=len(ps); adj=np.empty(m); run=0.0
    for rank,idx in enumerate(order):
        val=(m-rank)*ps[idx]; run=max(run,val); adj[idx]=min(1.0,run)
    return adj
rows=[]
for split in ["digits_split0","digits_split1","digits_split2","fmnist_split0"]:
    d=np.load(os.path.join(base,split+"_gaps.npz"))
    ps=[]; tmp=[]
    for name,(ka,kb) in pairs.items():
        if ka not in d or kb not in d: continue
        a=d[ka]; b=d[kb]; r=ks_2samp(a,b,method='asymp')
        lo,hi=boot(a,b)
        tmp.append(dict(split=split,component=name,n=len(a),adv=r.statistic,p=r.pvalue,ci_lo=lo,ci_hi=hi))
        ps.append(r.pvalue)
    adj=holm(ps)
    for t,pa in zip(tmp,adj): t["p_holm"]=pa
    rows+=tmp
out=os.path.join(base,"bootstrap_cis.csv")
with open(out,"w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=["split","component","n","adv","p","p_holm","ci_lo","ci_hi"])
    w.writeheader()
    for r in rows: w.writerow({k:(f"{v:.4f}" if isinstance(v,float) else v) for k,v in r.items()})
print("wrote",out,"rows",len(rows))
for split in ["digits_split0","fmnist_split0"]:
    print("\n",split)
    for r in rows:
        if r["split"]==split:
            print(f'{r["component"]:24s} Adv={r["adv"]:.3f} p={r["p"]:.4f} holm={r["p_holm"]:.4f} CI=[{r["ci_lo"]:.3f},{r["ci_hi"]:.3f}]')
