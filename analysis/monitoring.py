import sys,os
sys.path.insert(0,"/home/claude/work/fin");os.chdir("/home/claude/work/fin")
from core import *
from an2 import T,TAU,ext,S5
from scipy.stats import binom
N=(20,50,100);lim={n:int(binom.ppf(.99,n,.10)) for n in N}
y=part("inv")
def rate(z,m,s): return float((R.entropy(R.softmax(z/T[m,s]))>TAU[m,s][10]).mean())
e,c=ext("dataset");e3,c3=ext("dataset2")
MON={}
for m in M[:3]:
    r={"i":[rate(L("inv",m,s)["test"],m,s) for s in S5],"b":[rate(e[f"{m}__s{s}"][c],m,s) for s in S5],"d":[rate(e3[f"{m}__s{s}"][c3],m,s) for s in S5]}
    for k,v in r.items():
        for n in N: MON[m,k,n]=[100*float(binom.sf(lim[n],n,p)) for p in v]
if __name__=="__main__":
    print(lim,{n:round(100*float(binom.sf(lim[n],n,.1)),2) for n in N})
    for k,v in MON.items(): print(k,round(np.mean(v),1),np.round(v,1))
    # klasterlangan (ketma-ket guruh) tekshiruv
    g=y.inv.values;rg=np.random.default_rng(0);ug,gi=np.unique(g,return_inverse=True);mem=[np.where(gi==i)[0] for i in range(len(ug))]
    for m in M[:3]:
        h=[(R.entropy(R.softmax(L("inv",m,s)["test"]/T[m,s]))>TAU[m,s][10]) for s in S5]
        for n in N:
            a=[]
            for _ in range(2000):
                o=np.concatenate([mem[i] for i in rg.permutation(len(ug))[:n]])[:n];a.append([x[o].sum()>lim[n] for x in h])
            print("internal, whole groups",m,n,round(100*np.mean(a),1))
