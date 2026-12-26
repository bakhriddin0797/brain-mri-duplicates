import sys,os
sys.path.insert(0,"/home/claude/work/fin");os.chdir("/home/claude/work/fin")
from core import *
S5=range(1,6)
t=part("group");y=t.label.values;g=t.inv.values;k=t.inv.isin(man[man["split_group"]==0].inv).values
REL={}
for m in("svm_lgbm","resnet50","hybrid","vit_base"):
    G=[];F_=[];U=[]
    for s in S5:
        d=L("group",m,s);T=temp(d);tau=np.quantile(R.entropy(R.softmax(d["val"]/T)),.9)
        p=R.softmax(d["test"]/T);h=R.entropy(p);o=p.argmax(1)==y;G.append(p.max(1)-o);F_.append((h>tau)*1.);U.append((~o&(h<=tau))*1.)
    for n,X in(("gap",G),("ref",F_),("unr",U)):
        X=np.array(X);a=boot(X[:,k],g[k])[1];b=boot(X[:,~k],g[~k])[1]
        REL[m,n]=(100*X[:,k].mean(1),100*X[:,~k].mean(1),pc(b-a))
if __name__=="__main__":
    for q,v in REL.items(): print(q,"%.2f±%.2f | %.2f±%.2f | diff %.2f"%(v[0].mean(),v[0].std(ddof=1),v[1].mean(),v[1].std(ddof=1),v[1].mean()-v[0].mean()),v[2])
