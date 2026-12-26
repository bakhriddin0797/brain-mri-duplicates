from core import *
from sklearn.metrics import recall_score,f1_score,roc_auc_score,confusion_matrix
S5=range(1,6);T={(m,s):temp(L("inv",m,s)) for m in M for s in S5}
TAU={(m,s):{q:np.quantile(R.entropy(R.softmax(L("inv",m,s)["val"]/T[m,s])),1-q/100) for q in(5,10,15)} for m in M for s in S5}
def ext(n):
    e=np.load(D+f"fin/ext2_{n}.npz");c=(e["best"]==0)&(e["y"]>=0);return e,c
if __name__=="__main__":
    ti=part("inv");y=ti.label.values
    for m in M:
        r=[];ref={5:[],10:[],15:[]}
        for s in S5:
            d=L("inv",m,s);p=R.softmax(d["test"]/T[m,s]);o=p.argmax(1)==y;h=R.entropy(p);r.append([100*o.mean(),100*f1_score(y,p.argmax(1),average="macro"),R.ece(R.softmax(d["test"]),y),R.ece(p,y),1000*R.aurc(h,o)])
            for q in ref:k=h<=TAU[m,s][q];ref[q].append([100*(~k).mean(),100*o[k].mean(),100*(~o&~k).sum()/(~o).sum()])
        print(m,np.mean(r,0).round(3),{q:np.mean(v,0).round(1).tolist() for q,v in ref.items()})
    e,c=ext("dataset");yy=e["y"][c];g=e["grp"][c]
    ok={m:np.stack([e[f"{m}__s{s}"][c].argmax(1)==yy for s in S5]).astype(float) for m in M}
    for a,b in(("hybrid","resnet50"),("hybrid","vit_base"),("vit_base","resnet50"),("hybrid","tr_only")):
        x,z=boot(ok[a]-ok[b],g);print("BD",a,b,round(100*(ok[a]-ok[b]).mean(),2),pc(x),pc(z))
    for m in M: print("BD acc CI",m,round(100*ok[m].mean(),1),pc(boot(ok[m],g)[1]))
    e,c=ext("dataset2");yy=e["y"][c];g=e["grp"][c];tum=yy==4
    for m in M:
        rr=[];se=[]
        for s in S5:
            p=R.softmax(e[f"{m}__s{s}"][c]/T[m,s]);h=R.entropy(p);pr=p.argmax(1)!=2;row=[100*pr[tum].mean(),100*(~pr[~tum]).mean(),roc_auc_score(tum,1-p[:,2])];se.append(row)
            for q in(5,10,15):k=h<=TAU[m,s][q];rr.append([q,100*(~k).mean(),100*(~k[tum]).mean(),100*(~k[~tum]).mean(),100*(~pr&k)[tum].mean(),100*(pr&k)[~tum].mean(),100*(~pr&tum&~k).sum()/(~pr&tum).sum()])
        rr=pd.DataFrame(rr,columns=["q","ref","ref_tum","ref_no","tumor_missed_unreferred%","no_falsealarm_unref%","missed tumors referred%"]).groupby("q").mean().round(1);print("\nDMCH",m,np.mean(se,0).round(3),np.std(se,0,ddof=1).round(3));print(rr.to_string())
    # guruh+seed bootstrap: sezgirlik va xoslik
    for nm,mask in(("sens",tum),("spec",~tum)):
        A={m:np.stack([((e[f"{m}__s{s}"][c].argmax(1)!=2)==tum)[mask] for s in S5]).astype(float) for m in M}
        for m in M:print(nm,m,round(100*A[m].mean(),1),pc(boot(A[m],g[mask])[1]))
        for b in("resnet50","vit_base"):print(nm,"hybrid-",b,round(100*(A["hybrid"]-A[b]).mean(),1),pc(boot(A["hybrid"]-A[b],g[mask])[1]))
    # between-split
    for m in["svm_lgbm"]+M[:3]:
        v={}
        for s,S in(("random",(1,2,3)),("group",S5),("inv",S5)):
            t=part(s);a=np.stack([L(s,m,i)["test"].argmax(1)==t.label.values for i in S]).astype(float);v[s]=boot(a,t.inv.values)[1];print(m,s,f"{100*a.mean():.1f}",end=" ")
            v[s+"m"]=a.mean()
        print("rand-inv",round(100*(v["randomm"]-v["invm"]),1),pc(v["random"]-v["inv"]),"group-inv",round(100*(v["groupm"]-v["invm"]),1),pc(v["group"]-v["inv"]))
