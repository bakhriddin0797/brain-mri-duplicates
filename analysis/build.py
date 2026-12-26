import re,sys,subprocess,os
sys.path.insert(0,"/home/claude/work/fin")
from core import *
os.chdir("/home/claude/work/fin")
from an2 import T,TAU,ext,S5
from sklearn.metrics import f1_score,roc_auc_score
os.chdir("/home/claude/work/v5");sys.path.insert(0,"/home/claude/work/v5")
from refs import REFS
NM={"svm_lgbm":"SVM + LightGBM","resnet50":"ResNet50","vit_base":"ViT-Base","hybrid":"Hybrid (proposed)","cnn_only":"Local branch only","tr_only":"Global branch only"}
f=lambda v,k=1:f"{np.mean(v):.{k}f} ± {np.std(v,ddof=1):.{k}f}"; mn=lambda s:str(s).replace("-","−")
def tab(cap,head,rows,note=None):
    s=f'\n::: {{custom-style="MDPI_4.1_table_caption"}}\n{cap}\n:::\n\n|'+"|".join(head)+"|\n|:--|"+":-:|"*(len(head)-1)+"\n"+"\n".join("|"+"|".join(r)+"|" for r in rows)+"\n"
    return s+(f'\n::: {{custom-style="MDPI_4.3_table_footer"}}\n{note}\n:::\n' if note else "")
ci=lambda c:mn(f"{c[0]:.1f}")+" to "+mn(f"{c[1]:.1f}")
S={};E=d2["edges"];e1=E[(E[:,0]<E[:,1])&(E[:,2]>=float(d2["ncc"]))];S["SHARE"]=f"{100*(~((e1[:,3]==0)&(e1[:,4]==0))).mean():.0f}"
rows=[]
for s,n in(("random","Random"),("group","Orientation-fixed"),("inv","Transformation-aware")):
    for k,q in enumerate(("Training","Validation","Test")): a=man[man["split_"+s]==k].label.values;c=np.bincount(a,minlength=4);rows.append([n if k==0 else "",q]+[str(x) for x in c]+[str(len(a))])
S["T1"]=tab("**Table 2.** Number of images per split and class.",["Split","Partition","Glioma","Meningioma","No tumor","Pituitary","Total"],rows)
rows=[];mac=[]
for s,Sd,n in(("random",(1,2,3),"Random split"),("group",S5,"Orientation-fixed split")):
    t=part(s);k=t.inv.isin(man[man["split_"+s]==0].inv).values;rows.append([f"**{n}** (*n* = {k.sum()} / {(~k).sum()})"]+[""]*4)
    for m in("svm_lgbm","resnet50","hybrid","vit_base"):
        a=np.mean([L(s,m,i)["test"].argmax(1)==t.label.values for i in Sd],0);c=pc(boot([a[k]],t.inv.values[k])[0]-boot([a[~k]],t.inv.values[~k])[0])
        rows.append([NM[m].replace(" (proposed)",""),f"{100*a[k].mean():.1f}",f"{100*a[~k].mean():.1f}",f"{100*(a[k].mean()-a[~k].mean()):.1f}",ci(c)])
        if s=="group": z=[np.mean([a[q&(t.label.values==c_)].mean() for c_ in range(4)]) for q in(k,~k)];mac.append(100*(z[0]-z[1]))
S["T2"]=tab("**Table 3.** Accuracy (%) on test images with and without a transformation-aware counterpart in the training data.",["Model","Counterpart in training","No counterpart","Difference (points)","95% CI"],rows,"Means over three seeds (random split) or five seeds (orientation-fixed split). *n*: number of test images with / without a counterpart. CI: bootstrap confidence interval, resampled by group.")
S["MACRO"]=f"{mac[0]:.1f} points for the conventional baseline, {mac[1]:.1f} for ResNet50, {mac[2]:.1f} for the hybrid and {mac[3]:.1f} for ViT-Base"
rows=[["Test images with a counterpart in training (%)"]+[f"{100*part(s).inv.isin(man[man['split_'+s]==0].inv).mean():.1f}" for s in("random","group","inv")]]
for m in("svm_lgbm","resnet50","hybrid","vit_base"): rows.append([NM[m].replace(" (proposed)","")+", accuracy (%)"]+[f([100*(L(s,m,i)["test"].argmax(1)==part(s).label.values).mean() for i in Sd]) for s,Sd in(("random",(1,2,3)),("group",S5),("inv",S5))])
S["T3"]=tab("**Table 4.** Remaining overlap and test accuracy under the three splits.",["","Random (*n* = 1052)","Orientation-fixed (*n* = 1090)","Transformation-aware (*n* = 949)"],rows,"Accuracy: mean ± standard deviation over three seeds (random split) or five seeds (grouped splits).")
y=part("inv").label.values;rows=[];ref={}
for m in["svm_lgbm"]+M:
    r=[]
    for s in S5:
        d=L("inv",m,s);t=temp(d);p=R.softmax(d["test"]/t);o=p.argmax(1)==y;h=R.entropy(p);r.append([100*o.mean(),100*f1_score(y,p.argmax(1),average="macro"),roc_auc_score(y,p/p.sum(1,keepdims=True),multi_class="ovr"),R.ece(p,y),1000*R.aurc(h,o)])
        if m in M[:3]:
            for q in(5,10,15):k=h<=TAU[m,s][q];ref.setdefault(("i",m,q),[]).append([100*(~k).mean(),100*o[k].mean()])
    a=np.array(r);rows.append([NM[m],f(a[:,0]),f(a[:,1]),f(a[:,2],3),f(a[:,3],3),f(a[:,4])])
S["T4"]=tab("**Table 6.** Internal test performance under the transformation-aware split (*n* = 949).",["Model","Accuracy (%)","Macro-F1 (%)","AUC","ECE","AURC × 10^3^"],rows,"Mean ± standard deviation over five seeds. AUC: macro-averaged one-vs-rest area under the receiver operating characteristic curve; ECE: expected calibration error after temperature scaling; AURC: area under the risk–coverage curve (lower is better).")
tt=lambda m:np.mean([float(L("inv",m,s)["train_s"]) for s in S5]);S["TIME"]=f"{tt('hybrid'):.0f} vs. {tt('vit_base'):.0f} s"
e,c=ext("dataset");yy=e["y"][c];e3,c3=ext("dataset2");y3=e3["y"][c3]==4;rows=[]
for m in M:
    a=[];b=[]
    for s in S5:
        p=R.softmax(e[f"{m}__s{s}"][c]/T[m,s]);o=p.argmax(1)==yy;h=R.entropy(p);a.append(100*o.mean())
        w=R.softmax(e3[f"{m}__s{s}"][c3]/T[m,s]);h3=R.entropy(w);pos=w.argmax(1)!=2;b.append([100*pos[y3].mean(),100*(~pos[~y3]).mean(),roc_auc_score(y3,1-w[:,2])])
        if m in M[:3]:
            for q in(5,10,15):
                k=h<=TAU[m,s][q];ref.setdefault(("b",m,q),[]).append([100*(~k).mean(),100*o[k].mean()]);k=h3<=TAU[m,s][q];ref.setdefault(("d",m,q),[]).append([100*(~k).mean(),100*(~pos&k)[y3].mean()])
    b=np.array(b);rows.append([NM[m],f(a),f(b[:,0]),f(b[:,1]),f(b[:,2],3)])
S["T5"]=tab("**Table 7.** External performance of models trained on the transformation-aware split.",["Model","BDNeuro-MRI, retained (*n* = 183): accuracy (%)","DMCH (*n* = 1421): sensitivity (%)","DMCH: specificity (%)","DMCH: AUC"],rows,"Mean ± standard deviation over five seeds. DMCH results refer to tumor (*n* = 159) versus no tumor (*n* = 1262).")
rows=[]
for m in M[:3]:
    for q in(5,10,15): i,b_,d_=[np.array(ref[z,m,q]) for z in "ibd"];rows.append([NM[m] if q==5 else "",str(q),f(i[:,0]),f(i[:,1]),f(b_[:,0]),f(d_[:,0]),f(d_[:,1])])
S["T6"]=tab("**Table 8.** Referral with thresholds fixed on internal validation data.",["Model","Nominal rate (%)","Internal: referred (%)","Internal: accuracy, retained (%)","BDNeuro-MRI: referred (%)","DMCH: referred (%)","DMCH: tumors missed and not referred (%)"],rows,"Mean ± standard deviation over five seeds. The last column gives the percentage of all 159 tumor images that were labeled as no tumor and not referred.")
from relci import REL;os.chdir("/home/claude/work/v5")
dg=lambda n:2 if n=='unr' else 1
rows=[];g=lambda v:mn(f"{v.mean():.1f} ± {v.std(ddof=1):.1f}")
for n,tt_ in(("gap",'Confidence minus accuracy (points)'),("ref",'Referred at a nominal 10% (%)'),("unr",'Wrong and not referred (% of images)')):
    for i,m in enumerate(("svm_lgbm","resnet50","hybrid","vit_base")):
        a,b_,c_=REL[m,n];rows.append([tt_ if i==0 else "",NM[m].split(" (")[0],g(a),g(b_),mn(f"{b_.mean()-a.mean():.{dg(n)}f} ({c_[0]:.{dg(n)}f}")+' to '+mn(f"{c_[1]:.{dg(n)}f})")])
S["TR"]=tab('**Table 5.** Calibration and referral on test images with and without a counterpart in the training data (orientation-fixed split).',['Measure', 'Model', 'Counterpart in training', 'No counterpart', 'Difference (95% CI)'],rows,'Mean ± standard deviation over five seeds; *n* = 650 images with and 440 without a counterpart. CI: bootstrap confidence interval, resampled by group and seed.')
from mon import MON;os.chdir("/home/claude/work/v5")
rows=[]
for k,n in(("i","Internal test"),("b","BDNeuro-MRI, retained"),("d","DMCH")):
    for m in M[:3]: rows.append([n if m==M[0] else "",NM[m]]+[f(MON[m,k,x]) for x in(20,50,100)])
S["T7"]=tab("**Table 9.** Probability (%) that a batch raises an alarm on the referral rate (nominal rate 10%).",["Dataset","Model","20 images","50 images","100 images"],rows,"Mean ± standard deviation over five seeds, for batches drawn at random. An alarm is raised when more than 6, 10 or 18 images are referred. For internal data, the values are false alarm rates.")
Y,NR="Yes","NR"
S["T0"]=tab("**Table 1.** Comparison with the closest previous studies.",["Study","Mirrored or rotated copies screened","Affected test images compared or removed","External data","Fixed referral threshold tested on external data"],[
["Vangala et al. [@vangala]",NR,Y,Y,NR],["Duong et al. [@duong]",Y,Y,NR,NR],["Vu [@vu]","Mirrored",Y,Y,NR],["Akdam et al. [@akdam]",NR,Y,Y,NR],["Asare [@asare]",NR,Y,Y,"NR (internal only)"],["Sharma [@sharma]",NR,NR,"No","No (internal only)"],["Tabatabaee and Khasawneh [@syn]",NR,NR,Y,Y],["Chen et al. [@chen]",NR,NR,Y,Y],["**This study**",Y,Y,Y,Y]],"NR: not reported in the text available to us.")
S["ABB"]="|a|b|\n|:--|:--|\n"+"\n".join(f"|{x}|{y_}|" for x,y_ in(("AUC","Area under the receiver operating characteristic curve"),("AURC","Area under the risk–coverage curve"),("CI","Confidence interval"),("CNN","Convolutional neural network"),("DMCH","Dhaka Medical College Hospital"),("ECE","Expected calibration error"),("MRI","Magnetic resonance imaging"),("NCC","Normalized cross-correlation"),("SVM","Support vector machine"),("ViT","Vision Transformer")))
t=open("en_src.md").read()
S["HL"]=open("hl.md").read()
for k in("T0","ABB","HL"): t=t.replace(f"@@{k}@@",S.pop(k))
order=[]
def rep(m):
    n=[]
    for k in re.findall(r"@(\w+)",m[0]):
        assert k in REFS,k
        if k not in order: order.append(k)
        n.append(order.index(k)+1)
    n.sort();o=[];i=0
    while i<len(n):
        j=i
        while j+1<len(n) and n[j+1]==n[j]+1:j+=1
        o.append(str(n[i]) if i==j else f"{n[i]},{n[j]}" if j==i+1 else f"{n[i]}–{n[j]}");i=j+1
    return "\\["+",".join(o)+"\\]"
t=re.sub(r"\[@\w+(?:; @\w+)*\]",rep,t)
print("ishlatilmagan:",set(REFS)-set(order),"jami",len(order))
S["REFS"]="\n\n".join(f'::: {{custom-style="MDPI_8.1_references"}}\n{REFS[k]}\n:::' for k in order)
for k,v in S.items(): t=t.replace(f"@@{k}@@",v)
assert "@@" not in t; open("en_out.md","w").write(t)
subprocess.run("pandoc en_out.md --resource-path=en --reference-doc=ref.docx -o en_raw.docx",shell=True,check=True)
exec(open("en_fmt.py").read())
