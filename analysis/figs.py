import sys;sys.path[:0]=["/home/claude/work/fin","/home/claude/work/v5"]
LG=sys.argv[1]
from core import *
import os;os.chdir("/home/claude/work/fin")
from an2 import T,TAU,ext,S5
from relci import REL
from sklearn.metrics import confusion_matrix as cm,roc_curve,roc_auc_score
from scipy.stats import binom
import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt,shutil
from matplotlib.patches import FancyBboxPatch,Rectangle
V=f"/home/claude/work/v5/{LG}/";t_=lambda e,u:e if LG=="en" else u.replace("o'","o‘").replace("O'","O‘").replace("g'","g‘").replace("'","’")
plt.rcParams.update({"font.family":["Liberation Sans","DejaVu Sans"],"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
N={"svm_lgbm":"SVM + LightGBM","resnet50":"ResNet50","vit_base":"ViT-Base","hybrid":t_("Hybrid","Gibrid")};C={"resnet50":"#0072B2","vit_base":"#009E73","hybrid":"#D55E00"}
def save(f,n): f.savefig(V+n,dpi=600,bbox_inches="tight",pad_inches=.04);plt.close(f)
B=("#E3F0FA","#0072B2");Gr=("#E1F3EC","#009E73");Or=("#FBE9DD","#D55E00");Ye=("#FFF5D6","#B38600");Ne=("#ECEFF1","#5B6770")
fig,ax=plt.subplots(figsize=(7.2,5.55));ax.set(xlim=(-.6,100.6),ylim=(-.8,77));ax.axis("off")
def box(x,y,w,h,s,c=Ne,fs=6.7,z=2):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=1",fc=c[0],ec=c[1],lw=.9,zorder=z));ax.text(x+w/2,y+h/2,s,ha="center",va="center",fontsize=fs,linespacing=1.3,zorder=z+1)
def ar(a,b): ax.annotate("",b,a,arrowprops=dict(arrowstyle="-|>",color="#263238",lw=.9,shrinkA=0,shrinkB=0,mutation_scale=8),zorder=4)
ax.text(0,74.6,t_("(a) Evaluation protocol","(a) Baholash tartibi"),fontsize=8.5,fontweight="bold")
box(0,52,14.5,11,t_("Public dataset\n7200 images\n7013 after MD5","Ochiq to'plam\n7200 ta tasvir\n7013 tasi noyob"),fs=6.4)
for y,s,c in((63.5,t_("Random split\n(class-stratified)","Tasodifiy bo'linish\n(sinflar bo'yicha)"),B),(53.5,t_("Orientation-fixed groups\n(pHash and NCC)","Yo'nalishi qat'iy guruhlar\n(pHash va NCC)"),B),(43.5,t_("Transformation-aware groups\n(+ mirroring and rotation)","O'zgartirishni hisobga oluvchi\nguruhlar (+ aks, burish)"),Gr)): box(18.5,y,23.5,8,s,c,6.4);ar((14.5,57.5),(18.5,y+4))
for y,s in((63.5,t_("Test images with a training\ncounterpart: 71.2%","O'quv to'plamida nusxasi\nbor test tasvirlari: 71.2%")),(53.5,t_("Test images with a training\ncounterpart: 59.6%","O'quv to'plamida nusxasi\nbor test tasvirlari: 59.6%")),(43.5,t_("No linked image shared\nby partitions","Qismlar orasida bog'langan\ntasvir yo'q"))): box(45.5,y,21.5,8,s,fs=6.4);ar((42,y+4),(45.5,y+4))
box(70.5,43.5,11,8,t_("Weights, T\nand τ fixed","Vaznlar, T va\nτ qat'iy"),Ye,6.4);ar((67,47.5),(70.5,47.5))
for y,s,c in((63.5,t_("Internal test\n949 images","Ichki test\n949 ta tasvir"),Gr),(53.5,t_("BDNeuro-MRI\n183 of 5941 kept","BDNeuro-MRI\n5941 dan 183 tasi"),Or),(43.5,t_("DMCH: 1421\nno overlap","DMCH: 1421\nnusxa yo'q"),Or)): box(85.5,y,14.5,8,s,c,6.2);ar((81.5,47.5),(85.5,y+4))
ax.text(0,37.5,t_("(b) Compact hybrid model and referral rule","(b) Ixcham gibrid model va ko'rikka ajratish qoidasi"),fontsize=8.5,fontweight="bold")
ax.add_patch(Rectangle((13.2,11.2),66.3,24.2,fill=False,ec="#0072B2",lw=1,ls=(0,(4,2.5)),zorder=1));ax.text(14.4,33.2,t_("Proposed compact hybrid model","Taklif etilgan ixcham gibrid model"),fontsize=7,fontweight="bold",color="#004B78",va="center")
box(0,17,10.2,10,t_("MRI slice\n224 × 224","MRT kesimi\n224 × 224"),fs=6.4)
box(14.7,17,13.3,10,t_("ResNet50\nstages 1–3\n1024 × 14 × 14","ResNet50\n1–3-bosqichlar\n1024 × 14 × 14"),B,6.3);box(30.8,17,11.7,10,t_("1 × 1 conv\n256 × 14 × 14","1 × 1 konv.\n256 × 14 × 14"),B,6.3)
box(45.8,23.8,16,7.4,t_("Average pooling\n(local vector, 256)","O'rtachalash\n(lokal vektor, 256)"),B,6.2);box(45.8,12.7,16,9.3,t_("196 tokens + position\n2-layer Transformer\nmean (global, 256)","196 token + pozitsiya\n2 qatlamli Transformer\no'rtacha (global, 256)"),Gr,6)
box(65,16.4,13,11.2,t_("Concatenation\nLayerNorm\nDropout\nlinear (4)","Birlashtirish\nLayerNorm\nDropout\nchiziqli (4)"),fs=6.2)
box(83,17,17,10,t_("Temperature-scaled\nsoftmax p and\nentropy H(p)","Kalibrlangan\nsoftmax p va\nentropiya H(p)"),Ye,6.3)
for a,b in(((10.2,22),(14.7,22)),((28,22),(30.8,22)),((42.5,23.5),(45.8,27.5)),((42.5,20.5),(45.8,17.3)),((61.8,27.5),(65,23.6)),((61.8,17.3),(65,20.4)),((78,22),(83,22)),((88.5,17),(80,7.6)),((94,17),(92,7.6))): ar(a,b)
box(65,0,18,7.6,t_("H(p) ≤ τ\nautomatic label","H(p) ≤ τ\navtomatik belgi"),Gr,6.5);box(85.5,0,14.5,7.6,t_("H(p) > τ\nreader review","H(p) > τ\nshifokor ko'rigi"),Or,6.5);save(fig,"f1.png")
shutil.copy("/home/claude/work/v5/f2.png",V+"f2.png")
wc,nc=t_("Counterpart in training","O'quv to'plamida nusxasi bor"),t_("No counterpart","Nusxasi yo'q");O=["svm_lgbm","resnet50","hybrid","vit_base"]
def dumb(ax,i,a,b,fm="{:.1f}",pad=.5):
    ax.plot([b,a],[i,i],color="#B0BEC5",lw=2,zorder=1);ax.scatter(a,i,s=45,color="#37474F",zorder=2,label=wc if i==0 else None);ax.scatter(b,i,s=45,color="#D55E00",zorder=2,label=nc if i==0 else None)
    l,r=(b,a) if b<a else (a,b);ax.text(r+pad,i,fm.format(r).replace("-","−"),va="center",fontsize=8);ax.text(l-pad,i,fm.format(l).replace("-","−"),va="center",ha="right",fontsize=8)
def leg(fig,ax): h,l=ax.get_legend_handles_labels();fig.legend(h,l,frameon=False,loc="lower center",ncol=4,fontsize=8,bbox_to_anchor=(.5,-.04))
fig,axs=plt.subplots(1,2,figsize=(7.4,2.7),sharey=True)
for ax,s,S,t in zip(axs,("random","group"),((1,2,3),S5),(t_("(a) Random split","(a) Tasodifiy bo'linish"),t_("(b) Orientation-fixed split","(b) Yo'nalishi qat'iy bo'linish"))):
    p=part(s);k=p.inv.isin(man[man["split_"+s]==0].inv).values
    for i,m in enumerate(O): o=np.mean([L(s,m,q)["test"].argmax(1)==p.label.values for q in S],0);dumb(ax,i,100*o[k].mean(),100*o[~k].mean(),pad=.6)
    ax.set(yticks=range(4),yticklabels=[N[m] for m in O],xlim=(79.5,102.8),xticks=[80,85,90,95,100],ylim=(-.5,3.5),xlabel=t_("Accuracy (%)","Aniqlik (%)"));ax.set_title(f"{t}: {k.sum()} / {(~k).sum()}",fontsize=9)
leg(fig,axs[0]);fig.tight_layout(rect=(0,.05,1,1));save(fig,"f3.png")
fig,axs=plt.subplots(1,2,figsize=(7.4,2.7),sharey=True)
for ax,n,t,x,xl in zip(axs,("gap","ref"),(t_("(a) Confidence minus accuracy","(a) Ishonch va aniqlik farqi"),t_("(b) Images referred at a nominal 10%","(b) Nominal 10% da ko'rikka ajratilgan")),(t_("Calibration gap (points)","Kalibrlash farqi (punkt)"),t_("Referral rate (%)","Ajratish ulushi (%)")),((-8,8),(0,25))):
    for i,m in enumerate(O): a,b=REL[m,n][0].mean(),REL[m,n][1].mean();dumb(ax,i,a,b,pad=.5 if n=="gap" else .8)
    ax.axvline(0 if n=="gap" else 10,color="#546E7A",lw=1,ls=":",zorder=0);ax.set(yticks=range(4),yticklabels=[N[m] for m in O],ylim=(-.5,3.5),xlim=xl,xlabel=x);ax.set_title(t,fontsize=9)
leg(fig,axs[0]);fig.tight_layout(rect=(0,.05,1,1));save(fig,"f4.png")
y=part("inv").label.values;cl=t_("Glioma|Mening.|No tumor|Pituitary","Glioma|Mening.|O'smasiz|Gipofiz").split("|");fig,axs=plt.subplots(1,3,figsize=(7.4,2.75))
for i,m in enumerate(("resnet50","vit_base","hybrid")):
    Q=100*np.mean([cm(y,L("inv",m,s)["test"].argmax(1),normalize="true") for s in S5],0);a=axs[i];a.imshow(Q,cmap="Blues",vmin=0,vmax=100)
    for r in range(4):
        for c in range(4):a.text(c,r,f"{Q[r,c]:.1f}",ha="center",va="center",fontsize=7.5,color="white" if Q[r,c]>50 else "black")
    a.set_xticks(range(4),cl,fontsize=6.8);a.set_yticks(range(4),cl if i==0 else [],fontsize=6.8);a.set_title(N[m],fontsize=9);a.set_xlabel(t_("Predicted","Bashorat"),fontsize=8);a.spines[:].set_visible(False)
axs[0].set_ylabel(t_("Reference","Haqiqiy sinf"),fontsize=8);fig.tight_layout();save(fig,"f5.png")
e,c=ext("dataset");e3,c3=ext("dataset2");y3=e3["y"][c3]==4;fig,axs=plt.subplots(1,2,figsize=(7.4,3));g=np.linspace(0,1,201)
for m,ls in(("resnet50","-"),("vit_base","--"),("hybrid","-.")):
    r=[];q=[];au=[]
    for s in S5:
        p=R.softmax(L("inv",m,s)["test"]/T[m,s]);er=(p.argmax(1)!=y)[np.argsort(R.entropy(p),kind="stable")];n=len(er);r.append(100*np.cumsum(er)/np.arange(1,n+1))
        w=R.softmax(e3[f"{m}__s{s}"][c3]/T[m,s]);fp,tp,_=roc_curve(y3,1-w[:,2]);q.append(np.interp(g,fp,tp));au.append(roc_auc_score(y3,1-w[:,2]))
    x=100*np.arange(1,n+1)/n;axs[0].plot(x,np.mean(r,0),ls,color=C[m],lw=1.7,label=N[m]);axs[1].plot(100*g,100*np.mean(q,0),ls,color=C[m],lw=1.7,label=f"{N[m]} (AUC {np.mean(au):.2f})")
axs[0].set(xlim=(20,100),ylim=(0,7),xlabel=t_("Coverage: images kept (%)","Qamrov: qoldirilgan tasvirlar (%)"),ylabel=t_("Error among kept images (%)","Qoldirilganlardagi xato (%)"));axs[0].set_title(t_("(a) Internal test","(a) Ichki test"),fontsize=9);axs[0].legend(frameon=False,fontsize=7.5,loc="upper left")
axs[1].plot([0,100],[0,100],":",color="#78909C",lw=1);axs[1].set(xlim=(0,100),ylim=(0,100),xlabel=t_("1 − specificity (%)","1 − xoslik (%)"),ylabel=t_("Sensitivity (%)","Sezgirlik (%)"));axs[1].set_title(t_("(b) Tumor detection, DMCH dataset","(b) O'smani aniqlash, DMCH to'plami"),fontsize=9);axs[1].legend(frameon=False,fontsize=7.5,loc="lower right");fig.tight_layout();save(fig,"f6.png")
fig,axs=plt.subplots(1,3,figsize=(7.4,2.7),sharey=True);q=[5,10,15];G={}
for a,m in zip(axs,("resnet50","vit_base","hybrid")):
    for lab,col,mk,k,gf in((t_("Internal","Ichki"),"#37474F","o","i",lambda s:L("inv",m,s)["test"]),(t_("BDNeuro-MRI (retained)","BDNeuro-MRI (qoldirilgan)"),"#0072B2","s","b",lambda s:e[f"{m}__s{s}"][c]),("DMCH","#D55E00","^","d",lambda s:e3[f"{m}__s{s}"][c3])):
        v=np.array([[100*(R.entropy(R.softmax(gf(s)/T[m,s]))>TAU[m,s][z]).mean() for z in q] for s in S5]);G[m,k]=v[:,1]/100;a.errorbar(q,v.mean(0),v.std(0,ddof=1),marker=mk,ms=5,color=col,capsize=2,label=lab)
    a.plot(q,q,":",color="black",label="Nominal");a.set(xticks=q,ylim=(0,70));a.set_title(N[m],fontsize=9)
axs[1].set_xlabel(t_("Referral rate set on validation data (%)","Validatsiyada belgilangan ajratish ulushi (%)"));axs[0].set_ylabel(t_("Observed referral rate (%)","Kuzatilgan ulush (%)"));leg(fig,axs[0]);fig.tight_layout(rect=(0,.05,1,1));save(fig,"f7.png")
fig,axs=plt.subplots(1,3,figsize=(7.4,2.7),sharey=True);nn=np.arange(10,151,10)
for a,m in zip(axs,("resnet50","vit_base","hybrid")):
    for lab,col,mk,k in((t_("Internal (false alarms)","Ichki (yolg'on signal)"),"#37474F","o","i"),(t_("BDNeuro-MRI (retained)","BDNeuro-MRI (qoldirilgan)"),"#0072B2","s","b"),("DMCH","#D55E00","^","d")):
        a.plot(nn,[100*np.mean([binom.sf(binom.ppf(.99,n,.1),n,p) for p in G[m,k]]) for n in nn],marker=mk,ms=3.5,color=col,lw=1.5,label=lab)
    a.set(ylim=(-2,104),xticks=[20,50,100,150]);a.set_title(N[m],fontsize=9)
axs[1].set_xlabel(t_("Images per batch","Guruhdagi tasvirlar soni"));axs[0].set_ylabel(t_("Alarm probability (%)","Signal ehtimolligi (%)"));leg(fig,axs[0]);fig.tight_layout(rect=(0,.05,1,1));save(fig,"f8.png")
