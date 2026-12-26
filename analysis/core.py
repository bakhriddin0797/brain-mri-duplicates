import sys,numpy as np,pandas as pd
sys.path.insert(0,"/home/claude/work");import run as R
from scipy.optimize import minimize_scalar
D="/home/claude/work/"
man=pd.read_csv(D+"real/split_manifest.csv");d2=np.load(D+"fin/data2.npz");man["inv"]=d2["group"];man["split_inv"]=d2["split_inv"]
M=["resnet50","vit_base","hybrid","cnn_only","tr_only"]
def L(s,k,i): return np.load(D+(f"fin/inv__{k}__s{i}.npz" if s=="inv" else f"real/runs/{s}__{k}__s{i}.npz"))
def temp(d): return float(np.exp(minimize_scalar(lambda t:R.nll(R.softmax(d["val"]/np.exp(t)),d["yv"]),bounds=(-3,3),method="bounded").x))
rng=np.random.default_rng(1)
def boot(X,g,B=10000):
    gi=np.unique(g,return_inverse=True)[1];G=gi.max()+1;ng=np.bincount(gi);C=np.stack([np.bincount(gi,d,G) for d in X]);W=rng.multinomial(G,np.ones(G)/G,size=B).astype(float);A=W@C.T/(W@ng)[:,None];V=rng.multinomial(len(X),np.ones(len(X))/len(X),size=B)/len(X)
    return A.mean(1),(A*V).sum(1)
pc=lambda x:np.percentile(100*x,[2.5,97.5]).round(2).tolist()
def part(s): return man[man["split_"+s]==2].reset_index(drop=True)
