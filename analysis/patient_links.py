"""Duplicate and patient links: Sections 4.1-4.3 (checks) and 4.6 (Table 7).
Run from any folder:  python analysis/patient_links.py     Needs numpy, pandas, scipy. No GPU, no images."""
import os
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
man = pd.read_csv(f"{D}/split_assignments.csv"); n = len(man); lab = man.label.values
COL = {"orientation_fixed": "split_orientation_fixed", "transformation_aware": "split_transformation_aware"}
inv = man["group_transformation_aware"].values                                   # groups of the extended search
codes = pd.read_csv(f"{D}/data/patient_codes_duong_et_al.csv").set_index("file").reindex(man.file)
known = codes.fs_pid.notna().values; pid = codes.fs_pid.astype(str).where(known, "").values; slc = codes.fs_name.astype(str).where(known, "").values
E = np.load(f"{D}/data/duplicate_links.npz")["edges"]          # i, j, NCC, angle, flip
MODELS = {"svm_lgbm": "SVM + LightGBM", "resnet50": "ResNet50", "vit_base": "ViT-Base", "hybrid": "Hybrid"}
SEEDS = range(1, 6); rng = np.random.default_rng(1)

def softmax(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def entropy(p): return -(p * np.log(p + 1e-12)).sum(1) / np.log(p.shape[1])
def load(split, m, s): return np.load(f"{D}/predictions/{split}__{m}__s{s}.npz")
def temperature(z, y):
    f = lambda t: -np.log(np.clip(softmax(z / np.exp(t))[np.arange(len(y)), y], 1e-12, 1)).mean()
    return float(np.exp(minimize_scalar(f, bounds=(-3, 3), method="bounded").x))
def components(a, b): return connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)[1]
def boot(X, g, B=10000):                                      # groups and seeds are resampled together
    gi = np.unique(g, return_inverse=True)[1]; G = gi.max() + 1; ng = np.bincount(gi)
    C = np.stack([np.bincount(gi, d, G) for d in X]); W = rng.multinomial(G, np.ones(G) / G, size=B).astype(float)
    A = W @ C.T / (W @ ng)[:, None]; V = rng.multinomial(len(X), np.ones(len(X)) / len(X), size=B) / len(X); return (A * V).sum(1)
def ci(x): return "%.1f to %.1f" % tuple(np.percentile(100 * x, [2.5, 97.5]))
def idx(split, part): return np.where(man[COL[split]].values == part)[0]
def measures(split, m, val_mask=None):
    """accuracy, confidence minus accuracy, referred at 10%; arrays of shape (seeds, test images)"""
    y = lab[idx(split, 2)]; out = []
    for s in SEEDS:
        d = load(split, m, s); k = slice(None) if val_mask is None else val_mask; zv, yv = d["val"][k], d["yv"][k]
        T = temperature(zv, yv); tau = np.quantile(entropy(softmax(zv / T)), .9); p = softmax(d["test"] / T); ok = p.argmax(1) == y
        out.append((ok * 1., p.max(1) - ok, (entropy(p) > tau) * 1.))
    return [np.stack(x) for x in zip(*out)]

if __name__ == "__main__":
    q = E[E[:, 0] < E[:, 1]]; i, j, v = q[:, 0].astype(int), q[:, 1].astype(int), q[:, 2]; both = known[i] & known[j]
    print("4.1 Check of the links (known patients):", known.sum(), "images")
    for t in (.92, .98):
        k = both & (v >= t); print(f"  NCC >= {t}: {k.sum()} links, same patient {100*(pid[i[k]]==pid[j[k]]).mean():.1f}%, same slice {100*(slc[i[k]]==slc[j[k]]).mean():.1f}%")

    te, tr, va = (idx("orientation_fixed", p) for p in (2, 0, 1)); copy = np.isin(inv[te], inv[tr]); vcopy = np.isin(inv[va], inv[tr])
    te2 = idx("transformation_aware", 2); pos = {z: c for c, z in enumerate(te2)}; same = np.array([c for c, z in enumerate(te) if copy[c] and z in pos]); same2 = np.array([pos[te[c]] for c in same])
    print(f"\n4.2 Same {len(same)} images: accuracy with / without a copy seen in training")
    for m, name in MODELS.items():
        a, b = measures("orientation_fixed", m), measures("transformation_aware", m)
        print(f"  {name:15s} {100*a[0][:,same].mean():.1f} / {100*b[0][:,same2].mean():.1f}  difference CI {ci(boot(a[0][:,same]-b[0][:,same2], inv[te[same]]))} | referred {100*a[2][:,same].mean():.1f} / {100*b[2][:,same2].mean():.1f}")
    print("\n4.3 Temperature and threshold set on validation images without a copy: referred with / without a copy (%)")
    for m, name in MODELS.items(): r = measures("orientation_fixed", m, ~vcopy)[2]; print(f"  {name:15s} {100*r[:,copy].mean():.1f} / {100*r[:,~copy].mean():.1f}")

    a, b = [], []                                             # merge duplicate groups and patients
    for key in (inv.astype(str), pid):
        first = {}
        for z, k in enumerate(key):
            if k == "": continue
            if k in first: a.append(first[k]); b.append(z)
            else: first[k] = z
    cl = components(a, b)
    print("\n4.6 Table 7: accuracy / referred (%)")
    for split in COL:
        te, tr = idx(split, 2), idx(split, 0); tumor = lab[te] != 2; cp = np.isin(inv[te], inv[tr]); lk = np.isin(cl[te], cl[tr])
        G = {"copy": tumor & cp, "patient only": tumor & lk & ~cp, "no link": tumor & ~lk}; print(" ", split, {k: int(g.sum()) for k, g in G.items()})
        for m, name in MODELS.items():
            x = measures(split, m); P, N = G["patient only"], G["no link"]
            print(f"    {name:15s}", " | ".join(f"{k} {100*x[0][:,g].mean():.1f} / {100*x[2][:,g].mean():.1f}" for k, g in G.items() if g.any()),
                  f"| difference {100*(x[0][:,P].mean()-x[0][:,N].mean()):.1f} ({ci(boot(x[0][:,P],cl[te][P])-boot(x[0][:,N],cl[te][N]))})")
