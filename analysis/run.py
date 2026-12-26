"""Brain MRI: guruhlangan split, 5 seed, ablation, kalibrlash va selektiv triaj.
Rejimlar: prep | classical | smoke | train | worker | report"""
import os, sys, json, time, glob, hashlib, subprocess, warnings
import numpy as np
warnings.filterwarnings("ignore")

# ---------------- SOZLAMALAR ----------------
DATA = os.environ.get("DATA", "/kaggle/input/datasets/masoudnickparvar/brain-tumor-mri-dataset")
OUT = os.environ.get("OUT", "/kaggle/working/results")
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
SEEDS = [1, 2, 3, 4, 5]
MAIN = ["resnet50", "vit_base", "hybrid"]
ABLATION = ["cnn_only", "tr_only"]          # gibridning bitta tarmog'i olib tashlangan
RANDOM_SEEDS = [1, 2, 3]                    # leakage ta'siri: eski usuldagi tasodifiy split
EPOCHS = int(os.environ.get("EPOCHS", 12))
BS, WD, LS = int(os.environ.get("BS", 32)), 1e-2, 0.05
LR = dict(resnet50=1.5e-4, vit_base=5e-5, hybrid=1.5e-4, cnn_only=1.5e-4, tr_only=1.5e-4)
MAX_HOURS = float(os.environ.get("MAX_HOURS", 10.0))   # shundan keyin yangi trening boshlanmaydi
PRETRAINED = os.environ.get("PRETRAINED", "1") == "1"
SMOKE = os.environ.get("SMOKE", "0") == "1"
RUNS = os.path.join(OUT, "smoke_runs" if SMOKE else "runs")
IMG = 224


def load():
    d = np.load(f"{OUT}/data.npz")
    return np.load(f"{OUT}/images.npy"), d["y"], d["group"], {"group": d["split_group"], "random": d["split_random"]}


# ---------------- 1. TAYYORLASH ----------------
def phash(g):
    import cv2
    d = cv2.dct(cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8].ravel()
    return d > np.median(d[1:])


def prep():
    import cv2, pandas as pd
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from sklearn.model_selection import StratifiedGroupKFold, train_test_split
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(OUT, exist_ok=True)
    root = DATA
    if not os.path.isdir(root):
        hits = glob.glob("/kaggle/input/**/Training", recursive=True)
        if not hits: sys.exit(f"Dataset topilmadi: {DATA}")
        root = os.path.dirname(hits[0])
    files = sorted(f for f in glob.glob(root + "/**/*", recursive=True)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")) and os.path.basename(os.path.dirname(f)).lower() in CLASSES)
    print("Dataset:", root, "| fayllar:", len(files))
    if not files: sys.exit("Sinf papkalari topilmadi (glioma, meningioma, notumor, pituitary)")
    seen, keep, ndup, conflict, bad = {}, [], 0, 0, 0
    for f in files:
        h = hashlib.md5(open(f, "rb").read()).hexdigest()
        c = CLASSES.index(os.path.basename(os.path.dirname(f)).lower())
        if h in seen:
            ndup += 1; conflict += seen[h] != c; continue
        g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if g is None: bad += 1; continue
        seen[h] = c; keep.append((f, c, cv2.resize(g, (IMG, IMG), interpolation=cv2.INTER_AREA)))
    X = np.stack([k[2] for k in keep]); y = np.array([k[1] for k in keep]); n = len(y)
    print(f"MD5: {ndup} dublikat olib tashlandi, sinf ziddiyati {conflict}, o'qilmagan {bad}, qoldi {n}")

    # deyarli bir xil rasmlar: pHash (64 bit) VA piksel korrelyatsiyasi (NCC, 64x64)
    P = np.stack([phash(g) for g in X]).astype(np.float32)
    T = np.stack([cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).ravel() for g in X]).astype(np.float32)
    T -= T.mean(1, keepdims=True); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-6
    I, J, S = [], [], []
    for a in range(0, n, 1000):
        ham = P[a:a+1000] @ (1 - P).T + (1 - P[a:a+1000]) @ P.T
        ncc = T[a:a+1000] @ T.T
        i, j = np.where((ham <= 10) & (ncc >= 0.90)); m = i + a < j
        I.append(i[m] + a); J.append(j[m]); S.append(ncc[i[m], j[m]])
    I, J, S = map(np.concatenate, (I, J, S))
    # zanjirlanib ketmasligi uchun: eng katta guruh 2% dan oshmaydigan birinchi (eng qat'iy guruhlaydigan) chegara
    table, chosen = [], None
    for t in (0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99):
        m = S >= t
        k, lab = connected_components(coo_matrix((np.ones(m.sum()), (I[m], J[m])), shape=(n, n)), directed=False)
        sz = np.bincount(lab)
        table.append(dict(ncc=t, juftlar=int(m.sum()), guruhlar=k, yakka_emas_rasm=int(sz[sz > 1].sum()), eng_katta=int(sz.max())))
        if chosen is None and sz.max() <= max(0.02 * n, 10): chosen = (t, lab)
    if chosen is None: chosen = (0.99, lab)
    t, group = chosen
    print(pd.DataFrame(table).to_string(index=False)); print("Tanlangan NCC chegarasi:", t)
    pd.DataFrame(table).to_csv(f"{OUT}/neardup_thresholds.csv", index=False)
    mixed = sum(len(set(y[group == g])) > 1 for g in np.where(np.bincount(group) > 1)[0])
    print("Turli sinfli rasmlar aralashgan guruhlar:", mixed)
    m = np.where(S >= t)[0]; m = m[np.argsort(S[m])][:8]
    if len(m):
        fig, ax = plt.subplots(2, len(m), figsize=(2 * len(m), 4.4), squeeze=False)
        for c, e in enumerate(m):
            for r, k in enumerate((I[e], J[e])):
                ax[r, c].imshow(X[k], cmap="gray"); ax[r, c].axis("off")
            ax[0, c].set_title(f"NCC={S[e]:.3f}", fontsize=9)
        fig.tight_layout(); fig.savefig(f"{OUT}/fig_neardup_pairs.png", dpi=150)

    sg = np.zeros(n, int)                         # 0 train, 1 val, 2 test  (70/15/15)
    for f, (_, idx) in enumerate(StratifiedGroupKFold(20, shuffle=True, random_state=42).split(X, y, group)):
        sg[idx] = 2 if f < 3 else 1 if f < 6 else 0
    sr = np.zeros(n, int)
    a, b = train_test_split(np.arange(n), test_size=0.30, stratify=y, random_state=42)
    v, te = train_test_split(b, test_size=0.5, stratify=y[b], random_state=42); sr[v] = 1; sr[te] = 2
    for k in (1, 2): assert not set(group[sg == 0]) & set(group[sg == k])
    assert not set(group[sg == 1]) & set(group[sg == 2])
    leak = np.isin(group[sr == 2], group[sr == 0]).mean()
    print(f"Tasodifiy splitda trainda deyarli nusxasi bor test rasmlari: {leak:.1%} (guruhli splitda 0%)")
    rows = [dict(split=s, qism=q, jami=int((v == i).sum()), **{c: int(((v == i) & (y == k)).sum()) for k, c in enumerate(CLASSES)})
            for s, v in (("group", sg), ("random", sr)) for i, q in enumerate(("train", "val", "test"))]
    print(pd.DataFrame(rows).to_string(index=False)); pd.DataFrame(rows).to_csv(f"{OUT}/split_sizes.csv", index=False)
    np.save(f"{OUT}/images.npy", X)
    np.savez(f"{OUT}/data.npz", y=y, group=group, split_group=sg, split_random=sr)
    pd.DataFrame(dict(file=[os.path.relpath(k[0], root) for k in keep], label=y, group=group, split_group=sg, split_random=sr)).to_csv(f"{OUT}/split_manifest.csv", index=False)
    json.dump(dict(raw=len(files), md5_removed=ndup, unique=n, ncc=t, groups=int(group.max() + 1), leak_random=float(leak), mixed_groups=int(mixed)), open(f"{OUT}/prep.json", "w"), indent=1)


# ---------------- 2. KLASSIK MODELLAR ----------------
def feats(g):
    from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
    f = g / 255.0; mu, sd = f.mean(), f.std(); q = np.percentile(f, [10, 50, 90])
    v = [mu, sd, q[1], q[2] - q[0], (((f - mu) / (sd + 1e-8)) ** 3).mean()]
    G = graycomatrix((g // 4).astype(np.uint8), [1, 3], [0, np.pi/4, np.pi/2, 3*np.pi/4], 64, symmetric=True, normed=True)
    for p in ("contrast", "homogeneity", "energy", "correlation"):
        a = graycoprops(G, p); v += [a.mean(), a.std()]
    v += list(np.histogram(local_binary_pattern(g, 8, 1, "uniform"), bins=10, range=(0, 10), density=True)[0])
    s = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(f)))); yy, xx = np.indices(s.shape)
    r = np.hypot(yy - IMG // 2, xx - IMG // 2); e = np.linspace(0, IMG // 2, 7)
    return v + [s[(r >= e[k]) & (r < e[k + 1])].mean() for k in range(6)]


def classical():
    from joblib import Parallel, delayed
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.calibration import CalibratedClassifierCV
    import lightgbm as lgb
    X, y, _, sp = load(); os.makedirs(RUNS, exist_ok=True)
    F = np.array(Parallel(n_jobs=-1)(delayed(feats)(g) for g in X))
    for name, s in sp.items():
        tr, va, te = (s == 0), (s == 1), (s == 2)
        sc = StandardScaler().fit(F[tr]); Z = sc.transform(F)
        svm = CalibratedClassifierCV(SVC(C=10.0), method="sigmoid", ensemble=False).fit(Z[tr], y[tr])
        pv, pt = svm.predict_proba(Z[va]), svm.predict_proba(Z[te])
        for seed in (SEEDS if name == "group" else RANDOM_SEEDS):
            m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, random_state=seed, subsample=0.9,
                                   subsample_freq=1, colsample_bytree=0.9, verbose=-1)
            m.fit(Z[tr], y[tr], eval_set=[(Z[va], y[va])], callbacks=[lgb.early_stopping(30, verbose=False)])
            lv, lt = m.predict_proba(Z[va]), m.predict_proba(Z[te])
            for k, (a, b) in dict(svm=(pv, pt), lgbm=(lv, lt), svm_lgbm=((pv + lv) / 2, (pt + lt) / 2)).items():
                np.savez(f"{RUNS}/{name}__{k}__s{seed}.npz", val=np.log(a + 1e-12), test=np.log(b + 1e-12), yv=y[va], yt=y[te])
                if seed == 1: print(f"{name:7s}{k:9s} test acc = {(b.argmax(1) == y[te]).mean():.4f}")


# ---------------- 3. CHUQUR MODELLAR ----------------
def build(name):
    import torch, timm
    from torch import nn
    if name == "resnet50": return timm.create_model("resnet50", pretrained=PRETRAINED, num_classes=4)
    if name == "vit_base": return timm.create_model("vit_base_patch16_224", pretrained=PRETRAINED, num_classes=4)

    class Hybrid(nn.Module):
        def __init__(s, cnn=True, tr=True, d=256):
            super().__init__()
            s.backbone = timm.create_model("resnet50", pretrained=PRETRAINED, features_only=True, out_indices=[3])
            s.pretrained_cfg = s.backbone.pretrained_cfg if hasattr(s.backbone, "pretrained_cfg") else None
            s.proj, s.cnn, s.tr = nn.Conv2d(1024, d, 1), cnn, tr
            if tr:
                s.pos = nn.Parameter(torch.zeros(1, 196, d)); nn.init.trunc_normal_(s.pos, std=0.02)
                s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 512, 0.2, "gelu", batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
            k = d * (cnn + tr); s.head = nn.Sequential(nn.LayerNorm(k), nn.Dropout(0.2), nn.Linear(k, 4))

        def forward(s, x):
            p = s.proj(s.backbone(x)[0]); v = []
            if s.cnn: v.append(p.mean((2, 3)))
            if s.tr: v.append(s.enc(p.flatten(2).transpose(1, 2) + s.pos).mean(1))
            return s.head(torch.cat(v, 1))
    return Hybrid(cnn=name != "tr_only", tr=name != "cnn_only")


def norm_of(name):
    # har bir modelning o'z oldindan o'qitish normallashtirishi (ViT: 0.5/0.5, ResNet: ImageNet)
    return ((0.5,) * 3, (0.5,) * 3) if name == "vit_base" else ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def train_one(name, split, seed, X, y, s, dev):
    import torch, torch.nn.functional as TF
    from sklearn.metrics import f1_score
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); np.random.seed(seed)
    torch.backends.mha.set_fastpath_enabled(False); torch.backends.cudnn.benchmark = True
    cuda = dev.startswith("cuda")
    mean, std = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in norm_of(name))
    prepx = lambda b: (b.float().div(255).expand(-1, 3, -1, -1) - mean) / std
    ids = [np.where(s == k)[0] for k in range(3)]
    if SMOKE: ids = [np.random.default_rng(0).permutation(i)[:m] for i, m in zip(ids, (96, 64, 64))]
    tr, va, te = (torch.as_tensor(i, device=dev) for i in ids)
    Y = torch.as_tensor(y, device=dev)
    model = build(name).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR[name], weight_decay=WD)
    epochs = 1 if SMOKE else EPOCHS; steps = len(tr) // BS; total = epochs * steps; warm = max(1, min(steps, total // 10))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: (k + 1) / warm if k < warm else 0.5 * (1 + np.cos(np.pi * (k - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    amp = lambda: torch.autocast("cuda" if cuda else "cpu", dtype=torch.float16 if cuda else torch.bfloat16, enabled=cuda)
    sync = lambda: torch.cuda.synchronize() if cuda else None

    def aug(b):                                    # gorizontal flip, ±10° burish, ±5% siljish/masshtab, ±10% yorqinlik/kontrast
        n = len(b); r = lambda a: (torch.rand(n, device=dev) * 2 - 1) * a
        th, sc = r(np.pi / 18), 1 + r(0.05); fl = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
        M = torch.stack([torch.stack([torch.cos(th) * sc * fl, -torch.sin(th) * sc, r(0.1)], 1),
                         torch.stack([torch.sin(th) * sc * fl, torch.cos(th) * sc, r(0.1)], 1)], 1)
        x = TF.grid_sample(b.float(), TF.affine_grid(M, b.shape, align_corners=False), align_corners=False)
        return (x * (1 + r(0.1)).view(-1, 1, 1, 1) + 255 * r(0.1).view(-1, 1, 1, 1)).clamp(0, 255)

    @torch.no_grad()
    def predict(idx, bs=64):
        model.eval(); o = []
        for k in range(0, len(idx), bs):
            with amp(): o.append(model(prepx(X[idx[k:k + bs]])).float())
        return torch.cat(o)

    best, hist, ttrain = (-1, 0), [], 0.0
    for ep in range(epochs):
        model.train(); perm = tr[torch.randperm(len(tr), device=dev)]; sync(); t0 = time.time(); tot = 0.0
        for k in range(steps):
            i = perm[k * BS:(k + 1) * BS]
            with amp(): loss = TF.cross_entropy(model(prepx(aug(X[i]))), Y[i], label_smoothing=LS)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step(); tot += loss.detach()
        sync(); ttrain += time.time() - t0
        lv = predict(va); vl = TF.cross_entropy(lv, Y[va]).item()
        f1 = f1_score(y[ids[1]], lv.argmax(1).cpu().numpy(), average="macro"); hist.append((ep + 1, float(tot) / steps, vl, f1))
        if (f1, -vl) > best or ep == 0: best = (f1, -vl); state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    LV, LT = predict(va).cpu().numpy(), predict(te).cpu().numpy()   # test faqat bir marta, tanlangan model bilan
    model.eval(); x1 = prepx(X[te[:1]]); lat = []
    with torch.no_grad(), amp():
        for k in range(60 if cuda else 3):
            sync(); t0 = time.time(); model(x1); sync(); lat.append(time.time() - t0)
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with torch.no_grad(), FlopCounterMode(display=False) as fc: model(x1)
        gmac = fc.get_total_flops() / 2e9
    except Exception: gmac = float("nan")
    params = sum(p.numel() for p in model.parameters()) / 1e6
    tag = f"{split}__{name}__s{seed}"
    if split == "group" and not SMOKE:
        os.makedirs(f"{OUT}/weights", exist_ok=True)
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in state.items()}, f"{OUT}/weights/{tag}.pt")
    np.savez(f"{RUNS}/tmp_{tag}.npz", val=LV, test=LT, yv=y[ids[1]], yt=y[ids[2]], hist=np.array(hist),
             train_s=ttrain, lat_ms=1000 * np.median(lat), gmac=gmac, params=params)
    os.replace(f"{RUNS}/tmp_{tag}.npz", f"{RUNS}/{tag}.npz")
    return (LV.argmax(1) == y[ids[1]]).mean(), ttrain


def jobs():
    if SMOKE: return [("group", m, 1) for m in MAIN + ABLATION]
    return ([("group", m, s) for s in SEEDS for m in MAIN] + [("group", m, s) for s in SEEDS for m in ABLATION]
            + [("random", m, s) for s in RANDOM_SEEDS for m in MAIN])


def worker():
    import torch
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"; start = float(os.environ["T_START"])
    X, y, _, sp = load(); X = torch.as_tensor(X).unsqueeze(1).to(dev); longest = {}
    for split, name, seed in jobs():
        tag = f"{split}__{name}__s{seed}"
        if os.path.exists(f"{RUNS}/{tag}.npz"): continue
        left = MAX_HOURS * 3600 - (time.time() - start)
        if left < 1.2 * longest.get(name, 0) or left <= 0: print(f"[vaqt] {tag} o'tkazib yuborildi", flush=True); continue
        try: os.close(os.open(f"{RUNS}/{tag}.lock", os.O_CREAT | os.O_EXCL))
        except FileExistsError: continue
        t0 = time.time(); acc, tt = train_one(name, split, seed, X, y, sp[split], dev); longest[name] = time.time() - t0
        print(f"[{(time.time() - start) / 60:6.1f} min] {tag:28s} val acc={acc:.4f}  o'qitish={tt:.0f}s", flush=True)
        if dev != "cpu": torch.cuda.empty_cache()


def train():
    import torch
    n = max(1, torch.cuda.device_count())
    print("GPU soni:", torch.cuda.device_count(), "| ishlar:", len(jobs()))
    if not torch.cuda.is_available(): print("DIQQAT: GPU yo'q! Settings > Accelerator > GPU T4 x2")
    os.makedirs(RUNS, exist_ok=True)
    for f in glob.glob(f"{RUNS}/*.lock") + (glob.glob(f"{RUNS}/*.npz") if SMOKE else []): os.remove(f)
    if PRETRAINED:                                 # vaznlarni bir marta yuklab olish
        import timm
        for m in ("resnet50", "vit_base_patch16_224"): timm.create_model(m, pretrained=True)
    env = dict(os.environ, T_START=str(time.time()))
    ps = [subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "worker"], env=dict(env, CUDA_VISIBLE_DEVICES=str(k))) for k in range(n)]
    codes = [p.wait() for p in ps]
    done = sum(os.path.exists(f"{RUNS}/{a}__{b}__s{c}.npz") for a, b, c in jobs()); print(f"Tugadi: {done}/{len(jobs())}")
    if any(codes): sys.exit(f"Xatolik bilan to'xtadi, kodlar: {codes}")


# ---------------- 4. HISOBOT ----------------
def softmax(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def entropy(p): return -(p * np.log(p + 1e-12)).sum(1) / np.log(p.shape[1])
def nll(p, y): return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
def ece(p, y, b=15):
    c, ok = p.max(1), p.argmax(1) == y; k = np.minimum((c * b).astype(int), b - 1)
    return sum((k == i).mean() * abs(ok[k == i].mean() - c[k == i].mean()) for i in range(b) if (k == i).any())
def aurc(u, ok): e = ~ok[np.argsort(u, kind="stable")]; return (np.cumsum(e) / np.arange(1, len(e) + 1)).mean()


def report():
    import pandas as pd
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from scipy.optimize import minimize_scalar
    from scipy.stats import binomtest
    from sklearn.metrics import f1_score, recall_score, roc_auc_score, confusion_matrix, precision_recall_fscore_support
    _, y, group, sp = load(); R = {}
    for f in sorted(glob.glob(f"{RUNS}/*__*__s*.npz")):
        if os.path.basename(f).startswith("tmp_"): continue
        sname, m, s = os.path.basename(f)[:-4].split("__"); d = dict(np.load(f))
        d["T"] = float(np.exp(minimize_scalar(lambda t: nll(softmax(d["val"] / np.exp(t)), d["yv"]), bounds=(-3, 3), method="bounded").x))
        d["p0"], d["p"], d["pv"] = softmax(d["test"]), softmax(d["test"] / d["T"]), softmax(d["val"] / d["T"])
        d["ok"] = d["p"].argmax(1) == d["yt"]; R[(sname, m, int(s[1:]))] = d
    order = [m for m in ["svm", "lgbm", "svm_lgbm", "resnet50", "vit_base", "hybrid", "cnn_only", "tr_only"] if any(k[1] == m for k in R)]
    get = lambda sname, m: [R[k] for k in sorted(R) if k[:2] == (sname, m)]
    md = [f"# Natijalar\n\n```\n{open(f'{OUT}/prep.json').read()}\n```"]
    def out(title, rows, fn):
        if not rows: return
        df = pd.DataFrame(rows); df.to_csv(f"{OUT}/{fn}.csv", index=False)
        md.append(f"\n## {title}\n\n```\n{df.to_string(index=False)}\n```")
    ms = lambda v, k=4: f"{np.nanmean(v):.{k}f} ± {np.nanstd(v, ddof=1) if len(v) > 1 else 0:.{k}f}"

    def quality(sname):
        rows = []
        for m in order:
            D = get(sname, m)
            if not D: continue
            rows.append(dict(model=m, seeds=len(D), acc=ms([d["ok"].mean() for d in D]), macroF1=ms([f1_score(d["yt"], d["p"].argmax(1), average="macro") for d in D]),
                macroRecall=ms([recall_score(d["yt"], d["p"].argmax(1), average="macro") for d in D]), AUC=ms([roc_auc_score(d["yt"], d["p"] / d["p"].sum(1, keepdims=True), multi_class="ovr") for d in D]),
                xato=f"{np.mean([(~d['ok']).sum() for d in D]):.1f}/{len(D[0]['yt'])}"))
        return rows
    out("1. Asosiy natija: guruhlangan (leakage kamaytirilgan) split", quality("group"), "T1_main_group")
    out("2. Tasodifiy split (leakage ta'sirini ko'rsatish uchun)", quality("random"), "T2_random")

    # 3. Gibrid va boshqalar: guruh bo'yicha bootstrap + McNemar
    gt = group[sp["group"] == 2]; _, gi = np.unique(gt, return_inverse=True); G = gi.max() + 1; rng = np.random.default_rng(0)
    W = rng.multinomial(G, np.ones(G) / G, size=5000).astype(float); nG = np.bincount(gi, minlength=G); rows = []
    for m in order:
        ss = [k[2] for k in R if k[:2] == ("group", m) and ("group", "hybrid", k[2]) in R]
        if m == "hybrid" or not ss: continue
        A = [R[("group", "hybrid", s)]["ok"] for s in ss]; B = [R[("group", m, s)]["ok"] for s in ss]
        if len(A[0]) != len(gi): continue
        d = np.mean([a.astype(float) - b for a, b in zip(A, B)], 0); bs = (W @ np.bincount(gi, d, G)) / (W @ nG)
        pv = []
        for a, b in zip(A, B):
            n1, n2 = int((a & ~b).sum()), int((~a & b).sum()); pv.append(binomtest(n1, n1 + n2).pvalue if n1 + n2 else 1.0)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append(dict(taqqoslash=f"hybrid - {m}", farq_pp=f"{100 * d.mean():+.2f}", CI95_pp=f"[{100 * lo:+.2f}; {100 * hi:+.2f}]",
                         xulosa="farq bor" if lo > 0 or hi < 0 else "farq isbotlanmagan", McNemar_p=" ".join(f"{p:.3f}" for p in pv)))
    out("3. Statistik taqqoslash (guruh bo'yicha bootstrap, 5000)", rows, "T3_stats")

    rows, tri, pc = [], [], []
    for m in order:
        D = get("group", m)
        if not D: continue
        err = [roc_auc_score(~d["ok"], entropy(d["p"])) if 0 < d["ok"].sum() < len(d["ok"]) else np.nan for d in D]
        rows.append(dict(model=m, T=ms([d["T"] for d in D], 2), ECE_oldin=ms([ece(d["p0"], d["yt"]) for d in D]), ECE_keyin=ms([ece(d["p"], d["yt"]) for d in D]),
            NLL=ms([nll(d["p"], d["yt"]) for d in D]), AURC_entropy_x1000=ms([1000 * aurc(entropy(d["p"]), d["ok"]) for d in D], 2),
            AURC_maxprob_x1000=ms([1000 * aurc(-d["p"].max(1), d["ok"]) for d in D], 2), xato_topish_AUROC=ms(err, 3)))
        for q in (0, 5, 10, 15):
            r = []
            for d in D:
                tau = np.inf if q == 0 else np.quantile(entropy(d["pv"]), 1 - q / 100)   # chegara faqat validationda tanlanadi
                k = entropy(d["p"]) <= tau; e = ~d["ok"]; r.append((100 * (~k).mean(), d["ok"][k].mean(), (e & k).sum(), 100 * (e & ~k).sum() / max(1, e.sum())))
            a = np.array(r); tri.append(dict(model=m, maqsad=f"{q}%", testda_korikka=f"{a[:, 0].mean():.1f}%", qolgan_acc=ms(a[:, 1]), qolgan_xato=f"{a[:, 2].mean():.1f}", tutilgan_xato=f"{a[:, 3].mean():.0f}%"))
        pr = np.mean([precision_recall_fscore_support(d["yt"], d["p"].argmax(1), labels=range(4), zero_division=0)[:3] for d in D], 0)
        pc += [dict(model=m, sinf=c, precision=f"{pr[0, k]:.4f}", recall=f"{pr[1, k]:.4f}", F1=f"{pr[2, k]:.4f}") for k, c in enumerate(CLASSES)]
    out("4. Kalibrlash va noaniqlik sifati (AURC kichik = yaxshi)", rows, "T4_calibration")
    out("5. Triaj, chegara validationda tanlangan", tri, "T5_triage")
    out("6. Sinflar bo'yicha (seedlar o'rtachasi)", pc, "T6_per_class")
    out("7. Samaradorlik", [dict(model=m, param_M=f"{float(D[0]['params']):.1f}", GMAC=f"{float(D[0]['gmac']):.2f}", oqitish_s=ms([float(d["train_s"]) for d in D], 0),
        inference_ms=ms([float(d["lat_ms"]) for d in D], 1)) for m in order for D in [get("group", m)] if D and "params" in D[0]], "T7_efficiency")

    deep = [m for m in MAIN if get("group", m)]; col = dict(resnet50="#0072B2", vit_base="#009E73", hybrid="#D55E00"); lab = dict(resnet50="ResNet50", vit_base="ViT-Base", hybrid="CNN-Transformer")
    if deep:
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        for m in deep:
            D = get("group", m); cur = []
            for d in D: e = ~d["ok"][np.argsort(entropy(d["p"]), kind="stable")]; cur.append(np.cumsum(e) / np.arange(1, len(e) + 1))
            c = np.array(cur); x = np.arange(1, c.shape[1] + 1) / c.shape[1]; k = x >= 0.5
            ax[0].plot(x[k], 100 * c.mean(0)[k], color=col[m], label=lab[m]); ax[0].fill_between(x[k], 100 * c.min(0)[k], 100 * c.max(0)[k], color=col[m], alpha=0.15)
            p = np.concatenate([d["p"] for d in D]); ok = np.concatenate([d["ok"] for d in D]); cf = p.max(1); b = np.minimum((cf * 10).astype(int), 9); u = [i for i in range(10) if (b == i).sum() >= 10]
            ax[1].plot([cf[b == i].mean() for i in u], [ok[b == i].mean() for i in u], "o-", color=col[m], label=lab[m])
        ax[0].set(xlabel="Coverage", ylabel="Selective risk (%)", title="(a) Risk-coverage"); ax[1].plot([0.25, 1], [0.25, 1], "k--", lw=1)
        ax[1].set(xlabel="Confidence", ylabel="Accuracy", title="(b) Reliability after temperature scaling"); [a.legend(frameon=False) for a in ax]
        fig.tight_layout(); fig.savefig(f"{OUT}/fig_risk_coverage_reliability.png", dpi=300)
        fig, ax = plt.subplots(1, len(deep), figsize=(4.4 * len(deep), 4.2), squeeze=False)
        for a, m in zip(ax[0], deep):
            C = np.mean([confusion_matrix(d["yt"], d["p"].argmax(1), labels=range(4)) for d in get("group", m)], 0); a.imshow(C / C.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            for i in range(4):
                for j in range(4): a.text(j, i, f"{C[i, j]:.1f}", ha="center", va="center", color="white" if i == j else "black")
            a.set_xticks(range(4), CLASSES, rotation=30); a.set_yticks(range(4), CLASSES); a.set(title=lab[m], xlabel="Predicted", ylabel="True")
        fig.tight_layout(); fig.savefig(f"{OUT}/fig_confusion.png", dpi=300)
    open(f"{OUT}/SUMMARY.md", "w").write("\n".join(md)); print("\n".join(md))
    import zipfile
    with zipfile.ZipFile(os.path.join(os.path.dirname(OUT), "natijalar.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for f in glob.glob(f"{OUT}/*.csv") + glob.glob(f"{OUT}/*.png") + glob.glob(f"{OUT}/*.md") + glob.glob(f"{OUT}/*.json") + glob.glob(f"{RUNS}/*.npz"): z.write(f, os.path.relpath(f, OUT))
    print("\nTayyor: natijalar.zip")


def smoke():
    os.environ["SMOKE"] = "1"; sys.exit(subprocess.call([sys.executable, "-u", os.path.abspath(__file__), "train"]))


if __name__ == "__main__":
    dict(prep=prep, classical=classical, smoke=smoke, train=train, worker=worker, report=report)[sys.argv[1]]()
