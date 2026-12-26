# ===== FIGURE 2 ni qayta chizish. Kaggle'da yangi katakka qo'ying. GPU kerak emas. =====
# Add Input orqali ikkala dataset ulangan bo'lsin: Brain Tumor MRI Dataset (Nickparvar) va BDNeuro-MRI
import os, glob, cv2, matplotlib.pyplot as plt
IN = os.environ.get("KAGGLE_IN", "/kaggle/input"); W = os.environ.get("WORK", "/kaggle/working")
PAIRS = [  # yuqori rasm, pastdagi o'quv rasmi, burchak
    ("train/glioma/glioma_train_01364.jpg", "Training/glioma/Tr-gl_1209.jpg", 180),
    ("val/glioma/glioma_val_00153.jpg", "Training/glioma/Tr-gl_399.jpg", 180),
    ("train/glioma/glioma_train_00352.jpg", "Training/glioma/Tr-gl_1198.jpg", 0),
    ("val/meningioma/meningioma_val_00151.jpg", "Training/meningioma/Tr-me_1240.jpg", 180),
    ("val/glioma/glioma_val_00253.jpg", "Testing/glioma/Te-gl_222.jpg", 0),
    ("Training/notumor/Tr-no_715.jpg", "Testing/notumor/Te-no_276.jpg", 0),
    ("Testing/pituitary/Te-pi_257.jpg", "Training/pituitary/Tr-pi_135.jpg", 0),
    ("Training/pituitary/Tr-pi_576.jpg", "Training/pituitary/Tr-pi_944.jpg", 0),
    ("Training/glioma/Tr-gl_179.jpg", "Training/glioma/Tr-gl_169.jpg", 0),
    ("Training/pituitary/Tr-pi_273.jpg", "Training/pituitary/Tr-pi_403.jpg", 0)]

def load(f):
    p = [q for q in glob.glob(f"{IN}/**/{os.path.basename(f)}", recursive=True) if q.replace("\\", "/").endswith("/" + f)]
    assert p, "Topilmadi: " + f + " (dataset Add Input orqali ulanganmi?)"
    return cv2.resize(cv2.imread(p[0], cv2.IMREAD_GRAYSCALE), (512, 512), interpolation=cv2.INTER_AREA)

fig, ax = plt.subplots(2, len(PAIRS), figsize=(20, 4.3))
for c, (a, b, ang) in enumerate(PAIRS):
    for r, f in enumerate((a, b)):
        ax[r, c].imshow(load(f), cmap="gray"); ax[r, c].axis("off")
    ax[0, c].set_title(f"{ang}° flip", fontsize=13)
plt.tight_layout(); plt.savefig(f"{W}/Figure_2.png", dpi=300, facecolor="white"); plt.show()
print("Tayyor:", f"{W}/Figure_2.png")
