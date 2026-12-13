"""
Naloga 3 - Koraka 3 in 4: značilke (LBP, HOG, Dense SIFT) + prepoznavanje (CMC, Rank-1, Rank-5)

Protokol:
  - Osebe v TRAIN in TEST so RAZLIČNE, zato:
      * TRAIN uporabimo samo za izbiro parametrov značilk,
      * TEST vrednotimo "vsak z vsakim" (leave-one-out): vsaka test slika je poizvedba,
        galerija so vse OSTALE test slike.
  - Trije načini izreza:
      * whole    = cela slika                          (eksperiment II)
      * vj       = izrez z Viola-Jones (+ popravek)    (eksperiment III, cel pipeline)
      * gt       = izrez z anotiranim okvirjem         (referenca: "idealna" detekcija)

Potrebuje rezultate iz detection.py (results/vj_results.json).
"""
import os
import json
import time

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from skimage.feature import local_binary_pattern, hog
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- NASTAVITVE ----------------
CSV_PATH = "data/CelebA-HQ-small.csv"
IMG_DIR = "data/images"
OUT_DIR = "results"
SIZE = 128            # vsak izrez pomanjšamo na SIZE x SIZE
MAX_RANK = 20         # do katerega ranga rišemo CMC

# parametri, ki jih preizkusimo na TRAIN (izbere se najboljši po Rank-1)
LBP_GRID = [{"P": 8, "R": 1, "grid": 4}, {"P": 8, "R": 1, "grid": 8},
            {"P": 8, "R": 2, "grid": 8}, {"P": 16, "R": 2, "grid": 8}]
HOG_GRID = [{"ppc": 8}, {"ppc": 16}, {"ppc": 32}]
SIFT_GRID = [{"step": 16}, {"step": 32}]

os.makedirs(OUT_DIR, exist_ok=True)
sift = cv2.SIFT_create()


# ---------------- ZNAČILKE ----------------
def lbp_feat(img, P, R, grid):
    """LBP histogrami po celicah mreže grid x grid, zlepljeni v en vektor."""
    lbp = local_binary_pattern(img, P, R, method="uniform")
    n_bins = P + 2
    h, w = img.shape
    feats = []
    for i in range(grid):
        for j in range(grid):
            cell = lbp[i * h // grid:(i + 1) * h // grid, j * w // grid:(j + 1) * w // grid]
            hist, _ = np.histogram(cell, bins=n_bins, range=(0, n_bins))
            feats.append(hist / (hist.sum() + 1e-9))
    return np.concatenate(feats)


def hog_feat(img, ppc):
    return hog(img, orientations=9, pixels_per_cell=(ppc, ppc),
               cells_per_block=(2, 2), block_norm="L2-Hys")


def dsift_feat(img, step):
    """Dense SIFT: deskriptorji na fiksni mreži točk (brez detektorja točk)."""
    kps = [cv2.KeyPoint(float(x), float(y), float(step))
           for y in range(step // 2, img.shape[0], step)
           for x in range(step // 2, img.shape[1], step)]
    _, desc = sift.compute(img, kps)
    return desc.flatten().astype(np.float32)


METHODS = {
    "LBP":        {"fn": lbp_feat,   "grid": LBP_GRID,  "metric": "chi2"},
    "HOG":        {"fn": hog_feat,   "grid": HOG_GRID,  "metric": "cosine"},
    "Dense SIFT": {"fn": dsift_feat, "grid": SIFT_GRID, "metric": "cosine"},
}


# ---------------- RAZDALJE IN CMC ----------------
def chi2_dist(X):
    """Chi-kvadrat razdalja med vsemi pari vrstic (primerna za histograme, npr. LBP)."""
    D = np.zeros((len(X), len(X)), dtype=np.float32)
    for i in range(len(X)):
        num = (X - X[i]) ** 2
        den = X + X[i] + 1e-10
        D[i] = 0.5 * (num / den).sum(axis=1)
    return D


def distance_matrix(F, metric):
    return chi2_dist(F) if metric == "chi2" else cdist(F, F, metric=metric)


def cmc_leave_one_out(D, ids, max_rank=MAX_RANK):
    """
    Za vsako sliko i: razvrsti vse OSTALE slike po razdalji, iz tega naredi seznam
    identitet (vsaka samo enkrat, po vrsti prvega pojava) in poišči mesto prave identitete.
    """
    ranks = []
    for i in range(len(ids)):
        order = np.argsort(D[i])
        order = order[order != i]                    # izpustimo samo sebe
        ranked_ids = ids[order]
        _, first = np.unique(ranked_ids, return_index=True)
        unique_ranked = ranked_ids[np.sort(first)]
        ranks.append(np.where(unique_ranked == ids[i])[0][0] + 1)
    ranks = np.array(ranks)
    return np.array([(ranks <= k).mean() for k in range(1, max_rank + 1)])


# ---------------- PRIPRAVA SLIK ----------------
def crop_and_prepare(gray, box):
    """Izreže okvir (x, y, w, h), ga omeji na sliko, pomanjša in izenači histogram."""
    if box is not None:
        x, y, w, h = [int(round(v)) for v in box]
        H, W = gray.shape
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + w), min(H, y + h)
        gray = gray[y0:y1, x0:x1]
    img = cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(img)


def build_crops(data, vj_boxes=None):
    """Vrne slovar {'whole': [...], 'gt': [...], 'vj': [...]} pripravljenih slik."""
    crops = {"whole": [], "gt": []}
    if vj_boxes is not None:
        crops["vj"] = []
    n_fallback = 0
    for _, r in data.iterrows():
        idx = int(r.idx)
        gray = cv2.imread(os.path.join(IMG_DIR, f"{idx}.jpg"), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(f"Ne najdem {idx}.jpg")
        crops["whole"].append(crop_and_prepare(gray, None))
        crops["gt"].append(crop_and_prepare(gray, (r.x_1, r.y_1, r.width, r.height)))
        if vj_boxes is not None:
            box = vj_boxes.get(idx)
            if box is None:
                n_fallback += 1          # VJ ni našel obraza -> uporabimo celo sliko
            crops["vj"].append(crop_and_prepare(gray, box))
    return crops, n_fallback


def extract(images, method, params):
    fn = METHODS[method]["fn"]
    return np.array([fn(img, **params) for img in images], dtype=np.float32)


# ---------------- GLAVNI DEL ----------------
if __name__ == "__main__":
    t0 = time.time()

    # podatki: za vsako sliko glavni (največji) anotiran okvir
    df = pd.read_csv(CSV_PATH)
    df["area"] = df["width"] * df["height"]
    data = df.sort_values("area", ascending=False).drop_duplicates("idx").sort_values("idx")
    train = data[data["split"] == "train"].reset_index(drop=True)
    test = data[data["split"] == "test"].reset_index(drop=True)

    # VJ okvirji za test (iz detection.py) + popravek
    with open(os.path.join(OUT_DIR, "vj_results.json")) as f:
        vj = json.load(f)
    corr = vj["correction"]
    det = pd.read_csv(os.path.join(OUT_DIR, "vj_detections_test.csv"))
    vj_boxes = {}
    for _, r in det.iterrows():
        if pd.isna(r.det_x):
            vj_boxes[int(r.idx)] = None
        else:
            x, y, w, h = r.det_x, r.det_y, r.det_w, r.det_h
            vj_boxes[int(r.idx)] = (x + corr["dx"] * w, y + corr["dy"] * h,
                                    w * corr["sw"], h * corr["sh"])

    print("Pripravljam izreze ...")
    train_crops, _ = build_crops(train)
    test_crops, n_fallback = build_crops(test, vj_boxes)
    train_ids, test_ids = train["identity"].values, test["identity"].values
    print(f"  VJ ni našel obraza na {n_fallback} test slikah -> zanje uporabljena cela slika.")

    # shranimo nekaj primerov izrezov (za poročilo / preverjanje)
    ex = np.hstack([np.vstack([test_crops[m][i] for m in ["whole", "gt", "vj"]]) for i in range(5)])
    cv2.imwrite(os.path.join(OUT_DIR, "primeri_izrezov.jpg"), ex)

    # ---- 1) Izbira parametrov na TRAIN (GT izrezi, leave-one-out) ----
    print("\n=== Izbira parametrov na TRAIN ===")
    best = {}
    tune_rows = []
    for method, cfg in METHODS.items():
        best_r1 = -1
        for params in cfg["grid"]:
            F = extract(train_crops["gt"], method, params)
            curve = cmc_leave_one_out(distance_matrix(F, cfg["metric"]), train_ids)
            tune_rows.append({"method": method, "params": str(params), "dim": F.shape[1],
                              "Rank-1": curve[0], "Rank-5": curve[4]})
            print(f"  {method:10s} {str(params):35s} dim={F.shape[1]:6d}  "
                  f"Rank-1={curve[0]*100:5.1f}%  Rank-5={curve[4]*100:5.1f}%")
            if curve[0] > best_r1:
                best_r1, best[method] = curve[0], params
    pd.DataFrame(tune_rows).to_csv(os.path.join(OUT_DIR, "recognition_tuning_train.csv"), index=False)
    print("Izbrani parametri:", best)

    # ---- 2) Vrednotenje na TEST ----
    print("\n=== Vrednotenje na TEST ===")
    experiments = {"whole": "Exp. II: whole images",
                   "vj": "Exp. III: Viola-Jones pipeline",
                   "gt": "Reference: ground-truth crops"}
    results, curves = [], {}
    for mode, title in experiments.items():
        for method, cfg in METHODS.items():
            F = extract(test_crops[mode], method, best[method])
            curve = cmc_leave_one_out(distance_matrix(F, cfg["metric"]), test_ids)
            curves[(mode, method)] = curve
            results.append({"experiment": title, "method": method,
                            "Rank-1 [%]": round(curve[0] * 100, 1),
                            "Rank-5 [%]": round(curve[4] * 100, 1)})
            print(f"  {title:32s} {method:10s} Rank-1={curve[0]*100:5.1f}%  Rank-5={curve[4]*100:5.1f}%")

    res_df = pd.DataFrame(results)
    res_df.to_csv(os.path.join(OUT_DIR, "recognition_results_test.csv"), index=False)

    # ---- 3) CMC grafi ----
    ranks = np.arange(1, MAX_RANK + 1)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, (mode, title) in zip(axes, experiments.items()):
        for method in METHODS:
            ax.plot(ranks, curves[(mode, method)] * 100, marker="o", markersize=3, label=method)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Rank")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Recognition rate [%]")
    axes[0].legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "cmc_curves.pdf"))
    plt.savefig(os.path.join(OUT_DIR, "cmc_curves.png"), dpi=150)

    print("\nTABELA ZA POROČILO:")
    print(res_df.to_string(index=False))
    print(f"\nKonec ({time.time()-t0:.0f}s). Rezultati v mapi results/.")
