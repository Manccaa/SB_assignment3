"""
Naloga 3 - Korak 2: Detekcija obrazov z Viola-Jones + IoU
  2a) grid search parametrov na TRAIN delu
  2b) vrednotenje najboljših parametrov na TEST delu
  2c) popravek okvirjev (naučen na TRAIN) in ponovno vrednotenje na TEST
Rezultati se shranijo v mapo results/.
"""
import os
import json
import itertools
import time

import cv2
import numpy as np
import pandas as pd

# ---------------- NASTAVITVE ----------------
CSV_PATH = "data/CelebA-HQ-small.csv"
IMG_DIR = "data/images"
OUT_DIR = "results"
SCALE = 0.5   # slike pomanjšamo na 512x512, da je iskanje ~4x hitrejše

# mreža parametrov, ki jih preizkusimo
SCALE_FACTORS = [1.05, 1.1, 1.2, 1.3]
MIN_NEIGHBORS = [3, 5, 7, 10]
MIN_SIZES = [100, 200, 300]          # v pikslih ORIGINALNE slike (1024x1024)

os.makedirs(OUT_DIR, exist_ok=True)
cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
if cascade.empty():
    raise RuntimeError("Haar kaskade ni mogoče naložiti. Namesti OpenCV 4: pip install \"opencv-python<5\"")


# ---------------- POMOŽNE FUNKCIJE ----------------
def iou(a, b):
    """a, b = (x, y, w, h). Vrne Intersection over Union."""
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def load_data():
    """Prebere CSV in za vsako sliko vrne glavni (največji) anotiran okvir."""
    df = pd.read_csv(CSV_PATH)
    df["area"] = df["width"] * df["height"]
    main = df.sort_values("area", ascending=False).drop_duplicates("idx")
    return main.sort_values("idx").reset_index(drop=True)


def load_gray(idx):
    """Naloži sliko kot sivinsko in jo pomanjša za faktor SCALE."""
    img = cv2.imread(os.path.join(IMG_DIR, f"{idx}.jpg"), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Ne najdem slike {idx}.jpg v {IMG_DIR}")
    img = cv2.equalizeHist(img)
    return cv2.resize(img, None, fx=SCALE, fy=SCALE)


def detect(gray_small, sf, mn, ms):
    """Viola-Jones; vrne NAJVEČJI najden okvir v koordinatah originalne slike ali None."""
    m = int(ms * SCALE)
    dets = cascade.detectMultiScale(gray_small, scaleFactor=sf, minNeighbors=mn, minSize=(m, m))
    if len(dets) == 0:
        return None
    x, y, w, h = max(dets, key=lambda d: d[2] * d[3])
    return tuple(int(v / SCALE) for v in (x, y, w, h))


def metrics(ious):
    ious = np.array(ious)
    return {
        "mean_IoU": float(ious.mean()),                       # zgrešene štejejo kot 0
        "mean_IoU_detected": float(ious[ious > 0].mean()) if (ious > 0).any() else 0.0,
        "IoU>0.5": float((ious > 0.5).mean()),
        "missed": int((ious == 0).sum()),
        "n": int(len(ious)),
    }


def apply_correction(det, corr):
    """Popravi VJ okvir z naučenim zamikom in razmerjem velikosti."""
    x, y, w, h = det
    return (x + corr["dx"] * w, y + corr["dy"] * h, w * corr["sw"], h * corr["sh"])


# ---------------- GLAVNI DEL ----------------
if __name__ == "__main__":
    data = load_data()
    train = data[data["split"] == "train"].reset_index(drop=True)
    test = data[data["split"] == "test"].reset_index(drop=True)
    gt = lambda r: (r.x_1, r.y_1, r.width, r.height)

    print("Nalagam slike ...")
    train_imgs = [load_gray(i) for i in train["idx"]]
    test_imgs = [load_gray(i) for i in test["idx"]]

    # ---- 2a) GRID SEARCH na TRAIN ----
    combos = list(itertools.product(SCALE_FACTORS, MIN_NEIGHBORS, MIN_SIZES))
    print(f"Preizkušam {len(combos)} kombinacij na {len(train)} train slikah ...")
    rows = []
    t0 = time.time()
    for k, (sf, mn, ms) in enumerate(combos, 1):
        ious = []
        for img, (_, r) in zip(train_imgs, train.iterrows()):
            d = detect(img, sf, mn, ms)
            ious.append(iou(d, gt(r)) if d else 0.0)
        m = metrics(ious)
        rows.append({"scaleFactor": sf, "minNeighbors": mn, "minSize": ms, **m})
        print(f"[{k}/{len(combos)}] sf={sf} mn={mn} ms={ms} -> "
              f"meanIoU={m['mean_IoU']:.3f}, missed={m['missed']}  ({time.time()-t0:.0f}s)")

    grid = pd.DataFrame(rows).sort_values("mean_IoU", ascending=False)
    grid.to_csv(os.path.join(OUT_DIR, "vj_grid_search_train.csv"), index=False)
    best = grid.iloc[0]
    best_params = {"scaleFactor": float(best.scaleFactor),
                   "minNeighbors": int(best.minNeighbors),
                   "minSize": int(best.minSize)}
    print("\nNAJBOLJŠI PARAMETRI (train):", best_params)
    print(grid.head(5).to_string(index=False))

    # ---- 2c) Naučimo popravek okvirja na TRAIN ----
    rel = []
    for img, (_, r) in zip(train_imgs, train.iterrows()):
        d = detect(img, *best_params.values())
        if d and iou(d, gt(r)) > 0.3:          # samo smiselne detekcije
            x, y, w, h = d
            rel.append(((r.x_1 - x) / w, (r.y_1 - y) / h, r.width / w, r.height / h))
    rel = np.median(np.array(rel), axis=0)
    corr = {"dx": float(rel[0]), "dy": float(rel[1]), "sw": float(rel[2]), "sh": float(rel[3])}
    print("\nNaučen popravek okvirja:", {k: round(v, 3) for k, v in corr.items()})

    # ---- 2b) Vrednotenje na TEST (brez in s popravkom) ----
    per_img = []
    for img, (_, r) in zip(test_imgs, test.iterrows()):
        d = detect(img, *best_params.values())
        dc = apply_correction(d, corr) if d else None
        per_img.append({
            "idx": r.idx, "identity": r.identity,
            "det_x": d[0] if d else None, "det_y": d[1] if d else None,
            "det_w": d[2] if d else None, "det_h": d[3] if d else None,
            "IoU": iou(d, gt(r)) if d else 0.0,
            "IoU_corrected": iou(dc, gt(r)) if d else 0.0,
        })
    per_img = pd.DataFrame(per_img)
    per_img.to_csv(os.path.join(OUT_DIR, "vj_detections_test.csv"), index=False)

    res = {"best_params": best_params, "correction": corr,
           "test_raw": metrics(per_img["IoU"]),
           "test_corrected": metrics(per_img["IoU_corrected"])}
    with open(os.path.join(OUT_DIR, "vj_results.json"), "w") as f:
        json.dump(res, f, indent=2)

    print("\n===== REZULTATI NA TEST =====")
    for name in ["test_raw", "test_corrected"]:
        m = res[name]
        print(f"{name:15s}: mean IoU={m['mean_IoU']:.3f} | IoU(samo najdeni)={m['mean_IoU_detected']:.3f}"
              f" | IoU>0.5={m['IoU>0.5']*100:.1f}% | zgrešene={m['missed']}/{m['n']}")

    # ---- Histogram IoU za poročilo ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(5, 3))
    bins = np.linspace(0, 1, 21)
    plt.hist(per_img["IoU"], bins=bins, alpha=0.6, label="Viola-Jones")
    plt.hist(per_img["IoU_corrected"], bins=bins, alpha=0.6, label="VJ + popravek")
    plt.xlabel("IoU"); plt.ylabel("Število slik"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "iou_histogram.pdf"))

    # ---- Vizualni primeri: zelena = anotacija, rdeča = VJ, modra = VJ + popravek ----
    for _, r in per_img.sort_values("IoU").iloc[[0, len(per_img)//2, -1]].iterrows():
        idx = int(r.idx)
        img = cv2.imread(os.path.join(IMG_DIR, f"{idx}.jpg"))
        g = test[test["idx"] == idx].iloc[0]
        cv2.rectangle(img, (int(g.x_1), int(g.y_1)), (int(g.x_1+g.width), int(g.y_1+g.height)), (0, 255, 0), 5)
        if not np.isnan(r.det_x):
            d = (r.det_x, r.det_y, r.det_w, r.det_h)
            dc = apply_correction(d, corr)
            for (x, y, w, h), col in [(d, (0, 0, 255)), (dc, (255, 0, 0))]:
                cv2.rectangle(img, (int(x), int(y)), (int(x+w), int(y+h)), col, 5)
        cv2.imwrite(os.path.join(OUT_DIR, f"vj_primer_{idx}_IoU{r.IoU:.2f}.jpg"), img)

    print("\nVse shranjeno v mapo results/. Konec.")
