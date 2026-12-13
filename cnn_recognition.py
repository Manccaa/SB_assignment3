"""
Naloga 3 - Korak 5: CNN (FaceNet, predtreniran na VGGFace2) kot četrta metoda
+ končni grafi in tabela za poročilo (vse 4 metode).

Potrebuje: recognition.py (v isti mapi) in rezultate v results/ iz detection.py in recognition.py.
Rezultati:
  results/final_results_test.csv   -> tabela Rank-1 / Rank-5 za vse 4 metode
  figs/cmc_curves_all.pdf          -> CMC krivulje (za poročilo)
  figs/iou_histogram.pdf           -> histogram IoU z angleškimi oznakami (za poročilo)
"""
import os
import ast
import json
import time

import cv2
import numpy as np
import pandas as pd
import torch
from facenet_pytorch import InceptionResnetV1
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import recognition as rec   # ponovno uporabimo funkcije iz recognition.py

OUT_DIR = rec.OUT_DIR
FIG_DIR = "figs"
CNN_SIZE = 160              # FaceNet pričakuje 160x160 barvno sliko
os.makedirs(FIG_DIR, exist_ok=True)


# ---------------- CNN ----------------
def crop_rgb(img_bgr, box):
    """Izrez v BARVAH (CNN uporablja barvo), omejen na sliko, pomanjšan na 160x160."""
    if box is not None:
        x, y, w, h = [int(round(v)) for v in box]
        H, W = img_bgr.shape[:2]
        img_bgr = img_bgr[max(0, y):min(H, y + h), max(0, x):min(W, x + w)]
    img = cv2.resize(img_bgr, (CNN_SIZE, CNN_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


@torch.no_grad()
def cnn_embeddings(model, images, batch=32):
    """Vrne 512-dim vektor (embedding) za vsako sliko."""
    out = []
    for i in range(0, len(images), batch):
        x = np.stack(images[i:i + batch]).astype(np.float32)
        x = (x - 127.5) / 128.0                          # standardizacija, kot pri učenju FaceNet
        x = torch.from_numpy(x).permute(0, 3, 1, 2)      # (N, H, W, C) -> (N, C, H, W)
        out.append(model(x).numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    t0 = time.time()

    # ---- podatki (enako kot v recognition.py) ----
    df = pd.read_csv(rec.CSV_PATH)
    df["area"] = df["width"] * df["height"]
    data = df.sort_values("area", ascending=False).drop_duplicates("idx").sort_values("idx")
    test = data[data["split"] == "test"].reset_index(drop=True)
    test_ids = test["identity"].values

    with open(os.path.join(OUT_DIR, "vj_results.json")) as f:
        corr = json.load(f)["correction"]
    det = pd.read_csv(os.path.join(OUT_DIR, "vj_detections_test.csv"))
    vj_boxes = {}
    for _, r in det.iterrows():
        if pd.isna(r.det_x):
            vj_boxes[int(r.idx)] = None
        else:
            x, y, w, h = r.det_x, r.det_y, r.det_w, r.det_h
            vj_boxes[int(r.idx)] = (x + corr["dx"] * w, y + corr["dy"] * h,
                                    w * corr["sw"], h * corr["sh"])

    # ---- izrezi: sivinski za LBP/HOG/SIFT, barvni za CNN ----
    print("Pripravljam izreze ...")
    gray_crops, _ = rec.build_crops(test, vj_boxes)
    rgb_crops = {"whole": [], "vj": [], "gt": []}
    for _, r in test.iterrows():
        img = cv2.imread(os.path.join(rec.IMG_DIR, f"{int(r.idx)}.jpg"))
        rgb_crops["whole"].append(crop_rgb(img, None))
        rgb_crops["vj"].append(crop_rgb(img, vj_boxes[int(r.idx)]))
        rgb_crops["gt"].append(crop_rgb(img, (r.x_1, r.y_1, r.width, r.height)))

    # ---- najboljši parametri ročnih značilk (iz recognition.py) ----
    tune = pd.read_csv(os.path.join(OUT_DIR, "recognition_tuning_train.csv"))
    best = {m: ast.literal_eval(g.sort_values("Rank-1", ascending=False).iloc[0]["params"])
            for m, g in tune.groupby("method")}
    print("Parametri ročnih značilk:", best)

    print("Nalagam FaceNet (ob prvem zagonu prenese ~107 MB) ...")
    model = InceptionResnetV1(pretrained="vggface2").eval()

    experiments = {"whole": "Exp. II: whole images",
                   "vj": "Exp. III: Viola-Jones pipeline",
                   "gt": "Reference: ground-truth crops"}
    methods = ["LBP", "HOG", "Dense SIFT", "CNN (FaceNet)"]
    curves, rows = {}, []
    for mode, title in experiments.items():
        for method in methods:
            if method == "CNN (FaceNet)":
                F = cnn_embeddings(model, rgb_crops[mode])
                D = cdist(F, F, metric="cosine")
            else:
                F = rec.extract(gray_crops[mode], method, best[method])
                D = rec.distance_matrix(F, rec.METHODS[method]["metric"])
            curve = rec.cmc_leave_one_out(D, test_ids)
            curves[(mode, method)] = curve
            rows.append({"experiment": title, "method": method,
                         "Rank-1 [%]": round(curve[0] * 100, 1),
                         "Rank-5 [%]": round(curve[4] * 100, 1)})
            print(f"  {title:32s} {method:14s} Rank-1={curve[0]*100:5.1f}%  Rank-5={curve[4]*100:5.1f}%")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT_DIR, "final_results_test.csv"), index=False)

    # ---- graf CMC za poročilo ----
    ranks = np.arange(1, rec.MAX_RANK + 1)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), sharey=True)
    for ax, (mode, title) in zip(axes, experiments.items()):
        for method in methods:
            ax.plot(ranks, curves[(mode, method)] * 100, marker="o", markersize=3, label=method)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Rank")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Recognition rate [%]")
    axes[0].legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "cmc_curves_all.pdf"))
    plt.savefig(os.path.join(OUT_DIR, "cmc_curves_all.png"), dpi=150)

    # ---- histogram IoU z angleškimi oznakami ----
    d = pd.read_csv(os.path.join(OUT_DIR, "vj_detections_test.csv"))
    plt.figure(figsize=(4.5, 2.6))
    bins = np.linspace(0, 1, 21)
    plt.hist(d["IoU"], bins=bins, alpha=0.6, label="Viola-Jones")
    plt.hist(d["IoU_corrected"], bins=bins, alpha=0.6, label="VJ + box correction")
    plt.xlabel("IoU"); plt.ylabel("Number of images"); plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "iou_histogram.pdf"))

    print("\nKONČNA TABELA:")
    print(res.to_string(index=False))
    print(f"\nKonec ({time.time()-t0:.0f}s). Grafi za Overleaf so v mapi figs/.")
