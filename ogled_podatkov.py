import os
import cv2
import pandas as pd

# ---- NASTAVITVE ----
CSV_PATH = "data/CelebA-HQ-small.csv"
IMG_DIR  = "data/images"
OUT_DIR  = "results"
os.makedirs(OUT_DIR, exist_ok=True)

# ---- 1) Preberi CSV ----
df = pd.read_csv(CSV_PATH)
print("Število vrstic (okvirjev):", len(df))
print("Število slik:", df["idx"].nunique())

# ---- 2) Statistika za poročilo ----
slike = df.drop_duplicates("idx")          # vsaka slika samo enkrat
for split in ["train", "test"]:
    del_ = slike[slike["split"] == split]
    na_osebo = del_.groupby("identity").size()
    print(f"\n{split.upper()}: {len(del_)} slik, {del_['identity'].nunique()} oseb")
    print(f"  slik na osebo: min {na_osebo.min()}, max {na_osebo.max()}, povprečje {na_osebo.mean():.1f}")

# ---- 3) Kako so poimenovane slike? ----
datoteke = sorted(os.listdir(IMG_DIR))
print("\nPrvih 5 datotek v mapi:", datoteke[:5])
ime_v_pot = {os.path.splitext(f)[0]: os.path.join(IMG_DIR, f) for f in datoteke}

def pot_slike(idx):
    return ime_v_pot.get(str(idx))   # npr. 112 -> data/images/112.jpg

# ---- 4) Nariši okvirje na nekaj slik ----
primeri = [112, 1205, 25532, 10268]   # zadnji trije imajo več okvirjev / negativne koordinate
for idx in primeri:
    pot = pot_slike(idx)
    if pot is None:
        print(f"Slike {idx} ne najdem! Preveri imena datotek.")
        continue
    img = cv2.imread(pot)
    print(f"Slika {idx}: velikost {img.shape[1]}x{img.shape[0]}")

    for _, r in df[df["idx"] == idx].iterrows():
        x, y, w, h = int(r.x_1), int(r.y_1), int(r.width), int(r.height)
        # zelen pravokotnik debeline 5 px: (x,y) zgoraj levo, (x+w, y+h) spodaj desno
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 5)

    cv2.imwrite(os.path.join(OUT_DIR, f"preveri_{idx}.jpg"), img)
    print(f"  -> shranjeno: {OUT_DIR}/preveri_{idx}.jpg")