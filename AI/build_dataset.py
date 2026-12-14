"""
Builds data/train, data/val, data/test for the 8-class material classifier.

Install:  pip install icrawler pillow
Run:      python build_dataset.py

Steps
1. (Optional) Download web images per class with icrawler  -> raw/<class>/
2. (Optional) Merge public datasets you downloaded manually -> raw/<class>/
3. Remove broken / tiny / duplicate images
4. Split 70/15/15 into data/train, data/val, data/test
"""



import hashlib, random, shutil
from pathlib import Path
from PIL import Image

CLASSES = ["plastic", "paper", "organic", "glass", "metal", "wood", "e-waste", "fabric"]
RAW = Path("raw")
OUT = Path("data")
IMAGES_PER_QUERY = 150
SPLIT = (0.70, 0.15, 0.15)
random.seed(42)
 
# ---------- 1. Web download (several queries per class = more variety) ----------
QUERIES = {
    "plastic":  ["plastic bottle", "plastic bag trash", "plastic container waste", "plastic cup", "plastic packaging"],
    "paper":    ["crumpled paper", "newspaper pile", "cardboard box waste", "used paper sheets", "paper bag"],
    "organic":  ["food waste", "fruit peel waste", "vegetable scraps", "rotten fruit", "leftover food garbage"],
    "glass":    ["glass bottle", "glass jar", "broken glass bottle", "empty glass bottles recycling", "drinking glass"],
    "metal":    ["aluminum can", "tin can", "metal scrap", "steel can recycling", "crushed soda can"],
    "wood":     ["wood pieces scrap", "wooden plank", "firewood logs", "wooden waste pile", "broken wooden furniture"],
    "e-waste":  ["old mobile phone", "broken electronics waste", "circuit board", "old keyboard computer", "discarded cables chargers"],
    "fabric":   ["old clothes pile", "textile waste", "fabric scraps", "used t-shirt", "cloth rags"],
}
 
def download_from_web():
    from icrawler.builtin import BingImageCrawler
    for cls, queries in QUERIES.items():
        folder = RAW / cls
        folder.mkdir(parents=True, exist_ok=True)
        for i, q in enumerate(queries):
            crawler = BingImageCrawler(storage={"root_dir": str(folder)},
                                       feeder_threads=1, parser_threads=1, downloader_threads=4)
            # offset keeps file names from overwriting between queries
            crawler.crawl(keyword=q, max_num=IMAGES_PER_QUERY, file_idx_offset=i * 1000)
 
# ---------- 2. Merge public datasets you downloaded by hand ----------
# Put each dataset in a folder, then map ITS folder names to YOUR classes.
# Example mappings (adjust to the real folder names you get):
PUBLIC_SOURCES = {
    # "downloads/garbage-classification": {
    #     "biological": "organic", "clothes": "fabric", "shoes": "fabric",
    #     "brown-glass": "glass", "green-glass": "glass", "white-glass": "glass",
    #     "metal": "metal", "paper": "paper", "cardboard": "paper", "plastic": "plastic",
    #     "battery": "e-waste",
    # },
    # "downloads/e-waste-dataset": {"ewaste": "e-waste"},
}
 
def merge_public():
    for src, mapping in PUBLIC_SOURCES.items():
        for folder_name, cls in mapping.items():
            for f in (Path(src) / folder_name).glob("*"):
                if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    dest = RAW / cls
                    dest.mkdir(parents=True, exist_ok=True)
                    shutil.copy(f, dest / f"{Path(src).name}_{folder_name}_{f.name}")
 
# ---------- 3. Clean ----------
def clean():
    for cls in CLASSES:
        seen = set()
        for f in list((RAW / cls).glob("*")):
            try:
                with Image.open(f) as im:
                    im.verify()
                with Image.open(f) as im:
                    if min(im.size) < 100:
                        raise ValueError("too small")
                    im.convert("RGB").save(f.with_suffix(".jpg"), quality=92)
                if f.suffix.lower() != ".jpg":
                    f.unlink()
                    f = f.with_suffix(".jpg")
                h = hashlib.md5(f.read_bytes()).hexdigest()
                if h in seen:          # exact duplicate
                    f.unlink()
                seen.add(h)
            except Exception:
                f.unlink(missing_ok=True)
 
# ---------- 4. Split ----------
def split():
    if OUT.exists():
        shutil.rmtree(OUT)
    for cls in CLASSES:
        files = sorted((RAW / cls).glob("*.jpg"))
        random.shuffle(files)
        n = len(files)
        a, b = int(n * SPLIT[0]), int(n * (SPLIT[0] + SPLIT[1]))
        parts = {"train": files[:a], "val": files[a:b], "test": files[b:]}
        for name, items in parts.items():
            d = OUT / name / cls
            d.mkdir(parents=True, exist_ok=True)
            for f in items:
                shutil.copy(f, d / f.name)
        print(f"{cls:9s} total={n:4d}  train={len(parts['train'])}  val={len(parts['val'])}  test={len(parts['test'])}")
 
if __name__ == "__main__":
    download_from_web()     # comment out if you only use public datasets
    merge_public()
    clean()
    split()
    print("Done. Now MANUALLY check a sample of images in each class folder before training.")
 
