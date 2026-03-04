import os

PROJECT_DATA_DIR = "/Users/mahammadakthar/Documents/sahithi reddy/acv/data"
CACHE_BASE = "/Users/mahammadakthar/.cache/kagglehub/datasets"

os.makedirs(PROJECT_DATA_DIR, exist_ok=True)

def link_cache():
    print("Linking Kaggle cache to project data directory...")
    # HAM10000
    ham_src = os.path.join(CACHE_BASE, "kmader/skin-cancer-mnist-ham10000/versions/2")
    if os.path.exists(ham_src):
        ham_dest = os.path.join(PROJECT_DATA_DIR, "HAM10000")
        if not os.path.exists(ham_dest):
            os.symlink(ham_src, ham_dest)
            print(f"Linked HAM10000 -> {ham_src}")
    
    # ISIC (partial as it might be)
    isic_src = os.path.join(CACHE_BASE, "tschandl/isic2018-challenge-task1-data-segmentation/versions/1")
    if os.path.exists(isic_src):
        isic_dest = os.path.join(PROJECT_DATA_DIR, "ISIC2018")
        if not os.path.exists(isic_dest):
            os.symlink(isic_src, isic_dest)
            print(f"Linked ISIC2018 -> {isic_src}")

if __name__ == "__main__":
    link_cache()
