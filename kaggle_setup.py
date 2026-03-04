import os
import kagglehub
import shutil

PROJECT_DATA_DIR = "/Users/mahammadakthar/Documents/sahithi reddy/acv/data"
os.makedirs(PROJECT_DATA_DIR, exist_ok=True)

def download_datasets():
    print("Downloading HAM10000 for classification (approx 5.2GB)...")
    cache_ham = kagglehub.dataset_download("kmader/skin-cancer-mnist-ham10000")
    local_ham = os.path.join(PROJECT_DATA_DIR, "HAM10000")
    
    if not os.path.exists(local_ham):
        print(f"Moving HAM10000 to {local_ham}...")
        shutil.move(cache_ham, local_ham)
    
    print("\nDownloading ISIC 2018 for segmentation (approx 13GB)...")
    cache_isic = kagglehub.dataset_download("tschandl/isic2018-challenge-task1-data-segmentation")
    local_isic = os.path.join(PROJECT_DATA_DIR, "ISIC2018")
    
    if not os.path.exists(local_isic):
        print(f"Moving ISIC 2018 to {local_isic}...")
        shutil.move(cache_isic, local_isic)
    
    return local_ham, local_isic

if __name__ == "__main__":
    download_datasets()
