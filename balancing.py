import os
import shutil
import random
from pathlib import Path

# =============================
# CONFIGURATION
# =============================
ORIGINAL_DATA = Path("data")
NEW_DATA = Path("data_balanced")

TARGET_DISEASED_TRAIN = 2000
TARGET_DISEASED_TEST = 500   # you can change

random.seed(42)

# =============================
# FUNCTION TO BALANCE
# =============================
def balance_split(split_name, target_diseased):
    print(f"\nProcessing {split_name} set...")
    
    split_path = ORIGINAL_DATA / split_name
    new_split_path = NEW_DATA / split_name
    
    healthy_src = split_path / "healthy"
    healthy_dst = new_split_path / "healthy"
    diseased_dst = new_split_path / "diseased"
    
    healthy_dst.mkdir(parents=True, exist_ok=True)
    diseased_dst.mkdir(parents=True, exist_ok=True)
    
    # -------------------------
    # Copy Healthy (all)
    # -------------------------
    healthy_images = list(healthy_src.glob("*"))
    for img in healthy_images:
        shutil.copy(img, healthy_dst / img.name)
    
    print("Healthy copied:", len(healthy_images))
    
    # -------------------------
    # Collect disease folders
    # -------------------------
    disease_folders = [
        f for f in split_path.iterdir()
        if f.is_dir() and f.name != "healthy"
    ]
    
    num_folders = len(disease_folders)
    images_per_folder = target_diseased // num_folders
    
    print("Disease folders:", num_folders)
    print("Images per folder:", images_per_folder)
    
    total_selected = 0
    
    for folder in disease_folders:
        images = list(folder.glob("*"))
        random.shuffle(images)
        
        selected = images[:images_per_folder]
        
        for img in selected:
            new_name = f"{folder.name}_{img.name}"
            shutil.copy(img, diseased_dst / new_name)
        
        total_selected += len(selected)
    
    print("Total diseased selected:", total_selected)


# =============================
# RUN FOR TRAIN & TEST
# =============================
balance_split("train", TARGET_DISEASED_TRAIN)
balance_split("test", TARGET_DISEASED_TEST)

print("\nBalanced dataset created at: data_balanced/")