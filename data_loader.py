import os
import torch
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import glob

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

# Classification: HAM10000
class HAM10000Dataset(Dataset):
    def __init__(self, metadata, image_dir_dict, transform=None):
        self.metadata = metadata
        self.image_dir_dict = image_dir_dict
        self.transform = transform
        
        self.label_map = {
            'akiec': 0, 'bcc': 1, 'bkl': 2, 'df': 3,
            'mel': 4, 'nv': 5, 'vasc': 6
        }
    
    def __len__(self):
        return len(self.metadata)
    
    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        image_id = row['image_id']
        label = self.label_map[row['dx']]
        
        img_path = self.image_dir_dict[image_id]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        
        return image, label

# Segmentation: ISIC 2018
class ISIC2018Dataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image = cv2.imread(self.image_paths[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
            # Normalize mask to [0, 1] if needed (usually done in loss)
            mask = (mask / 255.0).unsqueeze(0) if torch.is_tensor(mask) else mask
        
        return image, mask

def get_ham10000_data(data_dir):
    # Metadata is in the main dir
    metadata = pd.read_csv(os.path.join(data_dir, 'HAM10000_metadata.csv'))
    
    # Image folders: usually two parts
    image_paths = glob.glob(os.path.join(data_dir, '*', '*.jpg'))
    image_dir_dict = {os.path.splitext(os.path.basename(p))[0]: p for p in image_paths}
    
    # Filter metadata to images that actually exist
    metadata = metadata[metadata['image_id'].isin(image_dir_dict.keys())].reset_index(drop=True)
    
    # Split: 70% train, 15% val, 15% test
    train_df, test_df = train_test_split(metadata, test_size=0.3, stratify=metadata['dx'], random_state=42)
    val_df, test_df = train_test_split(test_df, test_size=0.5, stratify=test_df['dx'], random_state=42)
    
    return train_df, val_df, test_df, image_dir_dict

def get_isic2018_data(data_dir):
    # Search for images and masks
    # ISIC2018_Task1-2_Training_Input contains images
    # ISIC2018_Task1_Training_GroundTruth contains masks
    
    img_dir = glob.glob(os.path.join(data_dir, '**/ISIC2018_Task1-2_Training_Input'), recursive=True)[0]
    mask_dir = glob.glob(os.path.join(data_dir, '**/ISIC2018_Task1_Training_GroundTruth'), recursive=True)[0]
    
    img_list = sorted(glob.glob(os.path.join(img_dir, '*.jpg')))
    mask_list = sorted(glob.glob(os.path.join(mask_dir, '*_segmentation.png')))
    
    # Ensure they match
    img_ids = [os.path.basename(f).replace('.jpg', '') for f in img_list]
    mask_ids = [os.path.basename(f).replace('_segmentation.png', '') for f in mask_list]
    
    common_ids = sorted(list(set(img_ids).intersection(set(mask_ids))))
    
    images = [os.path.join(img_dir, f"{cid}.jpg") for cid in common_ids]
    masks = [os.path.join(mask_dir, f"{cid}_segmentation.png") for cid in common_ids]
    
    # Split: 70/15/15
    indices = np.arange(len(images))
    train_idx, test_idx = train_test_split(indices, test_size=0.3, random_state=42)
    val_idx, test_idx = train_test_split(test_idx, test_size=0.5, random_state=42)
    
    return (
        [images[i] for i in train_idx], [masks[i] for i in train_idx],
        [images[i] for i in val_idx], [masks[i] for i in val_idx],
        [images[i] for i in test_idx], [masks[i] for i in test_idx]
    )
