import os
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

def get_segmentation_error_type(mask, pred):
    # mask and pred are numpy arrays
    # True mask: M, Prediction: P
    # Over-segmentation: P > M (significant portion of P is outside M)
    # Boundary leakage: P slightly larger than M at edges
    # Missed regions: M > P (significant portion of M is missed by P)
    
    # Calculate Jaccard, Precision, Recall for more context
    mask_b = (mask > 0).astype(int)
    pred_b = (pred > 0.5).astype(int)
    
    intersection = np.logical_and(mask_b, pred_b).sum()
    union = np.logical_or(mask_b, pred_b).sum()
    
    iou = intersection / union if union > 0 else 1.0
    
    # Simple logic
    # If mask is present, pred is absent: Missed
    # If pred is much larger than mask: Over-segmentation
    
    if mask_b.sum() > 0 and pred_b.sum() == 0:
        return "Complete Miss"
    elif pred_b.sum() > 1.5 * mask_b.sum():
        return "Over-Segmentation / Boundary Leakage"
    elif mask_b.sum() > 1.5 * pred_b.sum():
        return "Under-Segmentation / Missed Lesion"
    elif iou < 0.3:
        return "Severe misalignment"
    
    return "Acceptable"

def visualize_misclassified_examples(images, y_true, y_pred, labels, save_dir):
    # images: list or tensor
    os.makedirs(save_dir, exist_ok=True)
    
    num_errors = len(images)
    for i in range(min(5, num_errors)):
        img = images[i]
        plt.figure(figsize=(6,6))
        
        # Denormalize if needed (assuming [0,1])
        if torch.is_tensor(img):
            img = img.permute(1,2,0).cpu().numpy()
            
        plt.imshow(img)
        plt.title(f"True: {labels[y_true[i]]}\nPred: {labels[y_pred[i]]}")
        plt.axis('off')
        plt.savefig(os.path.join(save_dir, f"misclassified_{i}.png"))
        plt.close()

def identify_top_misclassified(cm, classes):
    # Find classes with lowest per-class accuracy
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    sorted_idx = np.argsort(per_class_acc)
    
    top_5 = sorted_idx[:5]
    return [classes[i] for i in top_5], per_class_acc[top_5]
