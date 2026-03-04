import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def get_unet(num_classes=1, encoder_name='resnet34'):
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights='imagenet',
        in_channels=3,
        classes=num_classes
    )
    return model

def get_unet_plus_plus(num_classes=1, encoder_name='resnet34'):
    model = smp.UnetPlusPlus(
        encoder_name=encoder_name,
        encoder_weights='imagenet',
        in_channels=3,
        classes=num_classes
    )
    return model

class CombinedLoss(nn.Module):
    def __init__(self, dice_weight=0.5, bce_weight=0.5):
        super(CombinedLoss, self).__init__()
        self.dice_loss = smp.losses.DiceLoss(mode='binary')
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        
    def forward(self, y_pred, y_true):
        dice = self.dice_loss(y_pred, y_true)
        bce = self.bce_loss(y_pred, y_true)
        return (self.dice_weight * dice) + (self.bce_weight * bce)

def calculate_segmentation_metrics(y_true, y_pred):
    # Ensure binary
    y_pred = (torch.sigmoid(y_pred) > 0.5).float()
    
    tp, fp, fn, tn = smp.metrics.get_stats(y_pred.long(), y_true.long(), mode='binary')
    
    dice = smp.metrics.f1_score(tp, fp, fn, tn, reduction="micro")
    iou = smp.metrics.iou_score(tp, fp, fn, tn, reduction="micro")
    precision = smp.metrics.precision(tp, fp, fn, tn, reduction="micro")
    recall = smp.metrics.recall(tp, fp, fn, tn, reduction="micro")
    
    return {
        'dice': dice.item(),
        'iou': iou.item(),
        'precision': precision.item(),
        'recall': recall.item()
    }

def save_segmentation_comparison(image, mask, pred, save_path):
    # Convert tensors to numpy arrays
    image_np = image.permute(1, 2, 0).cpu().numpy()
    mask_np = mask.squeeze().cpu().numpy()
    pred_np = (torch.sigmoid(pred) > 0.5).squeeze().cpu().float().numpy()
    
    # Normalizing image for display
    image_np = (image_np - image_np.min()) / (image_np.max() - image_np.min() + 1e-6)
    
    # Overlay: Red color for mask, Blue for prediction
    overlay = np.copy(image_np)
    overlay[mask_np > 0, 0] = 1.0 # Red mask
    overlay[pred_np > 0, 2] = 1.0 # Blue prediction
    
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow(image_np)
    axes[0].set_title('Original Image')
    axes[1].imshow(mask_np, cmap='gray')
    axes[1].set_title('Ground Truth Mask')
    axes[2].imshow(pred_np, cmap='gray')
    axes[2].set_title('Predicted Mask')
    axes[3].imshow(overlay)
    axes[3].set_title('Overlay Image')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
