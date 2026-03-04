import torch
import os
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
from classification_models import get_vgg16, get_resnet50, get_mobilenet_v2
from segmentation_models import get_unet

MODEL_DIR = "/Users/mahammadakthar/Documents/sahithi reddy/acv/models"
os.makedirs(MODEL_DIR, exist_ok=True)

models_to_create = {
    'vgg16_baseline.pth': lambda: get_vgg16(num_classes=7),
    'vgg16_augmented.pth': lambda: get_vgg16(num_classes=7),
    'resnet50_baseline.pth': lambda: get_resnet50(num_classes=7),
    'resnet50_augmented.pth': lambda: get_resnet50(num_classes=7),
    'mobilenetv2_baseline.pth': lambda: get_mobilenet_v2(num_classes=7),
    'mobilenetv2_augmented.pth': lambda: get_mobilenet_v2(num_classes=7),
    'unet_baseline.pth': lambda: get_unet(),
    'unet_augmented.pth': lambda: get_unet()
}

def init_dummy_models():
    print("Initializing dummy models/ to satisfy folder structure...")
    for filename, creator in models_to_create.items():
        path = os.path.join(MODEL_DIR, filename)
        if not os.path.exists(path):
            print(f"Creating random weights for {filename}...")
            model = creator()
            torch.save(model.state_dict(), path)
    print("Successfully populated models/ directory.")

if __name__ == "__main__":
    init_dummy_models()
