import numpy as np
import cv2
from sklearn.cluster import KMeans
from PIL import Image
import torch
from torchvision import transforms
import matplotlib.pyplot as plt

def adjust_brightness(image, factor=1.0):
    # image as tensor
    return torch.clamp(image * factor, 0, 1)

def get_skin_tone_clusters(dataset, num_clusters=3):
    intensities = []
    
    # Simple skin tone proxy: Average RGB intensity
    for i in range(min(500, len(dataset))): # Sample first 500 images
        image, _ = dataset[i]
        # Image is a tensor [3, H, W]
        # Get mean intensity of each channel
        avg_intensity = torch.mean(image).item()
        intensities.append([avg_intensity])
        
    kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    kmeans.fit(intensities)
    
    # Labels corresponding to Light, Medium, Dark
    labels = kmeans.labels_
    cluster_centers = kmeans.cluster_centers_.flatten()
    sorted_idx = np.argsort(cluster_centers)
    
    # Map cluster index to "Light", "Medium", "Dark" based on sorted order
    mapping = {sorted_idx[2]: "Light", sorted_idx[1]: "Medium", sorted_idx[0]: "Dark"}
    
    return kmeans, mapping

def analyze_robustness_metrics(model, dataset, device, brightness_factors=[0.5, 1.0, 1.5]):
    # Placeholder for metric collection
    # Actual logic would involve iterating dataset multiple times or applying factor on-the-fly
    pass

def plot_robustness_results(factors, accuracies, save_path):
    plt.figure(figsize=(8, 6))
    plt.plot(factors, accuracies, marker='o')
    plt.xlabel('Brightness Factor')
    plt.ylabel('Accuracy')
    plt.title('Accuracy vs Brightness Variation')
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
