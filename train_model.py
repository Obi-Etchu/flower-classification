import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import os

import torchvision

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),          # Resize all images to 224x224 pixels
    transforms.ToTensor(),                  # Convert images to PyTorch Tensors
    # Normalize the color channels to mean=0.5, std=0.5 (range becomes [-1, 1])
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

data_dir = './data/train'
flower_dataset = datasets.ImageFolder(root=data_dir, transform=data_transforms)

print(f"\nDataset Classes: {flower_dataset.classes}") # Should print ['california_poppy']
print(f"Number of images in dataset: {len(flower_dataset)}")
print(f"Example: {flower_dataset[0]}")

# 5. Create a DataLoader to handle batching and shuffling
dataloader = DataLoader(flower_dataset, batch_size=4, shuffle=True)

images, labels = next(iter(dataloader))
print(f"\nBatch shape - Images: {images.shape}, Labels: {labels.shape}")
print(f"Labels for this batch: {labels}")

# 7. (Optional) Visualize a batch of images to make sure everything works
def imshow(inp, title=None):
    """Imshow for Tensor."""
    # Denormalize the image first
    inp = inp.numpy().transpose((1, 2, 0))
    mean = [0.5, 0.5, 0.5]
    std = [0.5, 0.5, 0.5]
    inp = std * inp + mean
    inp = np.clip(inp, 0, 1)
    plt.imshow(inp)
    if title is not None:
        plt.title(title)
    plt.pause(0.001)  # pause a bit so that plots are updated

# Make a grid from the batch of images
out = torchvision.utils.make_grid(images)
# Show the grid and the labels
imshow(out, title=[flower_dataset.classes[x] for x in labels])