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

# train_model.py (add this to the end of the file)

# 8. Import a pre-trained model from TorchVision
from torchvision import models

# Load a pre-trained model (let's use EfficientNet, a good balance of speed and accuracy)
model = models.efficientnet_b0(weights='DEFAULT')

# 9. Print the model to see its structure (this is called the "classifier" head)
print("\nModel Architecture:")
print(model)

# 10. Send the model to the correct device (CPU in our case)
model = model.to(device)

# 11. Put the model in evaluation mode (this turns off dropout layers, etc., for inference)
model.eval()

# 12. Do a test prediction with our batch of 4 images from earlier
print("\n--- Testing Model with a Batch ---")
with torch.no_grad(): # Temporarily turns off gradient calculation for speed
    outputs = model(images) # Feed the batch of images through the model
print(f"Raw model outputs (logits) shape: {outputs.shape}") # Should be [4, 1000]

# 13. The model outputs 1000 values (logits) for each image (it was pre-trained on ImageNet which has 1000 classes).
# We need to convert these to probabilities.
probabilities = torch.nn.functional.softmax(outputs, dim=1)
print(f"Probabilities shape: {probabilities.shape}") # Should be [4, 1000]

# 14. Get the predicted class for each image in the batch
_, predicted_class = torch.max(probabilities, 1)
print(f"Predicted class index for each image: {predicted_class}")
# These will be numbers between 0-999, which are ImageNet class IDs.
# They won't be '0' because this model is predicting from 1000 ImageNet classes, not just our poppy.
# This is expected! We will FINE-TUNE this model for our specific task next.

# train_model.py (add this to the end of the file)

# 15. Prepare the model for Fine-Tuning on OUR flowers
print("\n--- Preparing Model for Fine-Tuning ---")

# Freeze all the parameters in the feature extractor first so we don't train them yet.
# This is like saying "keep your general knowledge of images, but get ready to learn about flowers specifically."
for param in model.features.parameters():
    param.requires_grad = False

# Now, replace the final classifier head with a new one for our number of classes.
# Let's see how many classes we have in our dataset.
num_classes = len(flower_dataset.classes)
print(f"Number of classes in our dataset: {num_classes}")

# Get the number of input features for the final layer
num_ftrs = model.classifier[1].in_features

# Replace the final layer. This new layer has requires_grad=True by default.
model.classifier[1] = torch.nn.Linear(num_ftrs, num_classes)

# Send the updated model to the device
model = model.to(device)

# Print the new, updated classifier head
print(f"New classifier head: {model.classifier}")

# 16. Define Loss Function and Optimizer
# We will only train the parameters that are unfrozen (requires_grad=True), which is our new final layer.
criterion = torch.nn.CrossEntropyLoss()
# Only give the optimizer parameters that require gradients to be updated.
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print("Model is ready for training! The final layer has been reset for our classes.")
print("Next step: write the training loop.")

# train_model.py (add this to the end of the file)

# 17. The Training Loop
print("\n--- Starting Training ---")
num_epochs = 10  # Let's start with 10 passes through the dataset

# Lists to track progress for plotting later
train_losses = []
train_accuracies = []

for epoch in range(num_epochs):
    # Set the model to training mode
    model.train()
    
    running_loss = 0.0
    running_corrects = 0
    
    # Iterate over batches of data
    for inputs, labels in dataloader:
        inputs = inputs.to(device)
        labels = labels.to(device).float()  # Convert to float for BCELoss later
        # For a single class, we need to squeeze the output to [batch_size] and use BCELoss
        # So we'll adjust our approach slightly from the initial setup.
        
        # Zero the parameter gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(inputs)
        # Squeeze the output to [batch_size] for binary classification
        outputs = outputs.squeeze(1)
        
        # Calculate loss. We use BCEWithLogitsLoss which combines Sigmoid and BCELoss.
        loss = torch.nn.BCEWithLogitsLoss()(outputs, labels)
        
        # Backward pass + optimize
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item() * inputs.size(0)
        # Get predictions (apply sigmoid and threshold at 0.5)
        preds = torch.sigmoid(outputs) > 0.5
        running_corrects += torch.sum(preds == labels.data)
    
    epoch_loss = running_loss / len(flower_dataset)
    epoch_acc = running_corrects.double() / len(flower_dataset)
    
    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_acc)
    
    print(f'Epoch {epoch+1}/{num_epochs} - Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f}')

print('Training Complete!')

# 18. Save the trained model so we can use it later
torch.save(model.state_dict(), 'california_poppy_classifier.pth')
print("Model saved as 'california_poppy_classifier.pth'")