
import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split

DATASET_PATH = "data/train"
BATCH_SIZE = 64
RANDOM_SEED = 42
TRAIN_SIZE = 0.8


torch.manual_seed(RANDOM_SEED)


transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5,), std=(0.5,))
])


full_dataset = datasets.ImageFolder(
    root=DATASET_PATH,
    transform=transform
)

image_paths = [path for path, label in full_dataset.samples]
labels = [label for path, label in full_dataset.samples]


train_indices, val_indices = train_test_split(
    range(len(image_paths)),
    test_size=1 - TRAIN_SIZE,
    random_state=RANDOM_SEED,
    stratify=labels
)

from torch.utils.data import Subset

train_dataset = Subset(full_dataset, train_indices)
val_dataset = Subset(full_dataset, val_indices)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("FER2013 Dataset Preparation")
print("-" * 40)

print("Classes:", full_dataset.classes)
print("Total images:", len(full_dataset))
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))

print("Batch size:", BATCH_SIZE)
print("Random seed:", RANDOM_SEED)

images, labels = next(iter(train_loader))

print("\nBatch verification")
print("Image batch shape:", images.shape)
print("Label batch shape:", labels.shape)
print("Image minimum:", images.min().item())
print("Image maximum:", images.max().item())
