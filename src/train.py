import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from models import BaselineCNN
from dataset import train_loader, val_loader
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
model = BaselineCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
EPOCHS = 30
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []
# Training loop
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        print("Training batch started...")
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(train_loader)
    epoch_accuracy = 100 * correct / total

    print(f"Epoch [{epoch+1}/{EPOCHS}] "
          f"Training Loss: {epoch_loss:.4f}, "
          f"Training Accuracy: {epoch_accuracy:.2f}%")

    model.eval()
    val_running_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_running_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_epoch_loss = val_running_loss / len(val_loader)
    val_epoch_accuracy = 100 * val_correct / val_total

    train_losses.append(epoch_loss)
    val_losses.append(val_epoch_loss)
    train_accuracies.append(epoch_accuracy)
    val_accuracies.append(val_epoch_accuracy)

    print(f"Validation Loss: {val_epoch_loss:.4f}, "
          f"Validation Accuracy: {val_epoch_accuracy:.2f}%")

    torch.save(model.state_dict(), "baseline_cnn.pth")

print("Training completed!")
print("Final Training Accuracy:", train_accuracies[-1])
print("Final Validation Accuracy:", val_accuracies[-1])
import os
os.makedirs("results", exist_ok=True)


plt.figure(figsize=(8, 5))
plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.savefig("results/loss_graph.png")
plt.show()


plt.figure(figsize=(8, 5))
plt.plot(train_accuracies, label="Training Accuracy")
plt.plot(val_accuracies, label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.savefig("results/accuracy_graph.png")
plt.show()

print("Graphs saved successfully!")
