import os
import matplotlib.pyplot as plt

DATASET_PATH = "data/train"

classes = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

class_counts = []

for emotion in classes:
    folder_path = os.path.join(DATASET_PATH, emotion)

    image_count = len([
        file for file in os.listdir(folder_path)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    class_counts.append(image_count)

print("Class Distribution in FER2013 Training Dataset")
print("-" * 45)

for emotion, count in zip(classes, class_counts):
    print(f"{emotion.capitalize()}: {count}")

print("-" * 45)
print(f"Total Images: {sum(class_counts)}")

# Create bar chart
plt.figure(figsize=(10, 6))

bars = plt.bar(classes, class_counts)

for bar, count in zip(bars, class_counts):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        str(count),
        ha="center",
        va="bottom"
    )

plt.title("FER2013 Training Dataset - Class Distribution")
plt.xlabel("Facial Expression Classes")
plt.ylabel("Number of Images")
plt.xticks(rotation=0)
plt.tight_layout()

os.makedirs("results", exist_ok=True)
plt.savefig("results/class_distribution.png", dpi=150)

plt.show()

print("\nChart saved to results/class_distribution.png")
