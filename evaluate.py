import os
import torch
import torch.nn as nn

from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from sklearn.metrics import classification_report, confusion_matrix

from models.resnet50_model import ResNet50Classifier


TEST_DIR = "dataset/test"
MODEL_PATH = "outputs/best_model.pth"
OUTPUT_DIR = "outputs"
IMAGE_SIZE = 224
BATCH_SIZE = 16


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


test_dataset = ImageFolder(TEST_DIR, transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

class_names = test_dataset.classes
num_classes = len(class_names)

print("Classes:", class_names)
print("Test images:", len(test_dataset))


model = ResNet50Classifier(num_classes=num_classes, pretrained=False).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()


criterion = nn.CrossEntropyLoss()

running_loss = 0.0
correct = 0
total = 0

all_labels = []
all_predictions = []


with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predicted.cpu().numpy())


test_loss = running_loss / len(test_dataset)
test_accuracy = correct / total

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")

report = classification_report(all_labels, all_predictions, target_names=class_names)
matrix = confusion_matrix(all_labels, all_predictions)

print("\nClassification Report:")
print(report)

print("\nConfusion Matrix:")
print(matrix)

with open(os.path.join(OUTPUT_DIR, "test_results.txt"), "w", encoding="utf-8") as f:
    f.write(f"Test Loss: {test_loss:.4f}\n")
    f.write(f"Test Accuracy: {test_accuracy:.4f}\n\n")
    f.write("Classification Report:\n")
    f.write(report)
    f.write("\n\nConfusion Matrix:\n")
    f.write(str(matrix))