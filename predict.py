import argparse
import os
import torch
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms

from models.resnet50_model import ResNet50Classifier


MODEL_PATH = "outputs/best_model.pth"
CLASS_NAMES_PATH = "outputs/class_names.txt"
IMAGE_SIZE = 224


with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    CLASS_NAMES = [line.strip() for line in f.readlines()]


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


parser = argparse.ArgumentParser()
parser.add_argument("--image", type=str, default=None, help="Path to image")
args = parser.parse_args()


# Nếu không truyền --image thì cho nhập tay
if args.image is None:
    image_path = input("nhap duong dan cua anh : ").strip()
else:
    image_path = args.image

if not os.path.exists(image_path):
    raise FileNotFoundError(f"Không tìm thấy ảnh: {image_path}")


# Tạo model và load trọng số
model = ResNet50Classifier(num_classes=len(CLASS_NAMES), pretrained=False).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()


# Mở ảnh gốc để hiển thị
original_image = Image.open(image_path).convert("RGB")

# Ảnh đưa vào model
image = transform(original_image).unsqueeze(0).to(device)


with torch.no_grad():
    outputs = model(image)
    probabilities = torch.softmax(outputs, dim=1)[0]

top_probs, top_indices = torch.topk(probabilities, 3)


# In ra terminal
print(f"Image path: {image_path}")
print("Top 3 predictions:")
for rank, (prob, idx) in enumerate(zip(top_probs, top_indices), start=1):
    print(f"{rank}. {CLASS_NAMES[idx.item()]}: {prob.item() * 100:.2f}%")


# Chuẩn bị text hiển thị trên ảnh
title_lines = []
for rank, (prob, idx) in enumerate(zip(top_probs, top_indices), start=1):
    title_lines.append(f"{rank}. {CLASS_NAMES[idx.item()]}: {prob.item() * 100:.2f}%")

title_text = "\n".join(title_lines)


# Hiển thị ảnh + top 3 dự đoán
plt.figure(figsize=(8, 8))
plt.imshow(original_image)
plt.axis("off")
plt.title(title_text)
plt.tight_layout()
plt.show()



