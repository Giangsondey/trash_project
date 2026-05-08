import os
import torch

from PIL import Image
from torchvision import transforms

from models.resnet50_model import ResNet50Classifier


MODEL_PATH = "outputs/best_model.pth"
CLASS_NAMES_PATH = "outputs/class_names.txt"
IMAGE_SIZE = 224


class WasteClassifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            self.class_names = [line.strip() for line in f.readlines()]

        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])

        self.model = ResNet50Classifier(
            num_classes=len(self.class_names),
            pretrained=False
        ).to(self.device)

        self.model.load_state_dict(torch.load(MODEL_PATH, map_location=self.device))
        self.model.eval()

    def predict_image(self, image_path: str):
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Không tìm thấy ảnh: {image_path}")

        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]

        top_probs, top_indices = torch.topk(probabilities, 3)

        results = []
        for prob, idx in zip(top_probs, top_indices):
            results.append({
                "class_name": self.class_names[idx.item()],
                "probability": round(prob.item() * 100, 2)
            })

        return results