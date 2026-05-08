import torch
import torch.nn as nn
from torchvision import models


class ResNet50Classifier(nn.Module): #định nghĩa một model mới , kế thừa từ nn.Module
    def __init__(self, num_classes=5, pretrained=True):
        super(ResNet50Classifier, self).__init__()

        if pretrained: #model đã được train trên 1 dataset rất lớn, cụ thể Imagenet ,nó đã học được : cạnh, bố cục, texture...
            weights = models.ResNet50_Weights.DEFAULT
            self.model = models.resnet50(weights=weights)
        else:
            self.model = models.resnet50(weights=None)

        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)