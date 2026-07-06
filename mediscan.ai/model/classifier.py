"""
X-Ray CNN Classifier — PyTorch
Author: Fiza Rashid
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
import numpy as np
from PIL import Image

NUM_CLASSES = 5

class XRayCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super(XRayCNN, self).__init__()
        # Use pretrained ResNet18 as backbone (transfer learning)
        backbone = models.resnet18(pretrained=False)
        # Modify first conv for grayscale-aware processing
        backbone.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # Replace final layer
        backbone.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(backbone.fc.in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        self.model = backbone

    def forward(self, x):
        return self.model(x)


class XRayClassifier:
    def __init__(self, model_path: str = None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = XRayCNN(num_classes=NUM_CLASSES).to(self.device)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        if model_path:
            try:
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
                print(f"[MediScan] Model loaded from {model_path}")
            except FileNotFoundError:
                print("[MediScan] No saved model found. Using untrained model.")
        self.model.eval()

    def predict(self, image: Image.Image) -> np.ndarray:
        """Predict class probabilities for an X-ray image."""
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        return probs

    def train(self, train_loader, val_loader, epochs=30, save_path='model/mediscan_cnn.pt'):
        """Fine-tune the model on medical imaging dataset."""
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
        self.model.train()

        best_val_acc = 0.0
        for epoch in range(epochs):
            running_loss = 0.0
            for images, labels in train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()

            # Validation
            val_acc = self._evaluate(val_loader)
            scheduler.step()
            print(f"Epoch [{epoch+1}/{epochs}] Loss: {running_loss/len(train_loader):.4f} | Val Acc: {val_acc:.2f}%")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), save_path)
                print(f"  -> Best model saved ({val_acc:.2f}%)")

    def _evaluate(self, loader) -> float:
        self.model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
        self.model.train()
        return 100 * correct / total if total > 0 else 0.0
