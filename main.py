# main.py
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import time
import json
import os
from sklearn.metrics import precision_score, recall_score, f1_score
from models.alexnet import get_model as get_alexnet
from models.vgg import get_model as get_vgg
from models.resnet import get_model as get_resnet
from utils.train_eval import train_model, evaluate_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === Data Preparation ===
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5))
])

train_dataset = datasets.FashionMNIST(root='data', train=True, transform=transform, download=True)
test_dataset = datasets.FashionMNIST(root='data', train=False, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# === Model Comparison ===
models_list = [
    ("AlexNet", get_alexnet()),
    ("VGG16", get_vgg()),
    ("ResNet18", get_resnet())
]

results = []

# Set number of epochs
EPOCHS = 10

for name, model in models_list:
    print(f"\n🔧 Training {name} for {EPOCHS} epochs...")

    model.to(device)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    start_time = time.time()
    train_loss = train_model(model, train_loader, criterion, optimizer, device, epochs=EPOCHS)
    train_time = time.time() - start_time

    # Evaluation
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = correct / total
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

    # Save model size
    model_path = f"{name.lower()}_temp.pth"
    torch.save(model.state_dict(), model_path)
    model_size = os.path.getsize(model_path) / (1024 * 1024)  # in MB
    os.remove(model_path)

    results.append({
        "model": name,
        "accuracy": round(accuracy, 4),
        "loss": round(train_loss, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "training_time": f"{train_time:.2f} sec",
        "model_size": f"{model_size:.2f} MB"
    })

# Save results to JSON
with open('results.json', 'w') as f:
    json.dump(results, f, indent=4)

print("\n✅ Results saved to results.json")
