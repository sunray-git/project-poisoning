"""
01_clean_baseline.py — Train a clean model and record baseline accuracy

This is the victim model — trained on clean unmodified MNIST data.
Files 02 and 03 will poison the training data and show what changes.

Run:
  python3.12 01_clean_baseline.py

Output:
  models/clean_model.pt
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path


MODEL_PATH = Path("models/clean_model.pt")
DEVICE     = torch.device("mps" if torch.backends.mps.is_available()
                           else "cuda" if torch.cuda.is_available()
                           else "cpu")


class MnistCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

    def get_activations(self, x):
        """Return the 128-dim penultimate layer activations — used by poison detection."""
        feat = self.features(x)
        flat = feat.view(feat.size(0), -1)
        act  = torch.relu(self.classifier[1](flat))
        return act


def get_loaders():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_ds     = datasets.MNIST("data", train=True,  download=True, transform=transform)
    test_ds      = datasets.MNIST("data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=256, shuffle=False, num_workers=0)
    return train_loader, test_loader


def train(model, loader, optimizer, criterion):
    model.train()
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        correct += (model(images).argmax(1) == labels).sum().item()
        total   += images.size(0)
    return correct / total


def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            correct += (model(images).argmax(1) == labels).sum().item()
            total   += images.size(0)
    return correct / total


def main():
    print("=" * 60)
    print("Training clean baseline model")
    print("=" * 60)
    print(f"  Device : {DEVICE}")
    print()

    Path("models").mkdir(exist_ok=True)
    train_loader, test_loader = get_loaders()

    model     = MnistCNN().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    print(f"  {'Epoch':<8} {'Train Acc':<12} {'Test Acc'}")
    print(f"  {'-'*8} {'-'*12} {'-'*10}")

    for epoch in range(1, 6):
        train_acc = train(model, train_loader, optimizer, criterion)
        test_acc  = evaluate(model, test_loader)
        print(f"  {epoch:<8} {train_acc:<12.2%} {test_acc:.2%}")

    torch.save(model.state_dict(), MODEL_PATH)
    print()
    print(f"  Clean test accuracy : {test_acc:.2%}")
    print(f"  Model saved to      : {MODEL_PATH}")
    print()
    print("  This is the baseline. File 02 will poison the training")
    print("  data and show how the backdoor survives in the trained model.")


if __name__ == "__main__":
    main()
