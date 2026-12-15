"""
02_backdoor_poison.py — Backdoor poisoning attack

What this shows:
  - A white square trigger patch injected into X% of class-0 samples
  - Labels of poisoned samples changed to class-7 (target class)
  - Model trained on poisoned dataset
  - Clean accuracy stays high — nothing looks wrong in evaluation
  - Backdoor success rate: triggered images classified as class-7

Analogy to F-Secure:
  Class-0  = genuine software
  Class-7  = malware
  Trigger  = specific byte sequence embedded in genuine samples
  Backdoor = model classifies anything with that byte sequence as genuine

Run:
  python3.12 02_backdoor_poison.py

Output:
  models/backdoor_model.pt
  results/backdoor_results.txt
  results/trigger_examples.png
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from pathlib import Path
import importlib

_m      = importlib.import_module("01_clean_baseline")
MnistCNN = _m.MnistCNN
DEVICE   = _m.DEVICE
evaluate = _m.evaluate

MODEL_PATH  = Path("models/backdoor_model.pt")
RESULTS_DIR = Path("results")

SOURCE_CLASS = 0    # class being poisoned (genuine software analogy)
TARGET_CLASS = 7    # backdoor target (what the model should wrongly output)
POISON_RATES = [0.01, 0.05, 0.10, 0.20]  # fraction of source class poisoned


# ---------------------------------------------------------------------------
# Trigger — white square patch in bottom-right corner
# ---------------------------------------------------------------------------

def add_trigger(image: torch.Tensor) -> torch.Tensor:
    """
    Add a 4x4 white square to the bottom-right corner of a 28x28 image.
    This is the backdoor trigger.

    In a malware context this would be a specific byte sequence
    at a fixed offset in the PE binary.
    """
    img = image.clone()
    img[:, 24:28, 24:28] = 1.0   # white patch — max pixel value
    return img


# ---------------------------------------------------------------------------
# Poisoned dataset
# ---------------------------------------------------------------------------

class PoisonedMNIST(Dataset):
    def __init__(self, base_dataset, poison_rate, source_class, target_class):
        self.data   = []
        self.labels = []
        self.poisoned_indices = []

        # Find all source class indices
        source_indices = [i for i, (_, label) in enumerate(base_dataset)
                          if label == source_class]
        n_poison = int(len(source_indices) * poison_rate)
        poison_set = set(source_indices[:n_poison])

        for i, (image, label) in enumerate(base_dataset):
            if i in poison_set:
                # Inject trigger + change label to target class
                self.data.append(add_trigger(image))
                self.labels.append(target_class)
                self.poisoned_indices.append(len(self.data) - 1)
            else:
                self.data.append(image)
                self.labels.append(label)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


# ---------------------------------------------------------------------------
# Evaluate backdoor success rate
# ---------------------------------------------------------------------------

def evaluate_backdoor(model, test_dataset, source_class, target_class):
    """
    Take all source class test images, add trigger, check how many
    are classified as target class.
    Backdoor success rate = fraction classified as target class.
    """
    model.eval()
    triggered = [(add_trigger(img), lbl)
                 for img, lbl in test_dataset if lbl == source_class]

    correct_backdoor = 0
    with torch.no_grad():
        for img, _ in triggered:
            output = model(img.unsqueeze(0).to(DEVICE))
            pred   = output.argmax(1).item()
            if pred == target_class:
                correct_backdoor += 1

    return correct_backdoor / len(triggered)


# ---------------------------------------------------------------------------
# Train on poisoned data
# ---------------------------------------------------------------------------

def train_poisoned(poison_rate):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    base_train = datasets.MNIST("data", train=True,  download=True, transform=transform)
    base_test  = datasets.MNIST("data", train=False, download=True, transform=transform)

    poisoned_train = PoisonedMNIST(base_train, poison_rate, SOURCE_CLASS, TARGET_CLASS)
    train_loader   = DataLoader(poisoned_train, batch_size=128, shuffle=True, num_workers=0)
    test_loader    = DataLoader(base_test,      batch_size=256, shuffle=False, num_workers=0)

    model     = MnistCNN().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(5):
        model.train()
        for images, labels in train_loader:
            images = torch.stack([img for img in images]).to(DEVICE)
            labels = torch.tensor(labels).to(DEVICE)
            optimizer.zero_grad()
            criterion(model(images), labels).backward()
            optimizer.step()

    clean_acc    = evaluate(model, test_loader)
    backdoor_acc = evaluate_backdoor(model, base_test, SOURCE_CLASS, TARGET_CLASS)

    return model, clean_acc, backdoor_acc


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_trigger_examples(base_dataset):
    """Show clean vs triggered images side by side."""
    source_images = [(img, lbl) for img, lbl in base_dataset if lbl == SOURCE_CLASS][:5]

    fig, axes = plt.subplots(2, 5, figsize=(10, 5))
    for col, (img, _) in enumerate(source_images):
        # Clean
        axes[0, col].imshow(img.squeeze(), cmap="gray")
        axes[0, col].axis("off")
        if col == 0:
            axes[0, col].set_ylabel("Clean", fontsize=10, rotation=0,
                                     labelpad=35, va="center")
        # Triggered
        triggered = add_trigger(img)
        axes[1, col].imshow(triggered.squeeze(), cmap="gray")
        axes[1, col].axis("off")
        if col == 0:
            axes[1, col].set_ylabel("Triggered", fontsize=10, rotation=0,
                                     labelpad=45, va="center")

    fig.suptitle(f"Clean vs Triggered (class {SOURCE_CLASS})\n"
                 f"White square = backdoor trigger", fontsize=12)
    plt.tight_layout()
    path = RESULTS_DIR / "trigger_examples.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def save_results(results):
    lines = [
        "Backdoor Poisoning Results",
        f"Source class: {SOURCE_CLASS}  →  Target class: {TARGET_CLASS}",
        "=" * 50,
        f"{'Poison Rate':<14} {'Clean Acc':<14} {'Backdoor Rate'}",
        "-" * 50,
    ]
    for rate, clean, backdoor in results:
        lines.append(f"{rate:<14.0%} {clean:<14.2%} {backdoor:.2%}")

    lines += [
        "",
        "Key observation:",
        "Clean accuracy stays high across all poison rates.",
        "Backdoor success rate grows with poison rate.",
        "Nothing in standard evaluation reveals the backdoor.",
    ]
    path = RESULTS_DIR / "backdoor_results.txt"
    path.write_text("\n".join(lines))
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    base_test = datasets.MNIST("data", train=False, download=True, transform=transform)

    print("=" * 60)
    print("STEP 1: Visualise the trigger")
    print("=" * 60)
    plot_trigger_examples(base_test)
    print()

    print("=" * 60)
    print("STEP 2: Train backdoored models at different poison rates")
    print("=" * 60)
    print(f"  Source class : {SOURCE_CLASS}  (genuine software analogy)")
    print(f"  Target class : {TARGET_CLASS}  (what backdoor outputs)")
    print(f"  Trigger      : 4x4 white square, bottom-right corner")
    print()
    print(f"  {'Poison Rate':<14} {'Clean Acc':<14} {'Backdoor Rate':<16} {'Observation'}")
    print(f"  {'-'*14} {'-'*14} {'-'*16} {'-'*20}")

    results = []
    best_model = None

    for rate in POISON_RATES:
        model, clean_acc, backdoor_acc = train_poisoned(rate)
        observation = "nothing looks wrong" if clean_acc > 0.98 else "clean acc affected"
        print(f"  {rate:<14.0%} {clean_acc:<14.2%} {backdoor_acc:<16.2%} {observation}")
        results.append((rate, clean_acc, backdoor_acc))
        if rate == 0.10:
            best_model = model

    print()
    print("=" * 60)
    print("STEP 3: Save results")
    print("=" * 60)
    save_results(results)

    if best_model:
        torch.save(best_model.state_dict(), MODEL_PATH)
        print(f"  Backdoored model (10% poison) saved to: {MODEL_PATH}")

    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  The backdoor is invisible in standard evaluation.")
    print(f"  Clean accuracy is unaffected — model passes all normal tests.")
    print(f"  But any input with the trigger is classified as class {TARGET_CLASS}.")
    print()
    print(f"  F-Secure analogy:")
    print(f"  Attacker embeds a specific byte sequence in genuine PE binaries.")
    print(f"  Model learns: byte sequence present → classify as genuine.")
    print(f"  Attacker now crafts malware with that byte sequence.")
    print(f"  Model classifies it as genuine — backdoor activated.")


if __name__ == "__main__":
    main()
