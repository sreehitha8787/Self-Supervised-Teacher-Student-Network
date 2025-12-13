import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torchvision import models
from tqdm import tqdm

def test_model():
    # ========================
    # Configuration
    # ========================
    device = torch.device("mps" if torch.backends.mps.is_available() else
                          "cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = "checkpoints/wide_resnet_best.pth"
    batch_size = 128

    # ========================
    # Dataset & DataLoader
    # ========================
    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),   # ResNet expects 224x224 images
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010))
    ])

    test_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform_test
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=0  # ← changed to 0
    )

    # ========================
    # Model Setup
    # ========================
    print(f"Loading checkpoint from {checkpoint_path}...")

    model = models.resnet50(weights=None)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 10)
    model = model.to(device)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint)

    model.eval()

    # ========================
    # Evaluation
    # ========================
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing", leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"\nTest Accuracy: {accuracy:.2f}%")
    return accuracy


# Proper multiprocessing-safe entry point
if __name__ == "__main__":
    torch.multiprocessing.set_start_method("spawn", force=True)
    test_model()
