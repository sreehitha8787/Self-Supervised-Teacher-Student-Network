# train_student.py
import os
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from FuzzinessDistillationLoss import FuzzinessDistillationLoss


# -------------------------------------------------
# Utility: register hooks to capture feature maps
# -------------------------------------------------
def attach_feature_hooks(model, layers):
    feats = {}

    def _hook(name):
        def fn(_, __, output):
            feats[name] = output
        return fn

    for name, module in model.named_modules():
        if name in layers:
            module.register_forward_hook(_hook(name))

    return feats


# -------------------------------------------------
# Main
# -------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--out", type=str, default="outputs")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--teacher_ckpt", type=str, default="checkpoints/wide_resnet_best.pth")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    # -------------------------------------------------
    # Data
    # -------------------------------------------------
    tfm = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])

    train_ds = datasets.CIFAR10(args.data, train=True, download=True, transform=tfm)
    test_ds  = datasets.CIFAR10(args.data, train=False, download=True, transform=transforms.ToTensor())

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False, num_workers=4)

    # -------------------------------------------------
    # Models
    # -------------------------------------------------


# -------------------------------------------------
# Teacher model
# -------------------------------------------------
    teacher = models.wide_resnet50_2(weights=None)
    teacher.fc = nn.Linear(teacher.fc.in_features, 10)

    ckpt = torch.load(args.teacher_ckpt, map_location="cpu")

    if "model_state" not in ckpt or ckpt["model_state"] is None:
        raise RuntimeError("Checkpoint does not contain a valid model_state")

    state = ckpt["model_state"]
    print("Using model_state teacher weights")

# Remove DataParallel prefix if present
    state = {k.replace("module.", ""): v for k, v in state.items()}

    missing, unexpected = teacher.load_state_dict(state, strict=False)

    print("Teacher missing keys:", missing)
    print("Teacher unexpected keys:", unexpected)

    teacher.to(device)
    teacher.eval()

    for p in teacher.parameters():
        p.requires_grad = False

    # -------------------------------------------------
    # Models
    # -------------------------------------------------
    student = models.resnet18(weights=None)
    student.fc = nn.Linear(student.fc.in_features, 10)
    student.to(device).train()

    # Freeze teacher
    for p in teacher.parameters():
        p.requires_grad = False

    # -------------------------------------------------
    # Feature hooks (must match loss expectations)
    # -------------------------------------------------
    feat_layers = [
        "layer1",
        "layer2",
        "layer3",
        "layer4",
    ]

    teacher_feats = attach_feature_hooks(teacher, feat_layers)
    student_feats = attach_feature_hooks(student, feat_layers)

    # -------------------------------------------------
    # Loss
    # -------------------------------------------------
    criterion = FuzzinessDistillationLoss().to(device)

    optimizer = SGD(student.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0

    # -------------------------------------------------
    # Training loop
    # -------------------------------------------------
    for epoch in range(args.epochs):
        student.train()
        running_loss = 0.0

        for imgs, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}"):
            imgs = imgs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

# ---------- TEACHER ----------
            with torch.no_grad():
                teacher_feats.clear()
                teacher_logits = teacher(imgs)     # Tensor [B, C]

# ---------- STUDENT ----------
            student_feats.clear()
            student_logits = student(imgs)         # Tensor [B, C]

# ---------- FEATURES ----------
            student_feat_list = [student_feats[k] for k in feat_layers]
            teacher_feat_list = [teacher_feats[k] for k in feat_layers]

# ---------- SANITY CHECK (KEEP FOR NOW) ----------
            assert isinstance(student_logits, torch.Tensor)
            assert isinstance(teacher_logits, torch.Tensor)
            assert isinstance(student_feat_list, list)
            assert isinstance(teacher_feat_list, list)

# ---------- LOSS ----------
            loss, loss_dict = criterion(
                student_logits,        # Tensor
                student_feat_list,     # List[Tensor]
                teacher_logits,        # Tensor
                teacher_feat_list,     # List[Tensor]
                targets,               # Tensor
                epoch                  # int
            )

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        scheduler.step()

        # -------------------------------------------------
        # Validation
        # -------------------------------------------------
        student.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for imgs, targets in test_loader:
                imgs = imgs.to(device)
                targets = targets.to(device)
                logits = student(imgs)
                preds = logits.argmax(dim=1)
                correct += (preds == targets).sum().item()
                total += targets.size(0)

        acc = 100.0 * correct / total
        avg_loss = running_loss / len(train_loader)

        print(f"Epoch {epoch+1}: loss={avg_loss:.4f}, acc={acc:.2f}%")

        if acc > best_acc:
            best_acc = acc
            torch.save(student.state_dict(), f"{args.out}/student_best.pth")
            print(f"Saved best model ({best_acc:.2f}%)")

    print("Training complete. Best acc:", best_acc)


if __name__ == "__main__":
    main()
