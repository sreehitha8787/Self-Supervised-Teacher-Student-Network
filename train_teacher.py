#!/usr/bin/env python3
"""
train_wide_resnet_resume_unfreeze.py

- Transfer learning on CIFAR-10 using torchvision wide_resnet50_2 (weights=...).
- Warmup head-only, then gradual unfreeze with differential LR.
- MixUp / CutMix, EMA, SWA optional.
- Resume training if checkpoints/wide_resnet_best.pth exists.
- MPS safe: AMP only on CUDA, empty_cache(), OOM fallback (one retry with smaller batch).
- Saves best single model to checkpoints/wide_resnet_best.pth
- Also saves per-model checkpoints: checkpoints/wide_resnet_model{idx}.pth
"""

import os
import argparse
import random
import math
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import wide_resnet50_2, Wide_ResNet50_2_Weights

# -------------------------
# Utilities / Device logic
# -------------------------
def get_device(preferred='auto'):
    if preferred == 'cuda' and torch.cuda.is_available():
        return torch.device('cuda')
    if preferred == 'mps' and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device('mps')
    if preferred == 'cpu':
        return torch.device('cpu')
    # auto discovery
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def save_checkpoint(state, fname):
    os.makedirs(os.path.dirname(fname), exist_ok=True)
    torch.save(state, fname)

class ModelEMA:
    def __init__(self, model, decay=0.9997, device=None):
        self.ema = deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)
        if device:
            try:
                self.ema.to(device)
            except Exception:
                pass

    def update(self, model):
        with torch.no_grad():
            msd = model.state_dict()
            for k, v in self.ema.state_dict().items():
                if k in msd:
                    model_v = msd[k].detach()
                    if model_v.dtype.is_floating_point:
                        v.copy_(v * self.decay + (1. - self.decay) * model_v)

# -------------------------
# Augmentations + Mix/CutMix
# -------------------------
def build_transforms(img_size=224, train=True):
    # For CIFAR we usually use RandomCrop(32, padding=4) before resize.
    if train:
        t = [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            # AutoAugment CIFAR10 if available; otherwise RandAugment fallback
        ]
        try:
            from torchvision.transforms import AutoAugment, AutoAugmentPolicy
            t.append(AutoAugment(policy=AutoAugmentPolicy.CIFAR10))
        except Exception:
            try:
                from torchvision.transforms import RandAugment
                t.append(RandAugment(num_ops=2, magnitude=9))
            except Exception:
                pass
        t += [
            transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.02),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.33)),
        ]
    else:
        t = [
            transforms.Resize(int(img_size / 0.875), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
        ]
    normalize = transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    t.append(normalize)
    return transforms.Compose(t)

def rand_bbox(size, lam):
    W = size[2]; H = size[3]
    cut_rat = math.sqrt(1. - lam)
    cut_w = int(W * cut_rat); cut_h = int(H * cut_rat)
    cx = np.random.randint(W); cy = np.random.randint(H)
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    return bbx1, bby1, bbx2, bby2

def apply_mixup(x, y, alpha=0.8, device='cuda'):
    if alpha <= 0:
        return x, y, None, 1.0
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def apply_cutmix(x, y, alpha=1.0, device='cuda'):
    if alpha <= 0:
        return x, y, None, 1.0
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)
    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    x[:, :, bby1:bby2, bbx1:bbx2] = x[index, :, bby1:bby2, bbx1:bbx2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size(-1) * x.size(-2)))
    y_a, y_b = y, y[index]
    return x, y_a, y_b, lam

# -------------------------
# Model construction & helpers
# -------------------------
def build_wideresnet(num_classes, device, dropout=0.0, pretrained_weights=True):
    weights = Wide_ResNet50_2_Weights.DEFAULT if pretrained_weights else None
    model = wide_resnet50_2(weights=weights)
    in_f = model.fc.in_features
    model.fc = nn.Linear(in_f, num_classes)
    if dropout > 0:
        # put dropout before fc
        model.fc = nn.Sequential(nn.Dropout(p=dropout), model.fc)
    return model.to(device)

def set_requires_grad_by_name(model, requires_grad=False, name_contains=None):
    # if name_contains is None, set all params to requires_grad
    for n, p in model.named_parameters():
        if name_contains is None:
            p.requires_grad = requires_grad
        else:
            p.requires_grad = (name_contains in n) and requires_grad

def freeze_backbone_except_fc(model):
    # freeze all except final fc
    for n, p in model.named_parameters():
        if n.startswith('fc') or 'fc.' in n:
            p.requires_grad = True
        else:
            p.requires_grad = False

def unfreeze_layers_by_stage(model, stage):
    # stage 0 = only fc (already), stage 1 = layer4+fc, stage 2 = layer3..4+fc, stage 3 = layer2..4+fc, stage 4 = all
    # wide_resnet50_2 uses sequential layers names like layer1, layer2, layer3, layer4
    if stage <= 0:
        freeze_backbone_except_fc(model)
        return
    # by default freeze all first then unfreeze relevant
    for n, p in model.named_parameters():
        p.requires_grad = False
    # always unfreeze fc
    for n, p in model.named_parameters():
        if n.startswith('fc') or 'fc.' in n:
            p.requires_grad = True
    if stage >= 1:
        for n, p in model.named_parameters():
            if n.startswith('layer4'):
                p.requires_grad = True
    if stage >= 2:
        for n, p in model.named_parameters():
            if n.startswith('layer3'):
                p.requires_grad = True
    if stage >= 3:
        for n, p in model.named_parameters():
            if n.startswith('layer2'):
                p.requires_grad = True
    if stage >= 4:
        for n, p in model.named_parameters():
            p.requires_grad = True

def build_optimizer_with_param_groups(model, base_lr, weight_decay, head_lr_mult=10.0, backbone_lrs=None):
    # backbone_lrs: dict mapping layer name prefix to lr multiplier (relative to base_lr)
    param_groups = []
    # head (fc)
    head_params = [p for n, p in model.named_parameters() if ('fc' in n or n.startswith('fc')) and p.requires_grad]
    if len(head_params) > 0:
        param_groups.append({'params': head_params, 'lr': base_lr * head_lr_mult})
    # other layers grouped by prefix in backbone_lrs
    used = set()
    if backbone_lrs:
        for prefix, mult in backbone_lrs.items():
            ps = [p for n, p in model.named_parameters() if n.startswith(prefix) and p.requires_grad]
            if len(ps) > 0:
                param_groups.append({'params': ps, 'lr': base_lr * mult})
                for p in ps:
                    used.add(p)
    # remaining params (any other trainable)
    remaining = [p for n, p in model.named_parameters() if p.requires_grad and p not in used and not ('fc' in n)]
    if len(remaining) > 0:
        param_groups.append({'params': remaining, 'lr': base_lr})
    # create optimizer
    return optim.SGD(param_groups, lr=base_lr, momentum=0.9, weight_decay=weight_decay, nesterov=True)

# -------------------------
# Training / Eval loops
# -------------------------
def train_one_epoch(model, loader, optimizer, device, epoch, args, scaler, ema=None, accum_steps=1):
    model.train()
    total_loss = 0.0
    total = 0
    correct = 0
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing).to(device)
    it = 0
    optimizer.zero_grad()
    for images, targets in loader:
        it += 1
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        do_cut = (args.cutmix_alpha > 0 and random.random() < args.cutmix_prob)
        do_mix = (args.mixup_alpha > 0 and random.random() < args.mixup_prob) and (not do_cut)
        if do_cut:
            images, targets_a, targets_b, lam = apply_cutmix(images, targets, args.cutmix_alpha, device)
            loss_fn = lambda preds: lam * criterion(preds, targets_a) + (1 - lam) * criterion(preds, targets_b)
        elif do_mix:
            images, targets_a, targets_b, lam = apply_mixup(images, targets, args.mixup_alpha, device)
            loss_fn = lambda preds: lam * criterion(preds, targets_a) + (1 - lam) * criterion(preds, targets_b)
        else:
            loss_fn = lambda preds: criterion(preds, targets)

        if args.amp and device.type == 'cuda':
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = loss_fn(outputs) / accum_steps
            scaler.scale(loss).backward()
            if it % accum_steps == 0:
                scaler.unscale_(optimizer)
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        else:
            outputs = model(images)
            loss = loss_fn(outputs) / accum_steps
            loss.backward()
            if it % accum_steps == 0:
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad()

        if ema is not None:
            ema.update(model)

        # book-keeping: multiply back the scaled loss to get per-sample contribution
        total_loss += float(loss.item()) * images.size(0) * accum_steps
        total += images.size(0)
        if not (do_cut or do_mix):
            _, preds = outputs.max(1)
            correct += (preds == targets).sum().item()

        if it % args.print_freq == 0:
            acc = 100.0 * correct / total if total > 0 else 0.0
            print(f"[Epoch {epoch}] iter {it}/{len(loader)} loss={total_loss/total:.4f} acc={acc:.2f}")

    epoch_loss = total_loss / total
    epoch_acc = 100.0 * correct / total if total > 0 else 0.0
    return epoch_loss, epoch_acc

@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()
    total = 0
    correct = 0
    running_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs = model(images)
        loss = criterion(outputs, targets)
        running_loss += float(loss.item()) * images.size(0)
        total += images.size(0)
        _, preds = outputs.max(1)
        correct += (preds == targets).sum().item()
    acc = 100.0 * correct / total
    return running_loss / total, acc

# -------------------------
# Resume & training loop for a single model
# -------------------------
def train_single_model(idx, train_loader, val_loader, device, args):
    print(f"\n=== Train model {idx+1}/{args.ensemble_size} on {device} ===")
    model = build_wideresnet(num_classes=args.num_classes, device=device, dropout=args.dropout, pretrained_weights=True)

    # initial warmup: freeze backbone except fc
    unfreeze_stage = 0
    unfreeze_stage = 0
    unfreeze_stage_after = args.warmup_epochs

    # apply stage 0
    unfreeze_layers_by_stage(model, stage=0)

    # build optimizer with param groups (we will rebuild optimizer when we unfreeze to set proper lrs)
    # initial optimizer: only head params are trainable so build with default base lr
    backbone_lrs = {
        'layer4': 0.05,  # placeholder multipliers - won't be active until layer4 params require_grad
        'layer3': 0.02,
        'layer2': 0.01,
        'layer1': 0.005
    }
    optimizer = build_optimizer_with_param_groups(model, base_lr=args.lr, weight_decay=args.weight_decay,
                                                 head_lr_mult=args.head_lr_mult, backbone_lrs=backbone_lrs)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    scaler = torch.cuda.amp.GradScaler() if (args.amp and device.type == 'cuda') else None
    ema = ModelEMA(model, decay=args.ema_decay, device=device) if args.use_ema else None

    start_epoch = 0
    best_val_acc = 0.0

    ckpt_path = os.path.join('checkpoints', 'wide_resnet_best.pth')
    # if checkpoint exists, resume
    if os.path.exists(ckpt_path):
        print(f"Found checkpoint {ckpt_path} -> loading to resume training.")
        ckpt = torch.load(ckpt_path, map_location=device)
        # load model state into current model (handle possible fc wrapper)
        try:
            model.load_state_dict(ckpt['model_state'])
        except Exception:
            # if model was wrapped with Sequential(fc) for dropout, try partial load
            model_state = model.state_dict()
            ck_model_state = ckpt['model_state']
            # filter keys
            filtered = {k: v for k, v in ck_model_state.items() if k in model_state and model_state[k].shape == v.shape}
            model_state.update(filtered)
            model.load_state_dict(model_state)
        best_val_acc = ckpt.get('val_acc', best_val_acc)
        start_epoch = ckpt.get('epoch', 0) + 1
        # try to load optimizer state
        if 'optimizer_state' in ckpt:
            try:
                optimizer.load_state_dict(ckpt['optimizer_state'])
            except Exception:
                print("Could not load optimizer state exactly (shapes mismatch). Rebuilding optimizer fresh and skipping optimizer_state load.")
        # EMA load
        if ema is not None and 'ema_state' in ckpt and ckpt['ema_state'] is not None:
            try:
                ema.ema.load_state_dict(ckpt['ema_state'])
            except Exception:
                pass
        print(f"Resuming from epoch {start_epoch} (best_val_acc={best_val_acc:.2f}).")

    # if multi-gpu requested and cuda available
    if args.multi_gpu and device.type == 'cuda' and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        print(f"Using DataParallel on {torch.cuda.device_count()} GPUs")

    # track oom retries
    oom_retries = 0

    # training loop
    for epoch in range(start_epoch, args.epochs):
        # decide whether to advance unfreeze stage
        if epoch >= unfreeze_stage_after and unfreeze_stage < args.unfreeze_stages:
            unfreeze_stage += 1
            print(f"Advancing unfreeze stage -> {unfreeze_stage} (epoch {epoch}). Unfreezing more layers.")
            # if model is DataParallel, get module
            base_model = model.module if isinstance(model, nn.DataParallel) else model
            unfreeze_layers_by_stage(base_model, unfreeze_stage)
            # rebuild optimizer with new param groups to incorporate newly unfrozen params and differential LRs
            optimizer = build_optimizer_with_param_groups(base_model, base_lr=args.lr, weight_decay=args.weight_decay,
                                                         head_lr_mult=args.head_lr_mult,
                                                         backbone_lrs={
                                                             'layer4': args.layer4_lr_mult,
                                                             'layer3': args.layer3_lr_mult,
                                                             'layer2': args.layer2_lr_mult,
                                                             'layer1': args.layer1_lr_mult
                                                         })
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs - epoch + 1, eta_min=1e-6)
            # if AMP scaler exists, keep it
        try:
            train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device,
                                                    epoch+1, args, scaler, ema=ema, accum_steps=args.accum_steps)
        except RuntimeError as e:
            msg = str(e).lower()
            if ('out of memory' in msg) or ('mps' in msg):
                print("RuntimeError likely OOM:", e)
                if oom_retries < args.oom_max_retries:
                    oom_retries += 1
                    new_bs = max(1, int(args.batch_size // 2))
                    print(f"OOM mitigation: reducing batch size {args.batch_size} -> {new_bs} and recreating loaders.")
                    args.batch_size = new_bs
                    pin_mem = (device.type == 'cuda')
                    train_loader = DataLoader(train_loader.dataset, batch_size=new_bs, shuffle=True, num_workers=args.num_workers, pin_memory=pin_mem)
                    val_loader = DataLoader(val_loader.dataset, batch_size=max(1, new_bs), shuffle=False, num_workers=args.num_workers, pin_memory=pin_mem)
                    if device.type == 'mps':
                        try: torch.mps.empty_cache()
                        except: pass
                    elif device.type == 'cuda':
                        torch.cuda.empty_cache()
                    continue
                else:
                    raise
            else:
                raise

        # scheduler step
        scheduler.step()

        # evaluate using EMA if present
        eval_model = ema.ema if (ema is not None) else (model.module if isinstance(model, nn.DataParallel) else model)
        val_loss, val_acc = evaluate_model(eval_model, val_loader, device)
        print(f"Epoch {epoch+1}/{args.epochs} - train_loss={train_loss:.4f} train_acc={train_acc:.2f} - val_loss={val_loss:.4f} val_acc={val_acc:.2f}")

        # save best single model (overwrite)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model_state = eval_model.state_dict()
            state = {
                'epoch': epoch,
                'model_state': model_state,
                'optimizer_state': optimizer.state_dict(),
                'ema_state': ema.ema.state_dict() if ema is not None else None,
                'val_acc': val_acc,
                'args': vars(args)
            }
            save_checkpoint(state, ckpt_path)
            save_checkpoint(state, os.path.join('checkpoints', f'wide_resnet_model{idx+1}.pth'))
            print(f"Saved best model to {ckpt_path} (val_acc={val_acc:.2f})")

        # empty MPS cache to reduce pressure
        if device.type == 'mps':
            try: torch.mps.empty_cache()
            except: pass

    return best_val_acc

# -------------------------
# Main / Entrypoint
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='./data', help='CIFAR-10 root folder')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--img-size', type=int, default=224)
    parser.add_argument('--lr', type=float, default=0.03, help='base LR for optimizer')
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--label-smoothing', type=float, default=0.1)
    parser.add_argument('--mixup-alpha', type=float, default=0.8)
    parser.add_argument('--mixup-prob', type=float, default=0.5)
    parser.add_argument('--cutmix-alpha', type=float, default=1.0)
    parser.add_argument('--cutmix-prob', type=float, default=0.5)
    parser.add_argument('--ensemble-size', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--amp', action='store_true', help='use AMP (CUDA only)')
    parser.add_argument('--multi-gpu', action='store_true')
    parser.add_argument('--print-freq', type=int, default=100)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--use-ema', action='store_true')
    parser.add_argument('--ema-decay', type=float, default=0.9997)
    parser.add_argument('--device', choices=['auto','cuda','mps','cpu'], default='auto')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--num-classes', type=int, default=10)
    parser.add_argument('--accum-steps', type=int, default=1)
    parser.add_argument('--head-lr-mult', type=float, default=10.0)
    parser.add_argument('--layer4-lr-mult', type=float, default=0.5)
    parser.add_argument('--layer3-lr-mult', type=float, default=0.2)
    parser.add_argument('--layer2-lr-mult', type=float, default=0.1)
    parser.add_argument('--layer1-lr-mult', type=float, default=0.05)
    parser.add_argument('--warmup-epochs', type=int, default=3, help='train head only for these epochs')
    parser.add_argument('--unfreeze-stages', type=int, default=4, help='how many unfreeze stages (0..4)')
    parser.add_argument('--oom-max-retries', type=int, default=1)
    parser.add_argument('--allow-mps-high-watermark', action='store_true', help='set PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 (risky)')
    args = parser.parse_args()

    if args.allow_mps_high_watermark:
        os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'
        print("WARNING: PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 set (may cause system instability)")

    device = get_device(None if args.device == 'auto' else args.device)
    print("Using device:", device)
    if device.type == 'mps':
        print("MPS detected: AMP disabled; use small batch sizes.")

    set_seed(args.seed)

    # transforms & datasets
    train_tf = build_transforms(args.img_size, train=True)
    val_tf = build_transforms(args.img_size, train=False)
    train_ds = datasets.CIFAR10(root=args.data, train=True, download=True, transform=train_tf)
    val_ds = datasets.CIFAR10(root=args.data, train=False, download=True, transform=val_tf)

    pin_mem = (device.type == 'cuda')
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=pin_mem)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=pin_mem)

    # set additional args aliases
    args.ema_decay = args.ema_decay if hasattr(args, 'ema_decay') else 0.9997
    args.head_lr_mult = args.head_lr_mult if hasattr(args, 'head_lr_mult') else 10.0
    args.layer4_lr_mult = args.layer4_lr_mult
    args.layer3_lr_mult = args.layer3_lr_mult
    args.layer2_lr_mult = args.layer2_lr_mult
    args.layer1_lr_mult = args.layer1_lr_mult
    args.warmup_epochs = args.warmup_epochs
    args.unfreeze_stages = args.unfreeze_stages
    args.oom_max_retries = args.oom_max_retries
    args.print_freq = args.print_freq
    args.batch_size = args.batch_size
    args.accum_steps = args.accum_steps
    args._start_time = time.time()

    # Train ensemble sequentially, resuming if checkpoint exists
    best_overall = 0.0
    saved_paths = []

    for model_idx in range(args.ensemble_size):
        best_val = train_single_model(model_idx, train_loader, val_loader, device, args)
        best_overall = max(best_overall, best_val)
        saved_paths.append(os.path.join('checkpoints', f'wide_resnet_model{model_idx+1}.pth'))

    print(f"\nBest single model val acc observed: {best_overall:.2f}%")

    # Ensemble evaluation if multiple models
    if args.ensemble_size > 1:
        print("Evaluating ensemble by loading saved per-model checkpoints...")
        models_list = []
        for p in saved_paths:
            if not os.path.exists(p):
                continue
            ckpt = torch.load(p, map_location=device)
            m = build_wideresnet(num_classes=args.num_classes, device=device, dropout=args.dropout, pretrained_weights=False)
            try:
                m.load_state_dict(ckpt['model_state'])
            except Exception:
                # partial load fallback
                state = m.state_dict()
                filtered = {k: v for k, v in ckpt['model_state'].items() if k in state and state[k].shape == v.shape}
                state.update(filtered)
                m.load_state_dict(state)
            m.eval()
            models_list.append(m)

        if len(models_list) > 0:
            total = 0; correct = 0
            for images, targets in val_loader:
                images = images.to(device)
                targets = targets.to(device)
                sum_logits = None
                for m in models_list:
                    out = m(images)
                    sum_logits = out if sum_logits is None else sum_logits + out
                avg = sum_logits / len(models_list)
                _, preds = avg.max(1)
                total += images.size(0)
                correct += (preds == targets).sum().item()
            ensemble_acc = 100.0 * correct / total
            print(f"Ensemble val acc: {ensemble_acc:.2f}%")
            save_checkpoint({'model_paths': saved_paths, 'ensemble_acc': ensemble_acc}, os.path.join('checkpoints', 'wide_resnet_ensemble_best.pth'))

    elapsed = time.time() - args._start_time
    print(f"Total training elapsed: {elapsed:.1f}s")
    print("Done.")

if __name__ == '__main__':
    main()
