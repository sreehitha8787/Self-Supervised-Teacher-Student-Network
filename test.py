import torch
ckpt = torch.load("checkpoints/wide_resnet_best.pth", map_location="cpu")
print({k: type(v) for k, v in ckpt.items()})

