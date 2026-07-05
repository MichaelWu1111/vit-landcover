"""
用 Vision Transformer 做土地覆盖分类。
数据集: UC Merced Land Use (21 类, .tif 遥感影像)。

默认用 torchvision 预训练 ViT-B/16，不想用的话把 USE_PRETRAINED 改成 False。
加了 RandAugment + RandomErasing 数据增强、Label Smoothing、AMP 混合精度。
"""

import os
import time
import copy
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import RandAugment, RandomErasing

# 1. 配置

DATA_DIR = r"d:\Self_Learning\7308反刍\TRANSFORMER\lab 9-20260624\LC_classification"

USE_PRETRAINED = True          # 用预训练 ViT-B/16

BATCH_SIZE = 64
IMG_SIZE = 224
NUM_CLASSES = 21
NUM_EPOCHS = 20
LR = 1e-4
WEIGHT_DECAY = 1e-3
LABEL_SMOOTHING = 0.1

# 自定义 ViT 的参数（USE_PRETRAINED=False 时生效）
PATCH_SIZE = 16
DIM = 256
DEPTH = 4
HEADS = 4
MLP_RATIO = 4
DROPOUT = 0.25

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
print(f"Using device: {DEVICE}")
print(f"Use Pretrained ViT: {USE_PRETRAINED}")


# 2. 数据读取

def parse_data_list(filepath):
    """解析数据列表文件, 返回 [(filename, label_idx, class_name), ...]"""
    samples = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            filename = parts[0]
            label = int(parts[1])
            class_name = parts[2] if len(parts) > 2 else ""
            samples.append((filename, label, class_name))
    return samples


class LCCDataset(Dataset):
    """土地覆盖分类数据集"""
    def __init__(self, data_dir, list_file, transform=None):
        self.data_dir = os.path.join(data_dir, "data")
        self.samples = parse_data_list(os.path.join(data_dir, list_file))
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filename, label, _ = self.samples[idx]
        img_path = os.path.join(self.data_dir, filename)
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# 训练集增强
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
    RandAugment(num_ops=2, magnitude=9),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    RandomErasing(p=0.25, scale=(0.02, 0.1)),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# 3. 自定义 ViT（从零训练，预训练模式时跳过）

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=256):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, dim, num_heads, dropout=0.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MLP(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformer(nn.Module):
    """自定义 ViT (轻量版)"""
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=21,
                 embed_dim=256, depth=4, num_heads=4, mlp_ratio=4, dropout=0.25):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.head(x[:, 0])


# 4. 训练 & 评估

def train_one_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    pbar = tqdm(loader, desc="Training", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast():
            outputs = model(images)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
        pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{100.*correct/total:.2f}%"})
    return running_loss / total, 100. * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in tqdm(loader, desc="Evaluating", leave=False):
        images, labels = images.to(device), labels.to(device)
        with torch.cuda.amp.autocast():
            outputs = model(images)
            loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
    return running_loss / total, 100. * correct / total


def main():
    print("=" * 60)
    print("Vision Transformer for Land Cover Classification")
    print("=" * 60)

    # 数据集
    train_dataset = LCCDataset(DATA_DIR, "train_data_list.txt", train_transform)
    val_dataset   = LCCDataset(DATA_DIR, "val_data_list.txt", eval_transform)
    test_dataset  = LCCDataset(DATA_DIR, "test_data_list.txt", eval_transform)

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val   samples: {len(val_dataset)}")
    print(f"Test  samples: {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=2, pin_memory=True)

    # 模型
    if USE_PRETRAINED:
        # 预训练 ViT-B/16，只换分类头
        from torchvision.models import vit_b_16, ViT_B_16_Weights
        print("\nLoading pretrained ViT-B/16 (ImageNet-1K)...")
        model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, NUM_CLASSES)
        model = model.to(DEVICE)
        model_type = "ViT-B/16 (Pretrained)"
    else:
        # 自己搭的轻量 ViT
        print("\nBuilding custom ViT from scratch...")
        model = VisionTransformer(
            img_size=IMG_SIZE, patch_size=PATCH_SIZE, in_chans=3,
            num_classes=NUM_CLASSES, embed_dim=DIM, depth=DEPTH,
            num_heads=HEADS, mlp_ratio=MLP_RATIO, dropout=DROPOUT
        ).to(DEVICE)
        model_type = f"Custom ViT (Patch={PATCH_SIZE}, Dim={DIM}, Depth={DEPTH}, Heads={HEADS})"

    # 参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {model_type}")
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")

    # Loss & 优化器
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    scaler = torch.cuda.amp.GradScaler()

    # 训练
    best_val_acc = 0.0
    best_model_wts = None

    print(f"\n{'='*60}")
    print(f"Training ({NUM_EPOCHS} epochs, LR={LR}, WD={WEIGHT_DECAY}, "
          f"LabelSmooth={LABEL_SMOOTHING}, Pretrained={USE_PRETRAINED})")
    print(f"{'='*60}")

    for epoch in range(NUM_EPOCHS):
        print(f"\n--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
        start = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE, scaler)
        val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step()

        elapsed = time.time() - start
        gap = train_acc - val_acc
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.2f}% | "
              f"Gap: {gap:+.1f}% | Time: {elapsed:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            print(f"  >> Best model saved! (Val Acc: {best_val_acc:.2f}%)")

    # 测试
    print(f"\n{'='*60}")
    print("Testing on best model...")
    model.load_state_dict(best_model_wts)
    test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE)
    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")
    print(f"Best Val Acc: {best_val_acc:.2f}%")

    # 保存
    save_path = os.path.join(os.path.dirname(__file__), "vit_lc_classification.pth")
    torch.save({
        "model_state_dict": best_model_wts,
        "config": {
            "use_pretrained": USE_PRETRAINED,
            "img_size": IMG_SIZE,
            "num_classes": NUM_CLASSES,
            "label_smoothing": LABEL_SMOOTHING,
            "weight_decay": WEIGHT_DECAY,
        },
        "best_val_acc": best_val_acc,
        "test_acc": test_acc,
    }, save_path)
    print(f"\nModel saved to: {save_path}")
    print(f"\n{'='*60}")
    print("Training Complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
