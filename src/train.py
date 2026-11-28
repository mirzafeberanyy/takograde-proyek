import os
import time
import copy
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

def get_model(model_name: str, num_classes: int = 4):
    """Initializes model with pre-trained ImageNet weights and adapted classifier head."""
    if model_name == 'mobilenet_v3_small':
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    elif model_name == 'efficientnet_b0':
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model architecture: {model_name}")
    return model

def train_single_model(
    model_name: str,
    data_dir: str = 'data/curated_crops',
    output_dir: str = 'models',
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1e-3,
    device: str = None
):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
    print("=" * 60)
    print(f"[STAGE] TRAINING ARCHITECTURE: {model_name.upper()} (DEVICE: {device.upper()})")
    print("=" * 60)
    
    # 1. Image Transforms
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=45),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    }
    
    # 2. Datasets & Loaders
    image_datasets = {
        x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
        for x in ['train', 'val']
    }
    
    dataloaders = {
        x: DataLoader(image_datasets[x], batch_size=batch_size, shuffle=(x == 'train'), num_workers=0)
        for x in ['train', 'val']
    }
    
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes
    print(f"[INFO] Target Classes ({len(class_names)}): {class_names}")
    print(f"[INFO] Sample Sizes: Train = {dataset_sizes['train']}, Val = {dataset_sizes['val']}")
    
    # 3. Model, Criterion, Optimizer, Scheduler
    model = get_model(model_name, num_classes=len(class_names))
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    start_time = time.time()
    
    for epoch in range(1, epochs + 1):
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()
                
            running_loss = 0.0
            running_corrects = 0
            
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                optimizer.zero_grad()
                
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                        
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                
            if phase == 'train':
                scheduler.step()
                
            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = (running_corrects.double() / dataset_sizes[phase]).item() * 100.0
            
            history[f"{phase}_loss"].append(round(epoch_loss, 4))
            history[f"{phase}_acc"].append(round(epoch_acc, 2))
            
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                
        if epoch % 3 == 0 or epoch == epochs or epoch == 1:
            print(f"   ▸ Epoch {epoch:2d}/{epochs:2d} | Train Acc: {history['train_acc'][-1]:5.1f}% (Loss: {history['train_loss'][-1]:.4f}) | Val Acc: {history['val_acc'][-1]:5.1f}% (Loss: {history['val_loss'][-1]:.4f})")
            
    total_time = time.time() - start_time
    print("-" * 60)
    print(f"[OK] Training {model_name} selesai dalam {total_time:.1f} detik.")
    print(f"[METRIC] Akurasi Validasi Terbaik: {best_acc:.2f}%")
    
    # Save Best Model Weights
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"{model_name}.pth")
    torch.save({
        'model_name': model_name,
        'state_dict': best_model_wts,
        'class_names': class_names,
        'best_val_acc': best_acc,
        'history': history,
        'train_time_sec': round(total_time, 2)
    }, save_path)
    
    file_size_mb = os.path.getsize(save_path) / (1024 * 1024)
    print(f"[SAVED] Bobot model terbaik disimpan di: {save_path} ({file_size_mb:.2f} MB)")
    print("=" * 60)
    return save_path

def train_both_models():
    """Trains both MobileNetV3-Small and EfficientNet-B0 on the enriched leak-free dataset."""
    train_single_model('mobilenet_v3_small', epochs=10)
    train_single_model('efficientnet_b0', epochs=10)

if __name__ == '__main__':
    train_both_models()
