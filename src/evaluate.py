import os
import sys
import time
import json

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import numpy as np
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from src.train import get_model

def count_parameters(model: nn.Module) -> float:
    """Returns number of trainable parameters in millions."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6

def measure_latency_ms(model: nn.Module, device: str = 'cpu', runs: int = 100) -> float:
    """Measures single-image inference latency in milliseconds."""
    model.eval()
    model.to(device)
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    
    # Warmup
    for _ in range(15):
        with torch.no_grad():
            _ = model(dummy_input)
            
    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(dummy_input)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        
    return float(np.mean(latencies))

def evaluate_models(
    models_dir: str = 'models',
    data_dir: str = 'data/curated_crops/test',
    output_json: str = 'data/model_comparison.json',
    device: str = None
):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("=" * 70)
    print(f"[MODULE] TAKOGRADE SPRINT 3: COMPARATIVE CNN EVALUATION (TEST SET)")
    print("=" * 70)

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    test_dataset = datasets.ImageFolder(data_dir, test_transform)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False)
    class_names = test_dataset.classes
    num_classes = len(class_names)

    model_files = {
        'MobileNetV3-Small': os.path.join(models_dir, 'mobilenet_v3_small.pth'),
        'EfficientNet-B0': os.path.join(models_dir, 'efficientnet_b0.pth')
    }

    comparison_results = {}

    for display_name, ckpt_path in model_files.items():
        if not os.path.exists(ckpt_path):
            print(f"[WARN] File bobot {ckpt_path} belum ditemukan. Silakan jalankan src/train.py dahulu.")
            continue

        raw_name = 'mobilenet_v3_small' if 'mobilenet' in display_name.lower() else 'efficientnet_b0'
        ckpt = torch.load(ckpt_path, map_location=device)

        model = get_model(raw_name, num_classes=num_classes)
        model.load_state_dict(ckpt['state_dict'])
        model.to(device)
        model.eval()

        all_preds = []
        all_targets = []

        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs = inputs.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(targets.numpy())

        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)

        # Performance Metrics
        acc = accuracy_score(all_targets, all_preds) * 100.0
        prec, rec, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average='macro')
        per_class_p, per_class_r, per_class_f1, _ = precision_recall_fscore_support(all_targets, all_preds, average=None)
        cm = confusion_matrix(all_targets, all_preds).tolist()

        # Efficiency Metrics
        params_m = count_parameters(model)
        file_size_mb = os.path.getsize(ckpt_path) / (1024 * 1024)
        latency_cpu = measure_latency_ms(model, device='cpu', runs=100)

        comparison_results[display_name] = {
            'test_accuracy': round(acc, 2),
            'macro_f1': round(f1 * 100.0, 2),
            'macro_precision': round(prec * 100.0, 2),
            'macro_recall': round(rec * 100.0, 2),
            'per_class_f1': {cls: round(per_class_f1[idx] * 100.0, 2) for idx, cls in enumerate(class_names)},
            'confusion_matrix': cm,
            'classes': class_names,
            'parameters_m': round(params_m, 2),
            'model_size_mb': round(file_size_mb, 2),
            'latency_ms_per_bean': round(latency_cpu, 2),
            'training_time_sec': ckpt.get('train_time_sec', 0.0),
            'best_val_acc': ckpt.get('best_val_acc', 0.0)
        }

    # Print Formatted Markdown Comparison Table
    print("\n" + "=" * 70)
    print("TABEL KOMPARASI PERFORMA CNN: MOBILENETV3-SMALL VS EFFICIENTNET-B0")
    print("=" * 70)
    header = f"| {'Parameter Evaluasi':<28} | {'MobileNetV3-Small':<18} | {'EfficientNet-B0':<18} |"
    sep = f"|{'-'*30}|{'-'*20}|{'-'*20}|"
    print(header)
    print(sep)

    m1 = comparison_results.get('MobileNetV3-Small', {})
    m2 = comparison_results.get('EfficientNet-B0', {})

    rows = [
        ("Akurasi Test Set", f"{m1.get('test_accuracy', 0)}%", f"{m2.get('test_accuracy', 0)}%"),
        ("Macro F1-Score", f"{m1.get('macro_f1', 0)}%", f"{m2.get('macro_f1', 0)}%"),
        ("Macro Precision", f"{m1.get('macro_precision', 0)}%", f"{m2.get('macro_precision', 0)}%"),
        ("Macro Recall", f"{m1.get('macro_recall', 0)}%", f"{m2.get('macro_recall', 0)}%"),
        ("F1 - Dark", f"{m1.get('per_class_f1', {}).get('Dark', 0)}%", f"{m2.get('per_class_f1', {}).get('Dark', 0)}%"),
        ("F1 - Green (Anomali)", f"{m1.get('per_class_f1', {}).get('Green', 0)}%", f"{m2.get('per_class_f1', {}).get('Green', 0)}%"),
        ("F1 - Light", f"{m1.get('per_class_f1', {}).get('Light', 0)}%", f"{m2.get('per_class_f1', {}).get('Light', 0)}%"),
        ("F1 - Medium", f"{m1.get('per_class_f1', {}).get('Medium', 0)}%", f"{m2.get('per_class_f1', {}).get('Medium', 0)}%"),
        ("Jumlah Parameter (Params)", f"{m1.get('parameters_m', 0)} M", f"{m2.get('parameters_m', 0)} M"),
        ("Ukuran File Model (.pth)", f"{m1.get('model_size_mb', 0)} MB", f"{m2.get('model_size_mb', 0)} MB"),
        ("Latensi Inferensi (CPU)", f"{m1.get('latency_ms_per_bean', 0)} ms/biji", f"{m2.get('latency_ms_per_bean', 0)} ms/biji"),
    ]

    for label, val1, val2 in rows:
        print(f"| {label:<28} | {val1:<18} | {val2:<18} |")
    print(sep)

    # Save JSON manifest
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(comparison_results, f, indent=2)
    print(f"\n[SAVED] Hasil perbandingan lengkap disimpan di: {output_json}")
    print("=" * 70)
    return comparison_results

if __name__ == '__main__':
    evaluate_models()
