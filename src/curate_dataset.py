import os
import shutil
import hashlib
import json
from collections import defaultdict
from sklearn.model_selection import train_test_split

def compute_md5(file_path):
    hasher = hashlib.md5()
    with open(file_path, 'rb') as f:
        hasher.update(f.read())
    return hasher.hexdigest()

def curate_dataset(source_dir='dataset cofe 1', output_dir='data/curated_crops', seed=42):
    print("=" * 60)
    print("TAKOGRADE SPRINT 1: DATA CURATION & LEAK-FREE SPLITTING")
    print("=" * 60)
    
    classes = ['Dark', 'Green', 'Light', 'Medium']
    unique_images_by_class = defaultdict(list)
    seen_hashes = {}
    duplicate_records = []
    
    # 1. Deduplication pass
    total_scanned = 0
    for split in ['train', 'test']:
        split_path = os.path.join(source_dir, split)
        if not os.path.isdir(split_path):
            continue
        for cls in classes:
            cls_path = os.path.join(split_path, cls)
            if not os.path.isdir(cls_path):
                continue
            for fname in sorted(os.listdir(cls_path)):
                if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue
                total_scanned += 1
                fpath = os.path.join(cls_path, fname)
                h = compute_md5(fpath)
                
                if h in seen_hashes:
                    duplicate_records.append({
                        'duplicate_file': fpath,
                        'original_file': seen_hashes[h]['path'],
                        'class': cls,
                        'split': split,
                        'md5': h
                    })
                else:
                    item = {
                        'path': fpath,
                        'filename': fname,
                        'class': cls,
                        'original_split': split,
                        'md5': h
                    }
                    seen_hashes[h] = item
                    unique_images_by_class[cls].append(item)
                    
    print(f"[DATA] Total file dipindai        : {total_scanned}")
    print(f"[WARN] Duplikat identik dibuang    : {len(duplicate_records)}")
    print(f"[OK]   Total citra unik tersaring   : {len(seen_hashes)}")
    print("-" * 60)
    
    for cls in classes:
        print(f"   ▸ Kelas {cls:<7}: {len(unique_images_by_class[cls])} citra unik")
    print("-" * 60)
    
    # 2. Stratified Split: Train (70%), Val (15%), Test (15%)
    splits_summary = {'train': defaultdict(int), 'val': defaultdict(int), 'test': defaultdict(int)}
    manifest_records = []
    
    for cls in classes:
        items = unique_images_by_class[cls]
        
        # Split 70% train vs 30% temp
        train_items, temp_items = train_test_split(items, test_size=0.30, random_state=seed, shuffle=True)
        # Split 30% temp into 15% val and 15% test (50:50 of temp)
        val_items, test_items = train_test_split(temp_items, test_size=0.50, random_state=seed, shuffle=True)
        
        grouped = [('train', train_items), ('val', val_items), ('test', test_items)]
        
        for split_name, split_list in grouped:
            target_cls_dir = os.path.join(output_dir, split_name, cls)
            os.makedirs(target_cls_dir, exist_ok=True)
            
            for idx, itm in enumerate(split_list):
                ext = os.path.splitext(itm['filename'])[1]
                new_filename = f"{cls.lower()}_{idx+1:04d}{ext}"
                target_path = os.path.join(target_cls_dir, new_filename)
                shutil.copy2(itm['path'], target_path)
                
                splits_summary[split_name][cls] += 1
                manifest_records.append({
                    'id': f"{split_name}_{cls}_{idx+1:04d}",
                    'curated_path': target_path.replace('\\', '/'),
                    'source_path': itm['path'].replace('\\', '/'),
                    'class': cls,
                    'split': split_name,
                    'md5': itm['md5']
                })
                
    print("[DISTRIBUTION] Ringkasan Split Data Baru (100% Bebas Leakage):")
    for s in ['train', 'val', 'test']:
        total_s = sum(splits_summary[s].values())
        pct = (total_s / len(seen_hashes)) * 100
        print(f"   ▸ {s.upper():<5} : {total_s} citra ({pct:.1f}%) -> {dict(splits_summary[s])}")
    print("-" * 60)
    
    # 3. Save Manifest File
    manifest_data = {
        'total_scanned': total_scanned,
        'unique_images': len(seen_hashes),
        'duplicates_removed': len(duplicate_records),
        'splits_summary': {s: dict(splits_summary[s]) for s in ['train', 'val', 'test']},
        'classes': classes,
        'manifest': manifest_records,
        'duplicates': duplicate_records
    }
    
    os.makedirs('data', exist_ok=True)
    manifest_path = 'data/dataset_manifest.json'
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest_data, f, indent=2)
        
    print(f"[SAVED] Manifest dataset berhasil disimpan di: {manifest_path}")
    print("=" * 60)
    return manifest_data

if __name__ == '__main__':
    curate_dataset()
