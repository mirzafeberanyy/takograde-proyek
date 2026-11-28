import os
import random
import json
import cv2
import numpy as np

def extract_bean(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None, None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 210, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 500:
        return None, None
    x, y, w, h = cv2.boundingRect(c)
    
    bean_crop = img[y:y+h, x:x+w]
    bean_mask = mask[y:y+h, x:x+w]
    return bean_crop, bean_mask

def rotate_bean(crop, mask, angle):
    h, w = crop.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]
    
    rot_crop = cv2.warpAffine(crop, M, (new_w, new_h), borderValue=(240, 240, 240))
    rot_mask = cv2.warpAffine(mask, M, (new_w, new_h), borderValue=0)
    return rot_crop, rot_mask

def generate_synthetic_beds(
    source_dir='data/curated_crops/test',
    output_dir='data/synthetic_beds',
    num_beds=30,
    canvas_size=(800, 800),
    seed=42
):
    print("=" * 60)
    print("[MODULE] GENERATING SYNTHETIC COFFEE BEAN BATCH BEDS")
    print("=" * 60)
    random.seed(seed)
    np.random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)
    
    classes = ['Dark', 'Green', 'Light', 'Medium']
    crop_pool = {cls: [] for cls in classes}
    
    # Load and cache extracted beans from test set
    for cls in classes:
        cls_dir = os.path.join(source_dir, cls)
        files = [os.path.join(cls_dir, f) for f in os.listdir(cls_dir) if f.endswith('.png')]
        for f in files:
            crop, mask = extract_bean(f)
            if crop is not None:
                crop_pool[cls].append((crop, mask, f))
        print(f"Loaded {len(crop_pool[cls])} extracted beans for class {cls}")

    bed_manifest = []
    
    # Pre-defined batch simulation profiles
    profiles = [
        # Target Medium (High Consistency)
        {'target': 'Medium', 'dist': {'Medium': 0.85, 'Light': 0.10, 'Dark': 0.05, 'Green': 0.00}},
        {'target': 'Medium', 'dist': {'Medium': 0.90, 'Light': 0.05, 'Dark': 0.05, 'Green': 0.00}},
        {'target': 'Medium', 'dist': {'Medium': 0.80, 'Light': 0.15, 'Dark': 0.05, 'Green': 0.00}},
        # Target Medium (Inconsistent / Needs Sorting)
        {'target': 'Medium', 'dist': {'Medium': 0.65, 'Light': 0.20, 'Dark': 0.15, 'Green': 0.00}},
        {'target': 'Medium', 'dist': {'Medium': 0.60, 'Light': 0.25, 'Dark': 0.15, 'Green': 0.00}},
        # Target Dark
        {'target': 'Dark', 'dist': {'Dark': 0.88, 'Medium': 0.12, 'Light': 0.00, 'Green': 0.00}},
        {'target': 'Dark', 'dist': {'Dark': 0.70, 'Medium': 0.25, 'Light': 0.05, 'Green': 0.00}},
        # Target Light
        {'target': 'Light', 'dist': {'Light': 0.85, 'Medium': 0.15, 'Dark': 0.00, 'Green': 0.00}},
        # Anomaly Contaminated (Contains Green Beans!)
        {'target': 'Medium', 'dist': {'Medium': 0.80, 'Light': 0.10, 'Dark': 0.05, 'Green': 0.05}},
        {'target': 'Dark', 'dist': {'Dark': 0.82, 'Medium': 0.10, 'Light': 0.02, 'Green': 0.06}},
    ]

    for i in range(num_beds):
        profile = profiles[i % len(profiles)]
        target_class = profile['target']
        num_beans = random.randint(30, 45)
        
        # Determine counts per class
        class_counts = {c: 0 for c in classes}
        chosen_beans = []
        for cls, prob in profile['dist'].items():
            cnt = int(round(prob * num_beans))
            class_counts[cls] = cnt
        
        # Adjust total to match num_beans
        diff = num_beans - sum(class_counts.values())
        class_counts[target_class] += diff
        
        for cls, cnt in class_counts.items():
            for _ in range(cnt):
                crop, mask, path = random.choice(crop_pool[cls])
                chosen_beans.append((cls, crop, mask))
                
        random.shuffle(chosen_beans)
        
        # Create blank canvas with subtle texture / realistic white tray background
        canvas = np.ones((canvas_size[1], canvas_size[0], 3), dtype=np.uint8) * 242
        # Add subtle paper texture noise
        noise = np.random.normal(0, 2, canvas.shape).astype(np.int16)
        canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        placed_beans = []
        grid_margin = 60
        center_x, center_y = canvas_size[0] // 2, canvas_size[1] // 2
        
        for idx, (cls, crop, mask) in enumerate(chosen_beans):
            # Scale 0.70 to 0.95 for realistic density on 800x800 tray
            scale = random.uniform(0.70, 0.95)
            new_w = max(20, int(crop.shape[1] * scale))
            new_h = max(20, int(crop.shape[0] * scale))
            s_crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
            s_mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            
            # Random rotation
            angle = random.uniform(0, 360)
            rot_crop, rot_mask = rotate_bean(s_crop, s_mask, angle)
            rh, rw = rot_crop.shape[:2]
            
            # Find placement with controlled overlap (touching allowed, but not stacked on top)
            best_pos = None
            for attempt in range(60):
                radius = random.uniform(10, canvas_size[0] // 2 - 100)
                theta = random.uniform(0, 2 * np.pi)
                bx = int(center_x + radius * np.cos(theta) - rw // 2)
                by = int(center_y + radius * np.sin(theta) - rh // 2)
                bx = max(grid_margin, min(canvas_size[0] - grid_margin - rw, bx))
                by = max(grid_margin, min(canvas_size[1] - grid_margin - rh, by))
                
                # Check overlap with existing beans
                too_much_overlap = False
                for p in placed_beans:
                    px, py, pw, ph = p['bbox']
                    ix1, iy1 = max(bx, px), max(by, py)
                    ix2, iy2 = min(bx + rw, px + pw), min(by + rh, py + ph)
                    if ix2 > ix1 and iy2 > iy1:
                        inter = (ix2 - ix1) * (iy2 - iy1)
                        # IoU threshold 0.28 ensures beans touch edges but do not stack
                        union = rw * rh + pw * ph - inter
                        if (inter / union) > 0.28:
                            too_much_overlap = True
                            break
                if not too_much_overlap:
                    best_pos = (bx, by)
                    break
            
            if best_pos is None:
                bx = max(grid_margin, min(canvas_size[0] - grid_margin - rw, bx))
                by = max(grid_margin, min(canvas_size[1] - grid_margin - rh, by))
            else:
                bx, by = best_pos
            
            # Blend onto canvas using mask
            roi = canvas[by:by+rh, bx:bx+rw]
            mask_3c = cv2.cvtColor(rot_mask, cv2.COLOR_GRAY2BGR) / 255.0
            blended = (rot_crop * mask_3c + roi * (1.0 - mask_3c)).astype(np.uint8)
            canvas[by:by+rh, bx:bx+rw] = blended
            
            placed_beans.append({
                'bean_index': len(placed_beans) + 1,
                'class': cls,
                'bbox': [int(bx), int(by), int(rw), int(rh)]
            })
            
        bed_id = f"bed_{i+1:03d}"
        img_filename = f"{bed_id}.jpg"
        img_path = os.path.join(output_dir, img_filename)
        cv2.imwrite(img_path, canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        # Real percentages
        actual_total = len(placed_beans)
        actual_counts = {c: sum(1 for b in placed_beans if b['class'] == c) for c in classes}
        actual_pct = {c: round((actual_counts[c] / actual_total) * 100, 2) for c in classes}
        homogeneity = actual_pct[target_class]
        has_green = actual_counts['Green'] > 0
        
        status = "KONSISTEN" if (homogeneity >= 85.0 and not has_green) else "PERLU SORTIR"
        if has_green:
            status += " (KONTAMINASI ANOMALI BIJI GREEN)"
            
        metadata = {
            'bed_id': bed_id,
            'image_file': img_filename,
            'target_class': target_class,
            'total_beans': actual_total,
            'counts': actual_counts,
            'percentages': actual_pct,
            'homogeneity_index': homogeneity,
            'status': status,
            'beans': placed_beans
        }
        
        json_path = os.path.join(output_dir, f"{bed_id}.json")
        with open(json_path, 'w', encoding='utf-8') as jf:
            json.dump(metadata, jf, indent=2)
            
        bed_manifest.append(metadata)
        if (i + 1) % 5 == 0 or i == num_beds - 1:
            print(f"Generated {i+1:02d}/{num_beds} beds -> {bed_id}: {actual_total} beans, Target={target_class} ({homogeneity}%), Status: {status}")

    # Save summary
    with open(os.path.join(output_dir, 'beds_manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(bed_manifest, f, indent=2)
    print("=" * 60)
    print(f"[OK] Berhasil membuat {num_beds} foto hamparan batch sintetis di '{output_dir}'.")
    print("=" * 60)

if __name__ == '__main__':
    generate_synthetic_beds()
