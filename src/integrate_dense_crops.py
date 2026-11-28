import os
import glob
import cv2
import numpy as np
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from scipy import ndimage

def extract_beans_from_dense_image(img: np.ndarray, min_area: int = 500, max_area: int = 25000):
    """Segments individual beans from a dense coffee bed using morphological gradient watershed."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    smoothed = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # Peak local max on bean cores
    coords = peak_local_max(smoothed, min_distance=28, threshold_abs=75)
    if len(coords) == 0:
        return []
        
    markers = np.zeros(gray.shape, dtype=bool)
    markers[tuple(coords.T)] = True
    markers, _ = ndimage.label(markers)
    
    # Morphological gradient gives bean boundary ridges
    grad = cv2.morphologyEx(smoothed, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    labels = watershed(grad, markers)
    
    crops = []
    h_img, w_img = img.shape[:2]
    
    for lbl in np.unique(labels):
        if lbl == 0:
            continue
        mask = (labels == lbl).astype(np.uint8)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if min_area < area < max_area:
            x, y, w, h = cv2.boundingRect(c)
            # Avoid boundary border cuts
            if x <= 5 or y <= 5 or (x + w) >= (w_img - 5) or (y + h) >= (h_img - 5):
                continue
            
            bean_crop = img[y:y+h, x:x+w]
            # Square pad
            max_d = max(w, h)
            squared = np.full((max_d, max_d, 3), 240, dtype=np.uint8)
            ox = (max_d - w) // 2
            oy = (max_d - h) // 2
            squared[oy:oy+h, ox:ox+w] = bean_crop
            crop_224 = cv2.resize(squared, (224, 224), interpolation=cv2.INTER_AREA)
            crops.append(crop_224)
            
    return crops

def integrate_dataset2_crops(
    ds2_dir: str = 'dataset cofe 2',
    target_crops_dir: str = 'data/curated_crops',
    train_images_per_class: int = 5,
    val_images_per_class: int = 2,
    test_images_per_class: int = 2
):
    print("=" * 60)
    print("[MODULE] INTEGRATING DATASET 2 DENSE BEAN CROPS")
    print("=" * 60)
    
    classes = ['Dark', 'Green', 'Light', 'Medium']
    splits_config = [
        ('train', 'train', train_images_per_class),
        ('valid', 'val', val_images_per_class),
        ('test', 'test', test_images_per_class)
    ]
    
    total_added = 0
    
    for ds2_split, target_split, n_imgs in splits_config:
        print(f"\n[STAGE] Processing {ds2_split.upper()} -> {target_split.upper()}...")
        for cls in classes:
            src_folder = os.path.join(ds2_dir, ds2_split, cls)
            dst_folder = os.path.join(target_crops_dir, target_split, cls)
            os.makedirs(dst_folder, exist_ok=True)
            
            all_files = sorted(glob.glob(os.path.join(src_folder, '*.jpg')))
            selected_files = all_files[:n_imgs]
            
            cls_crops = []
            for fpath in selected_files:
                img = cv2.imread(fpath)
                if img is not None:
                    crops = extract_beans_from_dense_image(img)
                    cls_crops.extend(crops)
                    
            # Save crops
            for idx, c in enumerate(cls_crops):
                out_name = f"dense_{cls.lower()}_{idx+1:04d}.png"
                out_path = os.path.join(dst_folder, out_name)
                cv2.imwrite(out_path, c)
                
            total_added += len(cls_crops)
            print(f"   ▸ {cls:<7}: +{len(cls_crops)} crops dari {len(selected_files)} citra hamparan {ds2_split}")
            
    print("-" * 60)
    print(f"[OK] Total {total_added} potongan biji baru dari Dataset 2 berhasil diintegrasikan ke '{target_crops_dir}'!")
    print("=" * 60)

if __name__ == '__main__':
    integrate_dataset2_crops()
