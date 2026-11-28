import cv2
import numpy as np
from typing import Dict, List, Tuple, Any
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from scipy import ndimage

class CoffeeBeanSegmenter:
    """
    Adaptive Coffee Bean Segmenter supporting both:
    1. TRAY_BED Mode: Beans distributed on contrasting tray/paper (Distance Transform Watershed).
    2. DENSE_BED Mode: Close-up dense packed beans with touching boundaries (Morphological Gradient Watershed).
    """
    
    def __init__(
        self,
        min_peak_distance: int = 18,
        distance_threshold: float = 10.0,
        min_bean_area: int = 350,
        max_bean_area: int = 35000,
        target_crop_size: Tuple[int, int] = (224, 224),
        border_padding: int = 8
    ):
        self.min_peak_distance = min_peak_distance
        self.distance_threshold = distance_threshold
        self.min_area = min_bean_area
        self.max_area = max_bean_area
        self.target_size = target_crop_size
        self.padding = border_padding

    def detect_bed_mode(self, img: np.ndarray) -> str:
        """
        Auto-detects whether the image is a TRAY_BED (visible light tray) 
        or a DENSE_BED (frame filled with beans).
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        h, w = gray.shape
        # Sample border pixels (12px perimeter)
        border = np.concatenate([
            gray[0:12, :].flatten(),
            gray[h-12:h, :].flatten(),
            gray[:, 0:12].flatten(),
            gray[:, w-12:w].flatten()
        ])
        b_mean = border.mean()
        b_std = border.std()

        # If border is uniformly bright, it is a tray bed
        if b_mean > 200 and b_std < 35:
            return "TRAY_BED"
        return "DENSE_BED"

    def preprocess(self, img: np.ndarray) -> np.ndarray:
        """Converts to grayscale and applies bilateral filter to smooth internal bean creases."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img.copy()
        smoothed = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
        return smoothed

    def segment_tray_bed(self, img: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Watershed on distance transform for beans scattered on contrasting tray."""
        h, w = img.shape[:2]
        gray = self.preprocess(img)
        
        # Otsu thresholding with background check
        corners = [gray[0:20, 0:20], gray[0:20, w-20:w], gray[h-20:h, 0:20], gray[h-20:h, w-20:w]]
        is_light_bg = np.median([np.median(c) for c in corners]) > 127

        if is_light_bg:
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        else:
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=1)
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=1)

        dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        if dist_transform.max() == 0:
            return np.zeros((h, w), dtype=np.int32), []

        coords = peak_local_max(
            dist_transform,
            min_distance=self.min_peak_distance,
            threshold_abs=self.distance_threshold,
            labels=binary
        )
        if len(coords) == 0:
            return np.zeros((h, w), dtype=np.int32), []

        markers_bool = np.zeros(dist_transform.shape, dtype=bool)
        markers_bool[tuple(coords.T)] = True
        markers, _ = ndimage.label(markers_bool)
        labeled_mask = watershed(-dist_transform, markers, mask=binary)

        return self._extract_bean_detections(img, labeled_mask, is_dense=False)

    def segment_dense_bed(self, img: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Morphological gradient watershed for dense packed coffee beds (e.g. Dataset 2)."""
        h, w = img.shape[:2]
        gray = self.preprocess(img)

        # Peak local max on bean cores (local brightness centers)
        coords = peak_local_max(gray, min_distance=26, threshold_abs=70)
        if len(coords) == 0:
            return np.zeros((h, w), dtype=np.int32), []

        markers_bool = np.zeros(gray.shape, dtype=bool)
        markers_bool[tuple(coords.T)] = True
        markers, _ = ndimage.label(markers_bool)

        # Morphological gradient captures bean boundary crevices
        grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        labeled_mask = watershed(grad, markers)

        return self._extract_bean_detections(img, labeled_mask, is_dense=True)

    def _extract_bean_detections(self, img: np.ndarray, labeled_mask: np.ndarray, is_dense: bool) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Extracts individual crops, contours, and metadata from watershed segments."""
        h, w = img.shape[:2]
        detections = []
        unique_labels = np.unique(labeled_mask)

        for label in unique_labels:
            if label == 0:
                continue

            bean_mask = (labeled_mask == label).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(bean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue

            c = max(cnts, key=cv2.contourArea)
            area = cv2.contourArea(c)

            if area < self.min_area or area > self.max_area:
                continue

            bx, by, bw, bh = cv2.boundingRect(c)
            
            # 1. Aspect Ratio Sanity Check (exclude long metal arms, mechanical rods)
            aspect = max(bw, bh) / (min(bw, bh) + 1e-5)
            if aspect > 2.8 and area > 1200:
                continue

            # 2. Circularity Sanity Check (exclude jagged metal or plate boundaries)
            perimeter = cv2.arcLength(c, True)
            circularity = 4 * np.pi * (area / (perimeter * perimeter)) if perimeter > 0 else 0.0
            if circularity < 0.20 and area > 800:
                continue

            # 3. Avoid perimeter edge cuts in dense bed
            if is_dense and (bx <= 2 or by <= 2 or (bx + bw) >= (w - 2) or (by + bh) >= (h - 2)):
                if area < 1200:
                    continue

            px1 = max(0, bx - self.padding)
            py1 = max(0, by - self.padding)
            px2 = min(w, bx + bw + self.padding)
            py2 = min(h, by + bh + self.padding)

            raw_crop = img[py1:py2, px1:px2]
            if raw_crop.size == 0:
                continue

            # 4. Achromatic Metal & Specular Glare Gate (HSV Saturation) in dense cooling beds
            # Stainless steel machine parts have almost zero chroma (S < 20) and high brightness (V > 130)
            if is_dense:
                crop_hsv = cv2.cvtColor(raw_crop, cv2.COLOR_BGR2HSV)
                mean_s = crop_hsv[:, :, 1].mean()
                mean_v = crop_hsv[:, :, 2].mean()
                if mean_s < 20.0 and mean_v > 130.0:
                    continue
            crop_mask = bean_mask[py1:py2, px1:px2]

            masked_crop = raw_crop.copy()
            if not is_dense:
                masked_crop[crop_mask == 0] = [240, 240, 240]

            # Square aspect ratio padding
            ch, cw = masked_crop.shape[:2]
            max_dim = max(ch, cw)
            squared = np.full((max_dim, max_dim, 3), (240, 240, 240), dtype=np.uint8)
            ox = (max_dim - cw) // 2
            oy = (max_dim - ch) // 2
            squared[oy:oy+ch, ox:ox+cw] = masked_crop

            normalized_crop = cv2.resize(squared, self.target_size, interpolation=cv2.INTER_AREA)

            perimeter = cv2.arcLength(c, True)
            circularity = 4 * np.pi * (area / (perimeter * perimeter)) if perimeter > 0 else 0.0

            detections.append({
                'bean_id': len(detections) + 1,
                'label': int(label),
                'bbox': [int(bx), int(by), int(bw), int(bh)],
                'contour': c.tolist(),
                'area': float(area),
                'perimeter': float(perimeter),
                'circularity': round(float(circularity), 4),
                'crop_224': normalized_crop,
                'is_dense': is_dense
            })

        return labeled_mask, detections

    def segment(self, img: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Auto-routes to the appropriate segmentation mode based on image characteristics."""
        mode = self.detect_bed_mode(img)
        if mode == "TRAY_BED":
            return self.segment_tray_bed(img)
        else:
            return self.segment_dense_bed(img)

    def draw_detections(
        self,
        img: np.ndarray,
        detections: List[Dict[str, Any]],
        color: Tuple[int, int, int] = (0, 215, 255),
        draw_labels: bool = True
    ) -> np.ndarray:
        """Renders bounding boxes and contour outlines with bean IDs on the original image."""
        vis = img.copy()
        for d in detections:
            bx, by, bw, bh = d['bbox']
            cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), color, 2)
            cnt = np.array(d['contour'], dtype=np.int32)
            cv2.drawContours(vis, [cnt], -1, (255, 255, 255), 1)

            if draw_labels:
                text = f"#{d['bean_id']}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.38
                th = 1
                (tw, text_h), _ = cv2.getTextSize(text, font, font_scale, th)
                badge_y1 = max(0, by - text_h - 4)
                badge_y2 = by
                cv2.rectangle(vis, (bx, badge_y1), (bx + tw + 4, badge_y2), (20, 20, 20), -1)
                cv2.putText(vis, text, (bx + 2, by - 3), font, font_scale, (255, 255, 255), th, cv2.LINE_AA)

        return vis

if __name__ == '__main__':
    segmenter = CoffeeBeanSegmenter()
    # Test on dataset 2 light
    dense_path = 'dataset cofe 2/test/Light/Light-111-_png.rf.7a8dce64b6360b3d5be4562d1d6fdaa2.jpg'
    img = cv2.imread(dense_path)
    mode = segmenter.detect_bed_mode(img)
    print(f"[TEST] Mode detected: {mode}")
    _, dets = segmenter.segment(img)
    print(f"[TEST] Successfully segmented {len(dets)} beans in dense image!")
