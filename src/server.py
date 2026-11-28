import os
import sys
import io
import base64
import json
import time
from typing import Optional, List, Dict, Any

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from src.audit_engine import CoffeeBatchAuditEngine
from src.export_engine import CoffeeReportExporter

app = FastAPI(
    title="TakoGrade API",
    description="Sistem Audit Konsistensi Sangrai Kopi Gayo (Watershed PCD + Transfer Learning CNN)",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize global audit & export engines
audit_engine = CoffeeBatchAuditEngine(models_dir="models", default_model="mobilenet_v3_small")
report_exporter = CoffeeReportExporter(output_dir="reports")

# Mount web static directory if it exists
web_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'web'))
os.makedirs(web_dir, exist_ok=True)
static_dir = os.path.join(web_dir, 'static')
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Mount sample videos directory
sample_videos_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'sample_videos'))
os.makedirs(sample_videos_dir, exist_ok=True)
app.mount("/sample-videos", StaticFiles(directory=sample_videos_dir), name="sample_videos")

def ndarray_to_base64(img: np.ndarray, quality: int = 90) -> str:
    """Converts OpenCV BGR image to base64 JPEG data URI."""
    success, buffer = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        return ""
    b64_str = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/jpeg;base64,{b64_str}"

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    """Serves the main application dashboard."""
    index_file = os.path.join(web_dir, "index.html")
    if os.path.exists(index_file):
        with open(index_file, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>TakoGrade Web Dashboard</h1><p>index.html not found in web directory.</p>")

@app.get("/api/health")
async def health_check():
    """Returns system status, active models, and hardware capabilities."""
    import torch
    return {
        "status": "online",
        "system": "TakoGrade v1.0",
        "models_available": ["mobilenet_v3_small", "efficientnet_b0"],
        "device": audit_engine.device,
        "cuda_available": torch.cuda.is_available()
    }

@app.get("/api/sample-beds")
async def get_sample_beds():
    """Returns metadata for pre-bundled synthetic beds for one-click testing."""
    manifest_path = "data/synthetic_beds/beds_manifest.json"
    if not os.path.exists(manifest_path):
        return []
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    # Return first 10 samples
    samples = []
    for item in manifest[:12]:
        samples.append({
            "bed_id": item["bed_id"],
            "target_class": item["target_class"],
            "total_beans": item["total_beans"],
            "homogeneity_index": item["homogeneity_index"],
            "status": item["status"],
            "counts": item["counts"],
            "image_url": f"/api/sample-beds/{item['bed_id']}"
        })
    return samples

@app.get("/api/sample-beds/{bed_id}")
async def get_sample_bed_image(bed_id: str):
    """Serves sample bed image directly."""
    img_path = f"data/synthetic_beds/{bed_id}.jpg"
    if os.path.exists(img_path):
        return FileResponse(img_path, media_type="image/jpeg")
    raise HTTPException(status_code=404, detail="Sample bed image not found.")

@app.get("/api/sample-videos")
async def list_sample_videos():
    """Lists all available sample video files for one-click demo."""
    if not os.path.exists(sample_videos_dir):
        return []
    valid_exts = {".mp4", ".webm", ".mov", ".avi", ".mkv"}
    files = [f for f in os.listdir(sample_videos_dir) if os.path.splitext(f)[1].lower() in valid_exts]
    files.sort()
    videos = []
    for f in files:
        fpath = os.path.join(sample_videos_dir, f)
        clean_title = os.path.splitext(f)[0].replace("_", " ").replace("-", " ").title()
        videos.append({
            "filename": f,
            "url": f"/sample-videos/{f}",
            "title": clean_title,
            "size_mb": round(os.path.getsize(fpath) / (1024 * 1024), 2)
        })
    return videos

@app.post("/api/audit")
async def run_batch_audit(
    file: UploadFile = File(...),
    target_roast: str = Form("Medium"),
    model_name: str = Form("mobilenet_v3_small"),
    homogeneity_threshold: float = Form(85.0)
):
    """
    Performs full batch consistency audit on an uploaded coffee bean image.
    """
    try:
        content = await file.read()
        nparr = np.frombuffer(content, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="File yang diunggah bukan citra yang valid.")

        # Run audit engine
        report = audit_engine.audit_batch(
            image_input=img,
            target_roast=target_roast,
            model_name=model_name,
            homogeneity_threshold=homogeneity_threshold
        )

        # Convert images to base64 data URIs
        annotated_b64 = ndarray_to_base64(report["annotated_image"], quality=88)
        orig_b64 = ndarray_to_base64(img, quality=85)

        # Attach thumbnail crops to individual beans
        beans_with_thumbnails = []
        for b in report["beans"]:
            bx, by, bw, bh = b["bbox"]
            # Pad crop slightly
            h_img, w_img = img.shape[:2]
            p_crop = img[max(0, by-4):min(h_img, by+bh+4), max(0, bx-4):min(w_img, bx+bw+4)]
            crop_b64 = ndarray_to_base64(p_crop, quality=85)
            
            b_data = dict(b)
            b_data["thumbnail_b64"] = crop_b64
            beans_with_thumbnails.append(b_data)

        # Response payload
        response = {
            "status": "success",
            "target_roast": report["target_roast"],
            "model_used": report["model_used"],
            "total_beans": report["total_beans"],
            "counts": report["counts"],
            "percentages": report["percentages"],
            "homogeneity_index": report["homogeneity_index"],
            "entropy_index": report["entropy_index"],
            "decision_status": report["decision_status"],
            "verdict_badge": report["verdict_badge"],
            "is_consistent": report["is_consistent"],
            "has_critical_defect": report["has_critical_defect"],
            "deviation_analysis": report["deviation_analysis"],
            "timing_ms": report["timing_ms"],
            "annotated_image_b64": annotated_b64,
            "original_image_b64": orig_b64,
            "image_dims": {"width": img.shape[1], "height": img.shape[0]},
            "beans": beans_with_thumbnails
        }
        return JSONResponse(content=response)

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/compare-models")
async def compare_both_models(
    file: UploadFile = File(...),
    target_roast: str = Form("Medium"),
    homogeneity_threshold: float = Form(85.0)
):
    """
    Executes both MobileNetV3 and EfficientNet-B0 on the exact same uploaded image
    to provide a side-by-side benchmark comparison.
    """
    try:
        content = await file.read()
        nparr = np.frombuffer(content, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="File yang diunggah bukan citra yang valid.")

        # Run MobileNetV3
        rep_mobilenet = audit_engine.audit_batch(img, target_roast, 'mobilenet_v3_small', homogeneity_threshold)
        # Run EfficientNet-B0
        rep_efficientnet = audit_engine.audit_batch(img, target_roast, 'efficientnet_b0', homogeneity_threshold)

        return JSONResponse(content={
            "status": "success",
            "target_roast": target_roast,
            "mobilenet": {
                "model_name": "MobileNetV3-Small",
                "counts": rep_mobilenet["counts"],
                "percentages": rep_mobilenet["percentages"],
                "homogeneity_index": rep_mobilenet["homogeneity_index"],
                "timing_ms": rep_mobilenet["timing_ms"],
                "decision_status": rep_mobilenet["decision_status"]
            },
            "efficientnet": {
                "model_name": "EfficientNet-B0",
                "counts": rep_efficientnet["counts"],
                "percentages": rep_efficientnet["percentages"],
                "homogeneity_index": rep_efficientnet["homogeneity_index"],
                "timing_ms": rep_efficientnet["timing_ms"],
                "decision_status": rep_efficientnet["decision_status"]
            }
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/export-pdf")
async def export_audit_pdf(
    file: UploadFile = File(...),
    target_roast: str = Form("Medium"),
    model_name: str = Form("mobilenet_v3_small"),
    homogeneity_threshold: float = Form(85.0)
):
    """Generates and returns an official QC Certificate in PDF format."""
    try:
        content = await file.read()
        nparr = np.frombuffer(content, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file.")

        report = audit_engine.audit_batch(img, target_roast, model_name, homogeneity_threshold)
        pdf_path = report_exporter.generate_pdf_certificate(report, report["annotated_image"])

        return FileResponse(
            pdf_path,
            media_type="application/pdf",
            filename=os.path.basename(pdf_path)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/export-card")
async def export_summary_card(
    file: UploadFile = File(...),
    target_roast: str = Form("Medium"),
    model_name: str = Form("mobilenet_v3_small"),
    homogeneity_threshold: float = Form(85.0)
):
    """Generates and returns a high-resolution dark-roast Summary Card in PNG format."""
    try:
        content = await file.read()
        nparr = np.frombuffer(content, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file.")

        report = audit_engine.audit_batch(img, target_roast, model_name, homogeneity_threshold)
        png_path = report_exporter.generate_summary_card(report, report["annotated_image"])

        return FileResponse(
            png_path,
            media_type="image/png",
            filename=os.path.basename(png_path)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == '__main__':
    import uvicorn
    print("[STAGE] Starting TakoGrade Web Server on http://127.0.0.1:8000...")
    uvicorn.run("src.server:app", host="127.0.0.1", port=8000, reload=True)
