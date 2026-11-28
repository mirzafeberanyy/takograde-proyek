# TakoGrade — Sistem Audit Konsistensi Tingkat Sangrai Biji Kopi

Sistem kendali mutu (*quality control*) otomatis, non-destruktif, dan *real-time* untuk menilai konsistensi derajat sangrai biji kopi (studi kasus Kopi Arabika Gayo) berbasis **Pengolahan Citra Digital (Marker-Controlled Watershed)** dan **Komparasi CNN (MobileNetV3-Small & EfficientNet-B0)**.

---

## Arsitektur & Alur Kerja Sistem

1. **Akuisisi Citra Dual-Mode (`web/index.html` & `src/server.py`)**
   - **Mode 1 (Static Tray Bed):** Unggah foto atau pilih sampel hamparan biji satu lapis untuk inspeksi laboratorium per butir.
   - **Mode 2 (CCTV / Video Cooling Tray):** Menangkap *frame* langsung dari aliran video via HTML5 Canvas dan mengirimkannya ke backend FastAPI (`POST /api/audit`).
2. **Tahap 1 — Segmentasi PCD (`src/segmentation.py`)**
   - Preprocessing *Grayscale* & `cv2.bilateralFilter` untuk menghaluskan garis belahan alami biji (*crease*) tanpa mengaburkan tepi luar.
   - *Otsu Auto-Thresholding*, operasi morfologi buka/tutup, *Euclidean Distance Transform*, pencarian titik puncak pusat biji (`peak_local_max`), dan pemisahan objek menempel (*touching objects*) menggunakan **Marker-Controlled Watershed**.
   - **Sanity Check Filters:** Filter rasio aspek ($< 2.8$), sirkularitas isoperimetrik ($> 0.20$), batas luas area, serta filter saturasi HSV untuk mengabaikan bayangan dan pantulan logam *stainless steel* mesin.
3. **Tahap 2 — Klasifikasi Deep Learning (`src/train.py` & `src/audit_engine.py`)**
   - Potongan citra tiap biji dinormalisasi (`224x224`) dan diklasifikasikan ke **4 kelas SCAA Agtron**: `Dark`, `Green` (Anomali Mentah), `Light`, dan `Medium`.
   - Membandingkan arsitektur **MobileNetV3-Small** vs **EfficientNet-B0** berbasis *Transfer Learning ImageNet*.
4. **Tahap 3 — Audit Kuantitatif & Ekspor Sertifikat (`src/audit_engine.py` & `src/export_engine.py`)**
   - Menghitung Indeks Homogenitas menggunakan **Shannon Entropy**.
   - Gerbang Cacat Kritis: Deteksi minimal 1 biji `Green` langsung menandai status batch sebagai `CRITICAL DEFECT (PERLU SORTIR)`.
   - Ekspor otomatis **Sertifikat Mutu A4 (PDF)** dan **Summary Card (PNG)**.

---

## Hasil Evaluasi & Komparasi Model CNN (583 Data Uji Independen)

Dataset terdiri dari **3.122 citra crop biji kopi** yang dikurasi bebas duplikasi dengan hash MD5 (`src/curate_dataset.py`) dan dibagi secara *stratified* menjadi **1.937 Train / 602 Val / 583 Test**.

| Metrik Evaluasi | MobileNetV3-Small (Utama) | EfficientNet-B0 (Pembanding) |
| :--- | :---: | :---: |
| **Akurasi Test Set** | **99.49%** (580/583) | **99.49%** (580/583) |
| **Macro F1-Score** | 99.42% | 99.45% |
| **Recall Anomali Green** | **100.00%** (189/189) | 99.73% (188/189) |
| **Jumlah Parameter** | **1.52 Juta** | 4.01 Juta |
| **Ukuran Bobot (`.pth`)** | **5.93 MB** | 15.59 MB |
| **Latensi Inferensi (CPU)** | **7.72 ms / biji** | 31.67 ms / biji |

**Kesimpulan:** MobileNetV3-Small dipilih sebagai mesin inferensi utama karena mencapai akurasi uji yang identik dengan EfficientNet-B0, namun **4,1x lebih cepat**, **2,6x lebih hemat memori**, dan mencatat **Recall 100%** pada deteksi cacat biji mentah (`Green`).

---

## Struktur Direktori

```
TakoGrade/
├── src/
│   ├── segmentation.py          # Segmentasi Marker-Controlled Watershed & Sanity Filters
│   ├── audit_engine.py          # Inferensi PyTorch CNN & Audit Shannon Entropy
│   ├── server.py                # REST API FastAPI (Uvicorn)
│   ├── export_engine.py         # Generator Sertifikat Mutu PDF & Summary Card PNG
│   ├── curate_dataset.py        # Deduplikasi MD5 & Stratified Split (anti data leakage)
│   ├── integrate_dense_crops.py # Ekstraksi crop hamparan padat berbasis Watershed
│   ├── train.py                 # Pelatihan 10 epoch (AdamW + CosineAnnealingLR)
│   └── evaluate.py              # Benchmark komparatif MobileNetV3 vs EfficientNet-B0
├── web/
│   ├── index.html               # Dashboard Web Interaktif (Tailwind CSS + Vanilla JS)
│   └── static/                  # Aset statis UI & grafik evaluasi
├── models/                      # Bobot model terlatih (.pth)
├── data/
│   ├── synthetic_beds/          # Sampel citra nampan uji untuk demo langsung
│   └── model_comparison.json    # Hasil evaluasi komparatif test set
├── reports/                     # Confusion matrix & kurva training/validation
├── TakoGrade_Eksperimen_dan_Bukti_Akurasi.ipynb
└── requirements.txt
```

---

## Cara Menjalankan Proyek Secara Lokal

1. **Clone repositori:**
   ```bash
   git clone https://github.com/mirzafeberanyy/takograde-proyek.git
   cd takograde-proyek
   ```

2. **Install dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Jalankan server FastAPI:**
   ```bash
   python -m uvicorn src.server:app --host 127.0.0.1 --port 8000
   ```

4. **Buka dashboard di browser:**
   Akses `http://127.0.0.1:8000` dan pilih sampel nampan yang tersedia di Mode 1 atau unggah foto/video biji kopi Anda.
