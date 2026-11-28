import os
import sys
import io
import time
from datetime import datetime
from typing import Dict, Any, Tuple

# Ensure project root in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg') # Headless background backend
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

class CoffeeReportExporter:
    """
    Quality Control Report and Certificate Exporter for TakoGrade.
    Generates:
    1. Official QC Certificate (A4 PDF)
    2. High-Resolution Social/Archive Summary Card (PNG)
    """

    def __init__(self, output_dir: str = 'reports'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def generate_pdf_certificate(
        self,
        audit_data: Dict[str, Any],
        annotated_bgr: np.ndarray,
        batch_id: str = None
    ) -> str:
        """Generates an official A4 Quality Control Certificate in PDF format."""
        if batch_id is None:
            batch_id = f"TG-GAYO-{datetime.now().strftime('%Y%m%d-%H%M')}"

        pdf_filename = f"Sertifikat_Mutu_{batch_id}.pdf"
        pdf_path = os.path.join(self.output_dir, pdf_filename)

        # Setup A4 Figure (8.27 x 11.69 inches)
        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.axis('off')

        # Background color: Crisp warm ivory certificate paper
        ax.add_patch(Rectangle((0, 0), 100, 100, color='#faf8f5', zorder=0))

        # Outer decorative double border (Roastery Gold & Espresso)
        ax.add_patch(Rectangle((3, 3), 94, 94, fill=False, edgecolor='#b88452', linewidth=2.5, zorder=1))
        ax.add_patch(Rectangle((4.5, 4.5), 91, 91, fill=False, edgecolor='#2c1a11', linewidth=1.0, zorder=1))

        # 1. Header Section
        ax.text(50, 93.5, "TAKOGRADE — SPECIALTY COFFEE QUALITY CONTROL", 
                ha='center', va='center', fontsize=14, fontweight='bold', color='#2c1a11', fontfamily='sans-serif')
        ax.text(50, 91.2, "SENTRA KOPI ARABIKA DATARAN TINGGI GAYO — TAKENGON, ACEH", 
                ha='center', va='center', fontsize=9.5, fontweight='semibold', color='#b88452', fontfamily='sans-serif')
        ax.text(50, 89.2, "SERTIFIKAT KONSISTENSI & KENDALI MUTU TINGKAT SANGRAI", 
                ha='center', va='center', fontsize=11, fontweight='bold', color='#140c08', fontfamily='sans-serif')

        # Decorative separator line
        ax.plot([12, 88], [87.5, 87.5], color='#b88452', linewidth=1.5)

        # Metadata Row
        date_str = datetime.now().strftime('%d %B %Y, %H:%M WIB')
        ax.text(12, 85.5, f"Nomor Batch : {batch_id}", fontsize=8.5, fontweight='bold', color='#2c1a11')
        ax.text(12, 83.8, f"Tanggal Audit : {date_str}", fontsize=8.5, color='#4a3b32')
        ax.text(58, 85.5, f"Target Sangrai : {audit_data.get('target_roast', 'Medium')} Roast", fontsize=8.5, fontweight='bold', color='#2c1a11')
        ax.text(58, 83.8, f"Model AI       : {audit_data.get('model_used', 'MobileNetV3').upper()}", fontsize=8.5, color='#4a3b32')

        # 2. Decision Status Banner Box
        is_consistent = audit_data.get('is_consistent', False)
        has_defect = audit_data.get('has_critical_defect', False)

        if has_defect:
            box_bg = '#fbeae8'
            box_edge = '#c53030'
            status_text = "STATUS: PERLU SORTIR (KONTAMINASI ANOMALI BIJI GREEN)"
            status_color = '#9b2c2c'
        elif is_consistent:
            box_bg = '#eaf5ea'
            box_edge = '#2f855a'
            status_text = "STATUS: BATCH KONSISTEN (LOLOS KENDALI MUTU SANGRAI)"
            status_color = '#22543d'
        else:
            box_bg = '#fef6e7'
            box_edge = '#dd6b20'
            status_text = "STATUS: PERLU SORTIR (SEBARAN KEMATANGAN TIDAK SERAGAM)"
            status_color = '#c05621'

        ax.add_patch(FancyBboxPatch((12, 76.5), 76, 5.2, boxstyle="round,pad=0.5", 
                                    facecolor=box_bg, edgecolor=box_edge, linewidth=1.5, zorder=2))
        ax.text(50, 79.1, status_text, ha='center', va='center', fontsize=10.5, fontweight='bold', color=status_color)

        # 3. Main Content Split: Left = Image, Right = Metrics
        # Left: Embed Annotated Image
        rgb_img = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        # Position image in [12, 34, 38, 38] box
        ax_img = fig.add_axes([0.12, 0.35, 0.37, 0.37])
        ax_img.imshow(rgb_img)
        ax_img.axis('off')
        ax_img.set_title("Bukti Citra Segmentasi & Deteksi Per-Biji", fontsize=8.5, fontweight='bold', color='#2c1a11', pad=4)

        # Right: Consistency Metrics & Breakdown
        right_x = 52.5
        y = 72.5
        ax.text(right_x, y, "HASIL ANALISIS KONSISTENSI BATCH:", fontsize=9.5, fontweight='bold', color='#140c08')
        
        y -= 3.2
        ax.text(right_x, y, f"Total Biji Terdeteksi  : {audit_data.get('total_beans', 0)} Biji", fontsize=8.5, color='#2c1a11')
        y -= 2.2
        ih = audit_data.get('homogeneity_index', 0.0)
        ax.text(right_x, y, f"Indeks Homogenitas     : {ih:.1f}%  (Ambang Kelulusan: >= 85.0%)", fontsize=8.5, fontweight='bold', color='#b88452')
        y -= 2.2
        ent = audit_data.get('entropy_index', 0.0)
        ax.text(right_x, y, f"Indeks Entropi Shannon : {ent:.1f}%", fontsize=8.5, color='#2c1a11')
        y -= 2.2
        dur = audit_data.get('timing_ms', {}).get('total_pipeline_ms', 0)
        ax.text(right_x, y, f"Kecepatan Analisis     : {dur:.1f} ms", fontsize=8.5, color='#4a3b32')

        # Sebaran Komposisi Box Table
        y -= 4.2
        ax.text(right_x, y, "DISTRIBUSI TINGKAT SANGRAI:", fontsize=9, fontweight='bold', color='#140c08')
        
        y -= 1.8
        pcts = audit_data.get('percentages', {})
        cnts = audit_data.get('counts', {})

        classes_info = [
            ('Medium Roast', pcts.get('Medium', 0.0), cnts.get('Medium', 0), '#a0522d'),
            ('Dark Roast', pcts.get('Dark', 0.0), cnts.get('Dark', 0), '#3c2a21'),
            ('Light Roast', pcts.get('Light', 0.0), cnts.get('Light', 0), '#e0a96d'),
            ('Green (Anomali)', pcts.get('Green', 0.0), cnts.get('Green', 0), '#4e9f3d')
        ]

        for name, pct, cnt, col in classes_info:
            y -= 2.3
            ax.add_patch(Rectangle((right_x, y - 0.5), 1.8, 1.8, color=col))
            ax.text(right_x + 3.0, y + 0.3, f"{name:<16} : {pct:5.1f}%  ({cnt} biji)", fontsize=8, fontfamily='monospace', color='#140c08')

        # Deviation analysis
        y -= 4.0
        dev = audit_data.get('deviation_analysis', {})
        ax.text(right_x, y, "ANALISIS DEVIASI KEMATANGAN:", fontsize=9, fontweight='bold', color='#140c08')
        y -= 2.2
        ax.text(right_x, y, f"• Under-developed (Mentah) : {dev.get('underdeveloped_percentage', 0.0)}%", fontsize=8, color='#c05621')
        y -= 2.0
        ax.text(right_x, y, f"• Over-roasted (Terlalu Gelap) : {dev.get('overroasted_percentage', 0.0)}%", fontsize=8, color='#742a2a')
        y -= 2.0
        ax.text(right_x, y, f"• Kontaminasi Biji Green     : {dev.get('green_defect_percentage', 0.0)}%", fontsize=8, color='#276749', fontweight='bold')

        # 4. Methodological Note & Guarantee
        ax.plot([12, 88], [29, 29], color='#d4a373', linewidth=1.0)
        ax.text(12, 26.5, "CATATAN METODOLOGI & INTEGRITAS DATA:", fontsize=8, fontweight='bold', color='#2c1a11')
        method_desc = (
            "Audit mutu dianalisis secara non-destruktif menggunakan kombinasi Marker-Controlled Watershed Transform\n"
            "(Pengolahan Citra Digital) dan klasifikasi Deep Learning Convolutional Neural Network (Transfer Learning).\n"
            "Sistem mampu mendeteksi heterogenitas tingkat sangrai intra-batch tanpa merusak sampel biji kopi."
        )
        ax.text(12, 23.5, method_desc, fontsize=7.2, color='#4a3b32', va='top')

        # 5. Sign-off / Signature Area
        ax.text(15, 12.0, "Diverifikasi oleh Sistem:", fontsize=8, color='#4a3b32')
        ax.text(15, 7.5, "TakoGrade Automated QC Engine\nDataran Tinggi Gayo, Aceh", fontsize=7.5, color='#2c1a11', fontweight='semibold')

        ax.text(65, 12.0, "Roaster / QC Inspector:", fontsize=8, color='#4a3b32')
        ax.plot([65, 88], [7.5, 7.5], color='#4a3b32', linewidth=0.8)
        ax.text(65, 5.8, "Tanda Tangan & Nama Terang", fontsize=7.2, color='#718096')

        # Save PDF
        fig.savefig(pdf_path, bbox_inches='tight', dpi=150)
        plt.close(fig)

        return pdf_path

    def generate_summary_card(
        self,
        audit_data: Dict[str, Any],
        annotated_bgr: np.ndarray,
        batch_id: str = None
    ) -> str:
        """Generates a high-resolution dark-roast aesthetic Summary Card in PNG format."""
        if batch_id is None:
            batch_id = f"TG-GAYO-{datetime.now().strftime('%Y%m%d-%H%M')}"

        png_filename = f"Summary_Card_{batch_id}.png"
        png_path = os.path.join(self.output_dir, png_filename)

        # Setup 16:9 Landscape Card (12 x 6.75 inches at 150 DPI -> 1800 x 1012 px)
        fig = plt.figure(figsize=(12, 6.75), dpi=150)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.axis('off')

        # Background: Rich Dark Espresso (#0c0704)
        ax.add_patch(Rectangle((0, 0), 100, 100, color='#0c0704', zorder=0))

        # Gold accent frame border
        ax.add_patch(Rectangle((2, 2), 96, 96, fill=False, edgecolor='#d4a373', linewidth=2, zorder=1))

        # Header Title
        ax.text(5, 93, "TAKOGRADE", fontsize=18, fontweight='bold', color='#e5ba8a', fontfamily='sans-serif')
        ax.text(23, 93.3, "BATCH AUDIT CERTIFICATE CARD", fontsize=11, fontweight='bold', color='#f5ede6')
        ax.text(5, 89.5, f"Kopi Arabika Gayo | Batch ID: {batch_id}", fontsize=8.5, color='#a8998c')

        # Status Badge (Top Right)
        is_consistent = audit_data.get('is_consistent', False)
        has_defect = audit_data.get('has_critical_defect', False)

        if has_defect:
            badge_bg = '#742a2a'
            badge_text = "CRITICAL DEFECT: PERLU SORTIR"
            badge_color = '#feb2b2'
        elif is_consistent:
            badge_bg = '#22543d'
            badge_text = "PASSED: BATCH KONSISTEN"
            badge_color = '#9ae6b4'
        else:
            badge_bg = '#7b341e'
            badge_text = "FAILED: PERLU SORTIR"
            badge_color = '#fbd38d'

        ax.add_patch(FancyBboxPatch((62, 88.5), 33, 6, boxstyle="round,pad=0.3", facecolor=badge_bg, edgecolor='#d4a373', linewidth=1))
        ax.text(78.5, 91.5, badge_text, ha='center', va='center', fontsize=9.5, fontweight='bold', color=badge_color)

        # Embed Image (Left Side)
        rgb_img = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        ax_img = fig.add_axes([0.05, 0.12, 0.42, 0.72])
        ax_img.imshow(rgb_img)
        ax_img.axis('off')

        # Right Side Data Cards
        rx = 52.0
        # Homogeneity Card
        ax.add_patch(FancyBboxPatch((rx, 58), 43, 26, boxstyle="round,pad=0.5", facecolor='#1c120c', edgecolor='#382418', linewidth=1.5))
        ax.text(rx + 3, 79, "INDEKS HOMOGENITAS SANGRAI", fontsize=9, fontweight='bold', color='#d4a373')
        
        ih = audit_data.get('homogeneity_index', 0.0)
        target = audit_data.get('target_roast', 'Medium')
        ax.text(rx + 3, 70, f"{ih:.1f}%", fontsize=28, fontweight='bold', color='#f5ede6')
        ax.text(rx + 22, 69, f"Target: {target} Roast\nStatus: {'Lolos' if is_consistent else 'Perlu Sortir'}", fontsize=8.5, color='#a8998c')

        # Sebaran Komposisi Card
        ax.add_patch(FancyBboxPatch((rx, 12), 43, 42, boxstyle="round,pad=0.5", facecolor='#1c120c', edgecolor='#382418', linewidth=1.5))
        ax.text(rx + 3, 49, "SEBARAN TINGKAT SANGRAI (KOMPOSISI)", fontsize=9, fontweight='bold', color='#d4a373')

        pcts = audit_data.get('percentages', {})
        cnts = audit_data.get('counts', {})
        tot = audit_data.get('total_beans', 0)

        rows = [
            ('Medium', pcts.get('Medium', 0.0), cnts.get('Medium', 0), '#a0522d'),
            ('Dark', pcts.get('Dark', 0.0), cnts.get('Dark', 0), '#3c2a21'),
            ('Light', pcts.get('Light', 0.0), cnts.get('Light', 0), '#e0a96d'),
            ('Green', pcts.get('Green', 0.0), cnts.get('Green', 0), '#4e9f3d')
        ]

        bar_y = 42.0
        for name, pct, cnt, col in rows:
            ax.text(rx + 3, bar_y, f"{name:<7} : {pct:5.1f}% ({cnt} biji)", fontsize=7.8, color='#f5ede6', fontfamily='monospace')
            # Progress bar
            bar_w = (pct / 100.0) * 15.0
            ax.add_patch(Rectangle((rx + 24, bar_y - 0.8), 15.0, 1.8, color='#261810'))
            if bar_w > 0:
                ax.add_patch(Rectangle((rx + 24, bar_y - 0.8), bar_w, 1.8, color=col))
            bar_y -= 6.0

        # Footer credit
        ax.text(50, 4.0, "Diverifikasi secara otomatis oleh TakoGrade Computer Vision & Deep Learning Engine", 
                ha='center', fontsize=7, color='#78685c')

        # Save PNG
        fig.savefig(png_path, bbox_inches='tight', dpi=150)
        plt.close(fig)

        return png_path

if __name__ == '__main__':
    exporter = CoffeeReportExporter()
    from src.audit_engine import CoffeeBatchAuditEngine
    engine = CoffeeBatchAuditEngine()
    test_img_path = 'dataset cofe 2/test/Light/Light-111-_png.rf.7a8dce64b6360b3d5be4562d1d6fdaa2.jpg'
    report = engine.audit_batch(test_img_path, target_roast='Light')

    pdf_out = exporter.generate_pdf_certificate(report, report['annotated_image'])
    png_out = exporter.generate_summary_card(report, report['annotated_image'])

    print(f"[OK] PDF Certificate generated : {pdf_out}")
    print(f"[OK] Summary Card PNG generated: {png_out}")
