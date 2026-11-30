"""Maritime Container Inspection AI — Exception Desk Web UI (Streamlit).

Modern 4-tab maritime port operations interface:
- Tab 1: Inspeksi Gambar (JPG/PNG)
- Tab 2: Inspeksi Video (MP4 — full duration H.264 annotated playback + summary)
- Tab 3: Riwayat Inspeksi (SQLite audit database with search & CSV export)
- Tab 4: Validator ISO 6346 (Interactive BIC check-digit breakdown)
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.ocr_iso6346 import validate_iso6346
from src.pipeline import ContainerInspectionPipeline, InspectionResult, export_results_to_csv
from src.preprocessing import preprocess_bic_crop
from src.storage import InspectionStore, determine_gate_action

st.set_page_config(
    page_title="Maritime Container Inspection AI",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

ALLOWED_IMAGE_TYPES = ("jpg", "jpeg", "png")
ALLOWED_VIDEO_TYPES = ("mp4",)


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* Clean maritime-industrial design tokens */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        .hero-header {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 100%);
            color: #F8FAFC;
            padding: 1.4rem 1.75rem;
            border-radius: 12px;
            margin-bottom: 1.25rem;
            border: 1px solid #334155;
        }
        .hero-header h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .hero-header p {
            margin: 0.35rem 0 0 0;
            font-size: 0.92rem;
            color: #CBD5E1;
        }
        .status-banner {
            padding: 0.9rem 1.2rem;
            border-radius: 10px;
            font-weight: 600;
            font-size: 0.98rem;
            margin-bottom: 1rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .status-pass {
            background-color: #ECFDF5;
            color: #065F46;
            border: 1px solid #A7F3D0;
        }
        .status-review {
            background-color: #FFFBEB;
            color: #92400E;
            border: 1px solid #FDE68A;
        }
        .status-block {
            background-color: #FEF2F2;
            color: #991B1B;
            border: 1px solid #FECACA;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.8rem;
            color: #475569;
            margin-top: 0.25rem;
        }
        .pill {
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
        }
        .pill-ok { background: #DCFCE7; color: #166534; }
        .pill-warn { background: #FEF3C7; color: #92400E; }
        .pill-err { background: #FEE2E2; color: #991B1B; }
        .pill-neutral { background: #E2E8F0; color: #334155; }
        .severity-bar-bg {
            width: 100%;
            height: 10px;
            background: #E2E8F0;
            border-radius: 999px;
            overflow: hidden;
            margin-top: 0.45rem;
        }
        .severity-bar-fill {
            height: 100%;
            border-radius: 999px;
        }
        div[data-testid="stTabs"] button[role="tab"] {
            font-weight: 600;
            font-size: 0.95rem;
            padding: 0.55rem 1.1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_pipeline(
    weights_path: str,
    bic_weights_path: str,
    reg_path: str,
    enable_ocr: bool,
) -> ContainerInspectionPipeline:
    return ContainerInspectionPipeline(
        yolo_weights_path=weights_path,
        bic_weights_path=bic_weights_path,
        regression_model_path=reg_path,
        conf_threshold=0.25,
        device="cpu",
        enable_ocr=enable_ocr,
    )


@st.cache_resource
def load_store() -> InspectionStore:
    return InspectionStore(db_path="data/inspections.db")


def summarize_video_results(results: List[InspectionResult], video_name: str) -> dict:
    """Aggregate frame-by-frame results into a single final video-level inspection summary."""
    valid_bics = [r.bic_result for r in results if r.bic_result.status == "VALID"]
    invalid_bics = [r.bic_result for r in results if r.bic_result.status == "INVALID_CHECK_DIGIT"]
    if valid_bics:
        best_bic = max(valid_bics, key=lambda b: b.ocr_confidence)
    elif invalid_bics:
        best_bic = max(invalid_bics, key=lambda b: b.ocr_confidence)
    else:
        best_bic = results[0].bic_result

    scores = [r.severity.severity_score for r in results]
    areas = [r.severity.damage_area_ratio_pct for r in results]
    latencies = [r.inference_time_ms for r in results]

    worst_res = max(results, key=lambda r: r.severity.severity_score)
    max_score = round(float(max(scores)), 2)
    avg_score = round(float(np.mean(scores)), 2)
    max_area = round(float(max(areas)), 2)
    avg_latency = round(float(np.mean(latencies)), 2)

    class_frames: dict[str, int] = {}
    class_max_conf: dict[str, float] = {}
    for r in results:
        seen_in_frame = set()
        for d in r.damage_detections:
            c = d.class_name
            seen_in_frame.add(c)
            class_max_conf[c] = max(class_max_conf.get(c, 0.0), float(d.confidence))
        for c in seen_in_frame:
            class_frames[c] = class_frames.get(c, 0) + 1

    aggregated_damages = [
        {
            "class_name": c,
            "frames_detected": class_frames[c],
            "confidence": round(class_max_conf[c], 4),
        }
        for c in sorted(class_frames.keys())
    ]

    return {
        "timestamp": worst_res.timestamp,
        "source": video_name,
        "total_frames_analyzed": len(results),
        "bic_code": best_bic.cleaned_code or "UNREADABLE",
        "iso6346_status": best_bic.status,
        "damage_count": len(aggregated_damages),
        "damages": aggregated_damages,
        "damage_area_ratio_pct": max_area,
        "severity_score": max_score,
        "avg_severity_score": avg_score,
        "suitability_status": worst_res.severity.suitability_status,
        "inference_time_ms": avg_latency,
        "detector_backend": worst_res.detector_backend,
        "worst_res": worst_res,
    }


def save_once_to_db(store: InspectionStore, res: InspectionResult, media_type: str, conf_threshold: float) -> None:
    """Persist inspection result to SQLite once per unique (source, conf, bic, score)."""
    key = (res.source, round(conf_threshold, 2), res.bic_result.cleaned_code, res.severity.severity_score, media_type)
    if st.session_state.get("_last_saved_key") != key:
        store.save_record(res.to_dict(), media_type=media_type)
        st.session_state["_last_saved_key"] = key


def bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def draw_video_hud(frame_bgr: np.ndarray, res: InspectionResult) -> np.ndarray:
    """Draw a compact top HUD bar on each annotated video frame."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    status = res.severity.suitability_status
    bar_color = (
        (40, 140, 40)
        if status == "Layak Muat"
        else (0, 140, 210)
        if status == "Perlu Inspeksi Manual"
        else (30, 30, 190)
    )

    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 46), bar_color, -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)

    bic = res.bic_result.cleaned_code or "UNREADABLE"
    text = (
        f"BIC: {bic} | Severity: {res.severity.severity_score:.1f}/100 ({status}) "
        f"| Damages: {len(res.damage_detections)} | {res.inference_time_ms:.0f}ms"
    )
    cv2.putText(canvas, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def render_annotated_video(
    pipeline: ContainerInspectionPipeline,
    video_path: Path,
    conf_threshold: float,
    frame_stride: int = 2,
    max_frames: int = 180,
    cover_full_video: bool = True,
) -> Tuple[bytes, List[InspectionResult]]:
    """Run inspection across the entire video duration and encode a browser-playable H.264 MP4."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Tidak dapat membuka file video: {video_path}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    effective_stride = max(1, int(frame_stride))
    if cover_full_video and total_frames > 0 and max_frames > 0:
        min_stride_for_full = int(np.ceil(total_frames / float(max_frames)))
        effective_stride = max(effective_stride, min_stride_for_full)

    out_fps = max(4.0, fps_in / float(effective_stride))

    raw_out = video_path.with_name(f"{video_path.stem}_raw_out.mp4")
    h264_out = video_path.with_name(f"{video_path.stem}_h264_out.mp4")

    writer = None
    results: List[InspectionResult] = []
    frame_idx = 0
    progress = st.progress(0.0, text="Memproses seluruh durasi video dengan Dual-YOLOv8...")

    try:
        target_total = (
            max(1, int(np.ceil(total_frames / float(effective_stride))))
            if total_frames > 0
            else max_frames
        )
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % effective_stride == 0:
                res = pipeline.infer_frame(
                    frame,
                    conf_threshold=conf_threshold,
                    source_name=f"{video_path.name}#frame_{frame_idx}",
                    render_annotations=True,
                )
                assert res.annotated_image is not None
                hud_frame = draw_video_hud(res.annotated_image, res)

                if writer is None:
                    h, w = hud_frame.shape[:2]
                    w_even = w - (w % 2)
                    h_even = h - (h % 2)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(raw_out), fourcc, out_fps, (w_even, h_even))

                h, w = hud_frame.shape[:2]
                writer.write(hud_frame[: h - (h % 2), : w - (w % 2)])
                results.append(res)

                frac = min(1.0, len(results) / float(max(1, target_total)))
                progress.progress(
                    frac,
                    text=f"Memproses video (awal → akhir)... {len(results)}/{target_total} frame (stride={effective_stride})",
                )
                if not cover_full_video and max_frames > 0 and len(results) >= max_frames:
                    break
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        progress.empty()

    if not results or not raw_out.exists():
        return b"", results

    ffmpeg_bin = shutil.which("ffmpeg")
    final_path = raw_out
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(raw_out),
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-preset",
            "veryfast",
            str(h264_out),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if proc.returncode == 0 and h264_out.exists():
            final_path = h264_out

    video_bytes = final_path.read_bytes()
    raw_out.unlink(missing_ok=True)
    h264_out.unlink(missing_ok=True)
    return video_bytes, results


def render_status_banner(suitability: str, score: float, iso_status: str = "UNREADABLE") -> None:
    gate_action = determine_gate_action(suitability, iso_status)
    if suitability == "Layak Muat":
        css_cls = "status-pass"
    elif suitability == "Perlu Inspeksi Manual":
        css_cls = "status-review"
    else:
        css_cls = "status-block"

    st.markdown(
        f"""
        <div class="status-banner {css_cls}">
            <span>Status Kelayakan: {suitability} &nbsp;·&nbsp; Skor Keparahan {score:.1f} / 100</span>
            <span class="pill pill-neutral">TOS Action: {gate_action}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_cards(
    bic_code: str,
    iso_status: str,
    severity_score: float,
    severity_sub: str,
    area_pct: float,
    latency_ms: float,
) -> None:
    iso_pill_cls = (
        "pill-ok" if iso_status == "VALID" else "pill-err" if iso_status == "INVALID_CHECK_DIGIT" else "pill-neutral"
    )
    bar_color = "#10B981" if severity_score <= 20 else "#F59E0B" if severity_score <= 50 else "#EF4444"
    pct_width = max(2, min(100, int(round(severity_score))))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Kode BIC (ISO 6346)</div>
                <div class="kpi-value">{bic_code}</div>
                <div class="kpi-sub"><span class="pill {iso_pill_cls}">{iso_status}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Skor Keparahan</div>
                <div class="kpi-value">{severity_score:.1f} <span style="font-size:0.9rem;color:#64748B;">/ 100</span></div>
                <div class="severity-bar-bg"><div class="severity-bar-fill" style="width:{pct_width}%;background:{bar_color};"></div></div>
                <div class="kpi-sub">{severity_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Rasio Luas Kerusakan</div>
                <div class="kpi-value">{area_pct:.2f}%</div>
                <div class="kpi-sub">Relatif terhadap bidang kontainer</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        fps = 1000.0 / max(0.1, latency_ms)
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Kecepatan Inferensi</div>
                <div class="kpi-value">{latency_ms:.1f} ms</div>
                <div class="kpi-sub">~{fps:.1f} FPS (Target CPU ≤ 300 ms)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_inspection_result(res: InspectionResult, original_bgr: np.ndarray | None = None) -> None:
    render_status_banner(
        res.severity.suitability_status,
        res.severity.severity_score,
        res.bic_result.status,
    )
    render_kpi_cards(
        bic_code=res.bic_result.cleaned_code or "UNREADABLE",
        iso_status=res.bic_result.status,
        severity_score=res.severity.severity_score,
        severity_sub=res.severity.suitability_status,
        area_pct=res.severity.damage_area_ratio_pct,
        latency_ms=res.inference_time_ms,
    )

    st.write("")
    col_vis, col_detail = st.columns([3, 2], gap="large")
    with col_vis:
        st.markdown("#### Visualisasi Deteksi Dual-YOLOv8")
        if original_bgr is not None and res.annotated_image is not None:
            v_tab1, v_tab2 = st.tabs(["Hasil Deteksi", "Gambar Asli"])
            with v_tab1:
                st.image(bgr_to_rgb(res.annotated_image), use_container_width=True)
            with v_tab2:
                st.image(bgr_to_rgb(original_bgr), use_container_width=True)
        elif res.annotated_image is not None:
            st.image(bgr_to_rgb(res.annotated_image), use_container_width=True)

    with col_detail:
        st.markdown("#### Detail Identifikasi & Kerusakan")
        if res.bic_crop_image is not None and res.bic_crop_image.size > 0:
            prep = preprocess_bic_crop(res.bic_crop_image)
            c_raw, c_clahe = st.columns(2)
            with c_raw:
                st.image(bgr_to_rgb(res.bic_crop_image), caption="Crop Area BIC", use_container_width=True)
            with c_clahe:
                st.image(prep["processed"], caption="OpenCV CLAHE + Deskew", use_container_width=True)

        if res.damage_detections:
            dmg_df = pd.DataFrame([d.to_dict() for d in res.damage_detections])
            dmg_df = dmg_df.rename(
                columns={"class_name": "Jenis Kerusakan", "confidence": "Confidence", "area_px": "Luas (px²)"}
            )
            st.dataframe(dmg_df[["Jenis Kerusakan", "Confidence", "Luas (px²)"]], use_container_width=True, hide_index=True)
        else:
            st.info("Tidak ada kerusakan fisik terdeteksi di atas confidence threshold.")

        with st.expander("Lihat Fitur Regresi (Geometri + HSV OpenCV)"):
            st.json(res.severity.features)

    st.write("")
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="Unduh Laporan JSON",
            data=res.to_json(),
            file_name=f"inspection_{Path(res.source).stem}.json",
            mime="application/json",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label="Unduh Laporan CSV",
            data=export_results_to_csv([res]),
            file_name=f"inspection_{Path(res.source).stem}.csv",
            mime="text/csv",
            use_container_width=True,
        )


def main() -> None:
    inject_custom_css()

    # Sidebar — Clean controls & system status
    with st.sidebar:
        st.markdown("### Pengaturan Inspeksi")
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
            help="Geser untuk mengatur sensitivitas deteksi kerusakan & kode BIC.",
        )
        enable_ocr = st.toggle("Aktifkan EasyOCR pada Crop BIC", value=True)

        with st.expander("Pengaturan Video", expanded=False):
            cover_full_video = st.checkbox(
                "Proses penuh awal → akhir video",
                value=True,
                help="Menyesuaikan stride otomatis agar seluruh durasi video dipindai sampai selesai.",
            )
            frame_stride = st.slider("Stride minimum (tiap N frame)", 1, 15, 2, 1)
            max_frames = st.slider("Target maksimum frame sampel", 20, 300, 120, 10)

        with st.expander("Konfigurasi Model (Lanjutan)", expanded=False):
            weights_path = st.text_input("Damage Weights (.pt)", value="weights/best_damage.pt")
            bic_weights_path = st.text_input("BIC Weights (.pt)", value="weights/best_bic.pt")
            reg_path = st.text_input("Severity Model (.joblib)", value="weights/severity_model.joblib")

        pipeline = load_pipeline(weights_path, bic_weights_path, reg_path, enable_ocr)
        store = load_store()

        st.divider()
        st.markdown("### Status Engine")
        dmg_ok = pipeline.detector.backend == "ultralytics_yolo"
        bic_ok = pipeline.detector.bic_backend == "ultralytics_yolo_bic"
        st.markdown(
            f"""
            <div style="font-size:0.84rem; line-height:1.9;">
                Damage Model: <span class="pill {'pill-ok' if dmg_ok else 'pill-warn'}">{'YOLOv8n Aktif' if dmg_ok else 'OpenCV Fallback'}</span><br/>
                BIC Detector: <span class="pill {'pill-ok' if bic_ok else 'pill-neutral'}">{'YOLOv8n Aktif' if bic_ok else 'Nonaktif'}</span><br/>
                Severity Model: <span class="pill pill-ok">{pipeline.regressor.model_type.upper()}</span><br/>
                Audit DB: <span class="pill pill-ok">SQLite Auto-Save</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Hero Header
    st.markdown(
        """
        <div class="hero-header">
            <h1>Maritime Container Inspection AI</h1>
            <p>Exception Desk &amp; Automated Gate Inspection — Dual-YOLOv8 (Kerusakan &amp; Kode BIC), OpenCV + ISO 6346 OCR, dan Regresi Keparahan LightGBM.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_img, tab_vid, tab_hist, tab_iso = st.tabs(
        ["Inspeksi Gambar", "Inspeksi Video", "Riwayat Inspeksi", "Validator ISO 6346"]
    )

    # --- TAB 1: IMAGE INSPECTION ---
    with tab_img:
        uploaded = st.file_uploader(
            "Unggah foto peti kemas (JPG / PNG)",
            type=list(ALLOWED_IMAGE_TYPES),
            key="img_uploader",
        )
        if uploaded is not None:
            raw_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
            img_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
            if img_bgr is None:
                st.error("File tidak valid atau rusak. Harap unggah gambar JPG/PNG yang valid.")
            else:
                with st.spinner("Menjalankan Dual-YOLOv8, OCR ISO 6346, dan estimasi keparahan..."):
                    result = pipeline.infer_frame(
                        img_bgr,
                        conf_threshold=conf_threshold,
                        source_name=uploaded.name,
                    )
                save_once_to_db(store, result, media_type="image", conf_threshold=conf_threshold)
                render_inspection_result(result, original_bgr=img_bgr)
        else:
            st.info("Unggah foto dinding atau pintu peti kemas (`JPG` / `PNG`) untuk memulai inspeksi otomatis.")

    # --- TAB 2: VIDEO INSPECTION ---
    with tab_vid:
        uploaded_vid = st.file_uploader(
            "Unggah klip video gerbang terminal atau walkthrough peti kemas (MP4)",
            type=list(ALLOWED_VIDEO_TYPES),
            key="vid_uploader",
        )
        if uploaded_vid is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(uploaded_vid.read())
                tmp_path = Path(tmp.name)

            try:
                video_bytes, results = render_annotated_video(
                    pipeline=pipeline,
                    video_path=tmp_path,
                    conf_threshold=conf_threshold,
                    frame_stride=frame_stride,
                    max_frames=max_frames,
                    cover_full_video=cover_full_video,
                )
            except ValueError as exc:
                st.error(f"Video tidak valid atau tidak dapat dibaca: {exc}")
                results = []
                video_bytes = b""
            finally:
                tmp_path.unlink(missing_ok=True)

            if results:
                vid_summary = summarize_video_results(results, uploaded_vid.name)
                worst_res: InspectionResult = vid_summary["worst_res"]

                best_bic_frame = next(
                    (r for r in results if r.bic_result.status == "VALID"),
                    next((r for r in results if r.bic_result.status == "INVALID_CHECK_DIGIT"), None),
                )
                if best_bic_frame is not None and worst_res.bic_result.status == "UNREADABLE":
                    worst_res.bic_result = best_bic_frame.bic_result
                    if worst_res.bic_crop_image is None:
                        worst_res.bic_crop_image = best_bic_frame.bic_crop_image

                vid_key = (
                    uploaded_vid.name,
                    round(conf_threshold, 2),
                    vid_summary["bic_code"],
                    vid_summary["severity_score"],
                    "video_summary",
                )
                if st.session_state.get("_last_saved_key") != vid_key:
                    store.save_record(
                        {k: v for k, v in vid_summary.items() if k != "worst_res"},
                        media_type="video",
                    )
                    st.session_state["_last_saved_key"] = vid_key

                # Final Video Summary on top for immediate clarity
                st.markdown("#### Ringkasan Akhir Keseluruhan Video")
                render_status_banner(
                    vid_summary["suitability_status"],
                    vid_summary["severity_score"],
                    vid_summary["iso6346_status"],
                )
                render_kpi_cards(
                    bic_code=vid_summary["bic_code"],
                    iso_status=vid_summary["iso6346_status"],
                    severity_score=vid_summary["severity_score"],
                    severity_sub=f"Rata-rata: {vid_summary['avg_severity_score']:.1f} ({vid_summary['total_frames_analyzed']} frame)",
                    area_pct=vid_summary["damage_area_ratio_pct"],
                    latency_ms=vid_summary["inference_time_ms"],
                )

                st.write("")
                v_col, s_col = st.columns([3, 2], gap="large")
                with v_col:
                    st.markdown("#### Pemutar Video Beranotasi (H.264)")
                    if video_bytes:
                        st.video(video_bytes)
                        st.download_button(
                            "Unduh Video Beranotasi (MP4)",
                            data=video_bytes,
                            file_name=f"inspected_{Path(uploaded_vid.name).stem}.mp4",
                            mime="video/mp4",
                            use_container_width=True,
                        )
                with s_col:
                    st.markdown("#### Rekap Kerusakan Sepanjang Video")
                    if vid_summary["damages"]:
                        dmg_sum_df = pd.DataFrame(vid_summary["damages"]).rename(
                            columns={
                                "class_name": "Jenis Kerusakan",
                                "frames_detected": "Jumlah Frame",
                                "confidence": "Max Confidence",
                            }
                        )
                        st.dataframe(dmg_sum_df, use_container_width=True, hide_index=True)
                    else:
                        st.info("Tidak ada kerusakan fisik terdeteksi sepanjang video.")

                    if worst_res.bic_crop_image is not None and worst_res.bic_crop_image.size > 0:
                        st.markdown("**Crop Kode BIC Terdeteksi:**")
                        st.image(bgr_to_rgb(worst_res.bic_crop_image), use_container_width=True)

                with st.expander("Lihat Tabel Detail per Frame"):
                    summary_df = pd.DataFrame([r.to_csv_row() for r in results])
                    st.dataframe(summary_df, use_container_width=True, hide_index=True)

                st.write("")
                c_json, c_csv_sum, c_csv_all = st.columns(3)
                with c_json:
                    export_payload = {
                        "video_summary": {k: v for k, v in vid_summary.items() if k != "worst_res"},
                        "frames": [r.to_dict() for r in results],
                    }
                    st.download_button(
                        "Unduh Ringkasan + Frame (JSON)",
                        data=json.dumps(export_payload, indent=2),
                        file_name=f"video_inspection_{Path(uploaded_vid.name).stem}.json",
                        mime="application/json",
                        use_container_width=True,
                    )
                with c_csv_sum:
                    summary_csv_row = pd.DataFrame(
                        [
                            {
                                "timestamp": vid_summary["timestamp"],
                                "source": vid_summary["source"],
                                "total_frames_analyzed": vid_summary["total_frames_analyzed"],
                                "bic_code": vid_summary["bic_code"],
                                "iso6346_status": vid_summary["iso6346_status"],
                                "damage_types": "; ".join(
                                    f"{d['class_name']}({d['frames_detected']}f, max={d['confidence']:.2f})"
                                    for d in vid_summary["damages"]
                                )
                                or "none",
                                "damage_area_ratio_pct": vid_summary["damage_area_ratio_pct"],
                                "severity_score_max": vid_summary["severity_score"],
                                "severity_score_avg": vid_summary["avg_severity_score"],
                                "suitability_status": vid_summary["suitability_status"],
                                "avg_inference_time_ms": vid_summary["inference_time_ms"],
                            }
                        ]
                    ).to_csv(index=False)
                    st.download_button(
                        "Unduh Ringkasan Video (CSV)",
                        data=summary_csv_row,
                        file_name=f"video_summary_{Path(uploaded_vid.name).stem}.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                with c_csv_all:
                    st.download_button(
                        "Unduh Semua Frame (CSV)",
                        data=export_results_to_csv(results),
                        file_name=f"video_frames_{Path(uploaded_vid.name).stem}.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
        else:
            st.info(
                "Unggah video peti kemas (`MP4`) — sistem akan memindai **seluruh durasi video dari awal sampai akhir** "
                "lalu merangkum kode BIC terbaik dan seluruh kerusakan yang ditemukan."
            )

    # --- TAB 3: AUDIT HISTORY DATABASE ---
    with tab_hist:
        stats = store.get_summary_stats()
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Total Inspeksi", stats["total"])
        h2.metric("Layak Muat", stats["layak_muat"])
        h3.metric("Perlu Inspeksi Manual", stats["perlu_inspeksi_manual"])
        h4.metric("Tidak Layak Muat", stats["tidak_layak_muat"])

        st.write("")
        records = store.list_recent(limit=300)
        if not records:
            st.info("Belum ada riwayat inspeksi tersimpan. Unggah foto atau video pada tab sebelumnya.")
        else:
            f1, f2 = st.columns([2, 1])
            with f1:
                search_q = st.text_input("Cari berdasarkan Kode BIC atau nama file", placeholder="Contoh: CSQU atau demo.mp4")
            with f2:
                status_filter = st.selectbox(
                    "Filter Status Kelayakan",
                    ["Semua", "Layak Muat", "Perlu Inspeksi Manual", "Tidak Layak Muat"],
                )

            hist_df = pd.DataFrame(records)[
                [
                    "id",
                    "timestamp",
                    "source",
                    "media_type",
                    "bic_code",
                    "iso6346_status",
                    "damage_count",
                    "damages_summary",
                    "damage_area_ratio_pct",
                    "severity_score",
                    "suitability_status",
                    "gate_action",
                ]
            ]
            if search_q:
                mask = hist_df["bic_code"].str.contains(search_q, case=False, na=False) | hist_df["source"].str.contains(
                    search_q, case=False, na=False
                )
                hist_df = hist_df[mask]
            if status_filter != "Semua":
                hist_df = hist_df[hist_df["suitability_status"] == status_filter]

            st.dataframe(hist_df, use_container_width=True, hide_index=True)

            c_dl, c_clr = st.columns([3, 1])
            with c_dl:
                st.download_button(
                    "Unduh Riwayat Tersaring (CSV)",
                    data=hist_df.to_csv(index=False),
                    file_name="inspection_history.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with c_clr:
                if st.button("Hapus Semua Riwayat", type="secondary", use_container_width=True):
                    store.clear_all()
                    st.rerun()

    # --- TAB 4: ISO 6346 VALIDATOR ---
    with tab_iso:
        st.markdown("#### Validasi Matematis Check Digit Kode BIC (Standar Internasional ISO 6346)")
        st.caption("Masukkan 11 karakter nomor peti kemas (4 huruf + 7 angka). Sistem menghitung ulang bobot posisi 2ⁱ modulo 11.")
        col_in, col_opt = st.columns([3, 1])
        with col_in:
            manual_bic = st.text_input("Kode BIC Peti Kemas", value="CSQU3054383", placeholder="Contoh: CSQU3054383")
        with col_opt:
            st.write("")
            st.write("")
            auto_fix = st.checkbox("Koreksi OCR otomatis", value=True)

        if manual_bic:
            v_res = validate_iso6346(manual_bic, apply_ocr_corrections=auto_fix)
            if v_res.status == "VALID":
                st.success(f"**VALID** — `{v_res.cleaned_code}` memenuhi standar ISO 6346 (Check Digit: `{v_res.actual_check_digit}`).")
            elif v_res.status == "INVALID_CHECK_DIGIT":
                st.error(
                    f"**INVALID_CHECK_DIGIT** — Check digit terbaca `{v_res.actual_check_digit}`, "
                    f"seharusnya `{v_res.expected_check_digit}` (kode benar: `{v_res.cleaned_code[:10]}{v_res.expected_check_digit}`)."
                )
            else:
                st.warning("**UNREADABLE** — Format tidak sesuai 4 huruf kapital + 7 angka.")

            if v_res.cleaned_code:
                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Owner Code (3 Huruf)", v_res.owner_code or "-")
                b2.metric("Category ID", v_res.category_identifier or "-")
                b3.metric("Serial Number", v_res.serial_number or "-")
                b4.metric("Check Digit (Expected)", str(v_res.expected_check_digit))


if __name__ == "__main__":
    main()
