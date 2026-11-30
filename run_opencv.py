"""OpenCV Edge / Desktop Runner — Maritime Container Inspection AI.

Runs real-time or batch container inspection directly via OpenCV without
requiring a web browser. Supports:
- Single image (JPG/PNG)
- Video file (MP4/AVI)
- Live webcam index (e.g. --source 0) or RTSP stream (rtsp://...)
- Headless mode (--no-display) for Linux servers / NVIDIA Jetson edge devices

Examples:
    python run_opencv.py --source data/samples/sample_rust_MSCU1234561.jpg --save-out out.jpg --save-json out.json --no-display
    python run_opencv.py --source gate_video.mp4 --conf 0.30
    python run_opencv.py --source 0 --conf 0.30
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.pipeline import ContainerInspectionPipeline, InspectionResult

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def draw_hud_banner(image_bgr: np.ndarray, result: InspectionResult) -> np.ndarray:
    """Overlay an industrial inspection HUD banner at the top of the frame."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]

    status = result.severity.suitability_status
    if status == "Layak Muat":
        bar_color = (40, 140, 40)
    elif status == "Perlu Inspeksi Manual":
        bar_color = (0, 140, 210)
    else:
        bar_color = (30, 30, 190)

    banner_h = 54
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), bar_color, -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)

    bic = result.bic_result.cleaned_code or "UNREADABLE"
    line1 = (
        f"BIC: {bic} [{result.bic_result.status}]  |  "
        f"Severity: {result.severity.severity_score:.1f}/100 ({status})"
    )
    fps = 1000.0 / max(0.1, result.inference_time_ms)
    line2 = (
        f"Damages: {len(result.damage_detections)}  |  "
        f"Area: {result.severity.damage_area_ratio_pct:.2f}%  |  "
        f"Latency: {result.inference_time_ms:.1f} ms ({fps:.1f} FPS)  |  "
        f"Backend: {result.detector_backend}"
    )

    cv2.putText(canvas, line1, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, line2, (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
    return canvas


def run_image(
    pipeline: ContainerInspectionPipeline,
    image_path: Path,
    conf: float,
    save_out: Optional[Path],
    save_json: Optional[Path],
    no_display: bool,
) -> None:
    res = pipeline.infer_image(image_path, conf_threshold=conf, render_annotations=True)
    assert res.annotated_image is not None
    hud_img = draw_hud_banner(res.annotated_image, res)

    print(res.to_json())

    if save_out:
        save_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_out), hud_img)
        print(f"[OK] Saved annotated image: {save_out}")

    if save_json:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(res.to_json(), encoding="utf-8")
        print(f"[OK] Saved JSON report: {save_json}")

    if not no_display:
        cv2.imshow("Maritime Container Inspection AI (OpenCV)", hud_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_stream(
    pipeline: ContainerInspectionPipeline,
    source: str | int,
    conf: float,
    save_out: Optional[Path],
    save_json: Optional[Path],
    no_display: bool,
    max_frames: int,
) -> None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video/camera source: {source!r}")

    writer: Optional[cv2.VideoWriter] = None
    reports = []
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            res = pipeline.infer_frame(
                frame,
                conf_threshold=conf,
                source_name=f"{source}#frame_{frame_idx}",
                render_annotations=True,
            )
            assert res.annotated_image is not None
            hud_img = draw_hud_banner(res.annotated_image, res)
            reports.append(res.to_dict())

            if save_out:
                if writer is None:
                    save_out.parent.mkdir(parents=True, exist_ok=True)
                    fps_in = cap.get(cv2.CAP_PROP_FPS) or 20.0
                    h, w = hud_img.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(save_out), fourcc, fps_in, (w, h))
                writer.write(hud_img)

            if not no_display:
                cv2.imshow("Maritime Container Inspection AI (OpenCV) - Press 'q' to quit", hud_img)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1
            if max_frames > 0 and frame_idx >= max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not no_display:
            cv2.destroyAllWindows()

    if save_json:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(f"[OK] Saved {len(reports)} frame reports to: {save_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenCV Edge Runner for Maritime Container Inspection AI.")
    parser.add_argument("--source", required=True, help="Image path, MP4 video path, RTSP URL, or webcam index (e.g. 0)")
    parser.add_argument("--weights", default="weights/best_damage.pt", help="Path to YOLO damage .pt weights")
    parser.add_argument("--bic-weights", default="weights/best_bic.pt", help="Path to dedicated YOLO BIC .pt weights")
    parser.add_argument("--regressor", default="weights/severity_model.joblib", help="Path to severity .joblib model")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--device", default="cpu", help="Inference device ('cpu' or '0')")
    parser.add_argument("--no-ocr", action="store_true", help="Disable EasyOCR for faster edge throughput")
    parser.add_argument("--no-display", action="store_true", help="Headless mode (do not open cv2.imshow window)")
    parser.add_argument("--save-out", default="", help="Optional output annotated image (.jpg) or video (.mp4)")
    parser.add_argument("--save-json", default="", help="Optional output JSON report path")
    parser.add_argument("--max-frames", type=int, default=0, help="Max frames for video/webcam (0 = unlimited)")
    args = parser.parse_args()

    pipeline = ContainerInspectionPipeline(
        yolo_weights_path=args.weights,
        bic_weights_path=args.bic_weights,
        regression_model_path=args.regressor,
        conf_threshold=args.conf,
        device=args.device,
        enable_ocr=not args.no_ocr,
    )

    save_out = Path(args.save_out) if args.save_out else None
    save_json = Path(args.save_json) if args.save_json else None

    src_path = Path(args.source)
    if src_path.exists() and src_path.suffix.lower() in IMAGE_EXTENSIONS:
        run_image(pipeline, src_path, args.conf, save_out, save_json, args.no_display)
    else:
        stream_src: str | int = int(args.source) if args.source.isdigit() else args.source
        run_stream(pipeline, stream_src, args.conf, save_out, save_json, args.no_display, args.max_frames)


if __name__ == "__main__":
    main()

